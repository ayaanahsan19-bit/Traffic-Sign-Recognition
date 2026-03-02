"""Metrics calculation module for the Traffic Sign Recognition system.

This module provides specialized metrics for traffic sign classification
including class-wise metrics, confusion matrix analysis, and performance indicators.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import tensorflow as tf

from .config import get_config
from .logger import get_logger


class TrafficSignMetrics:
    """Specialized metrics for traffic sign recognition evaluation."""
    
    def __init__(self, num_classes: Optional[int] = None):
        """Initialize metrics calculator.
        
        Args:
            num_classes: Number of classes. If None, uses config default.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        self.num_classes = num_classes or config.data.num_classes
        
        self.logger.info(f"TrafficSignMetrics initialized with {self.num_classes} classes")
    
    def calculate_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate basic classification metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted class labels.
            
        Returns:
            Dictionary of basic metrics.
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average='macro', zero_division=0),
            "precision_micro": precision_score(y_true, y_pred, average='micro', zero_division=0),
            "precision_weighted": precision_score(y_true, y_pred, average='weighted', zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average='macro', zero_division=0),
            "recall_micro": recall_score(y_true, y_pred, average='micro', zero_division=0),
            "recall_weighted": recall_score(y_true, y_pred, average='weighted', zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average='macro', zero_division=0),
            "f1_micro": f1_score(y_true, y_pred, average='micro', zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        return metrics
    
    def calculate_per_class_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, List[float]]:
        """Calculate per-class metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted class labels.
            
        Returns:
            Dictionary with per-class metric lists.
        """
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        return {
            "precision_per_class": precision_per_class.tolist(),
            "recall_per_class": recall_per_class.tolist(),
            "f1_per_class": f1_per_class.tolist()
        }
    
    def calculate_confusion_matrix_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """Calculate confusion matrix based metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted class labels.
            
        Returns:
            Dictionary of confusion matrix metrics.
        """
        cm = confusion_matrix(y_true, y_pred)
        
        # Calculate per-class true positives, false positives, false negatives
        tp_per_class = np.diag(cm)
        fp_per_class = cm.sum(axis=0) - tp_per_class
        fn_per_class = cm.sum(axis=1) - tp_per_class
        tn_per_class = cm.sum() - (fp_per_class + fn_per_class + tp_per_class)
        
        # Calculate specificity (true negative rate) per class
        specificity_per_class = tn_per_class / (tn_per_class + fp_per_class + 1e-10)
        
        # Calculate sensitivity (true positive rate) per class - same as recall
        sensitivity_per_class = tp_per_class / (tp_per_class + fn_per_class + 1e-10)
        
        return {
            "confusion_matrix": cm.tolist(),
            "true_positives_per_class": tp_per_class.tolist(),
            "false_positives_per_class": fp_per_class.tolist(),
            "false_negatives_per_class": fn_per_class.tolist(),
            "true_negatives_per_class": tn_per_class.tolist(),
            "specificity_per_class": specificity_per_class.tolist(),
            "sensitivity_per_class": sensitivity_per_class.tolist()
        }
    
    def calculate_class_balance_metrics(self, y_true: np.ndarray) -> Dict[str, Any]:
        """Calculate class balance metrics.
        
        Args:
            y_true: True labels.
            
        Returns:
            Dictionary of class balance metrics.
        """
        unique_classes, class_counts = np.unique(y_true, return_counts=True)
        total_samples = len(y_true)
        
        # Calculate class proportions
        class_proportions = class_counts / total_samples
        
        # Balance metrics
        min_samples = class_counts.min()
        max_samples = class_counts.max()
        mean_samples = class_counts.mean()
        std_samples = class_counts.std()
        
        imbalance_ratio = max_samples / min_samples
        
        # Gini coefficient for class imbalance
        sorted_proportions = np.sort(class_proportions)
        n = len(sorted_proportions)
        index = np.arange(1, n + 1)
        gini = (np.sum((2 * index - n - 1) * sorted_proportions)) / (n * np.sum(sorted_proportions))
        
        return {
            "class_counts": class_counts.tolist(),
            "class_proportions": class_proportions.tolist(),
            "min_samples_per_class": int(min_samples),
            "max_samples_per_class": int(max_samples),
            "mean_samples_per_class": float(mean_samples),
            "std_samples_per_class": float(std_samples),
            "imbalance_ratio": float(imbalance_ratio),
            "gini_coefficient": float(gini),
            "missing_classes": [i for i in range(self.num_classes) if i not in unique_classes]
        }
    
    def calculate_top_k_accuracy(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                                k_values: List[int] = [1, 3, 5]) -> Dict[str, float]:
        """Calculate top-k accuracy metrics.
        
        Args:
            y_true: True labels.
            y_pred_proba: Predicted probabilities.
            k_values: List of k values for top-k accuracy.
            
        Returns:
            Dictionary of top-k accuracy values.
        """
        top_k_metrics = {}
        
        for k in k_values:
            if k > self.num_classes:
                continue
            
            # Get top-k predictions
            top_k_pred = np.argsort(y_pred_proba, axis=1)[:, -k:]
            
            # Check if true label is in top-k predictions
            correct = 0
            for i, true_label in enumerate(y_true):
                if true_label in top_k_pred[i]:
                    correct += 1
            
            top_k_metrics[f"top_{k}_accuracy"] = correct / len(y_true)
        
        return top_k_metrics
    
    def calculate_confidence_metrics(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> Dict[str, float]:
        """Calculate confidence-based metrics.
        
        Args:
            y_true: True labels.
            y_pred_proba: Predicted probabilities.
            
        Returns:
            Dictionary of confidence metrics.
        """
        # Get predicted classes and max probabilities
        pred_classes = np.argmax(y_pred_proba, axis=1)
        max_probabilities = np.max(y_pred_proba, axis=1)
        
        # Calculate confidence for correct and incorrect predictions
        correct_mask = (pred_classes == y_true)
        
        if np.sum(correct_mask) > 0:
            confidence_correct = np.mean(max_probabilities[correct_mask])
        else:
            confidence_correct = 0.0
        
        if np.sum(~correct_mask) > 0:
            confidence_incorrect = np.mean(max_probabilities[~correct_mask])
        else:
            confidence_incorrect = 0.0
        
        # Overall confidence
        overall_confidence = np.mean(max_probabilities)
        
        # Confidence calibration metrics
        confidence_bins = np.linspace(0, 1, 11)  # 10 bins
        calibration_data = []
        
        for i in range(len(confidence_bins) - 1):
            bin_mask = (max_probabilities >= confidence_bins[i]) & (max_probabilities < confidence_bins[i + 1])
            
            if np.sum(bin_mask) > 0:
                bin_accuracy = np.mean(y_true[bin_mask] == pred_classes[bin_mask])
                bin_confidence = np.mean(max_probabilities[bin_mask])
                bin_count = np.sum(bin_mask)
                
                calibration_data.append({
                    "bin_lower": float(confidence_bins[i]),
                    "bin_upper": float(confidence_bins[i + 1]),
                    "accuracy": float(bin_accuracy),
                    "confidence": float(bin_confidence),
                    "count": int(bin_count)
                })
        
        # Expected Calibration Error (ECE)
        ece = 0.0
        total_samples = len(y_true)
        
        for bin_data in calibration_data:
            bin_weight = bin_data["count"] / total_samples
            ece += bin_weight * abs(bin_data["accuracy"] - bin_data["confidence"])
        
        return {
            "overall_confidence": float(overall_confidence),
            "confidence_correct": float(confidence_correct),
            "confidence_incorrect": float(confidence_incorrect),
            "expected_calibration_error": float(ece),
            "calibration_bins": calibration_data
        }
    
    def calculate_critical_class_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                       critical_classes: Optional[List[int]] = None) -> Dict[str, Any]:
        """Calculate metrics for critical traffic sign classes.
        
        Args:
            y_true: True labels.
            y_pred: Predicted class labels.
            critical_classes: List of critical class indices.
            
        Returns:
            Dictionary of critical class metrics.
        """
        if critical_classes is None:
            # Define critical traffic sign classes (stop signs, speed limits, etc.)
            critical_classes = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 13, 14]  # Example critical signs
        
        # Create masks for critical and non-critical classes
        critical_mask = np.isin(y_true, critical_classes)
        non_critical_mask = ~critical_mask
        
        metrics = {
            "critical_classes": critical_classes,
            "critical_accuracy": 0.0,
            "non_critical_accuracy": 0.0,
            "critical_precision": 0.0,
            "critical_recall": 0.0,
            "critical_f1": 0.0
        }
        
        # Calculate metrics for critical classes
        if np.sum(critical_mask) > 0:
            y_true_critical = y_true[critical_mask]
            y_pred_critical = y_pred[critical_mask]
            
            metrics["critical_accuracy"] = accuracy_score(y_true_critical, y_pred_critical)
            metrics["critical_precision"] = precision_score(
                y_true_critical, y_pred_critical, average='macro', zero_division=0
            )
            metrics["critical_recall"] = recall_score(
                y_true_critical, y_pred_critical, average='macro', zero_division=0
            )
            metrics["critical_f1"] = f1_score(
                y_true_critical, y_pred_critical, average='macro', zero_division=0
            )
            metrics["critical_samples"] = int(np.sum(critical_mask))
        
        # Calculate metrics for non-critical classes
        if np.sum(non_critical_mask) > 0:
            y_true_non_critical = y_true[non_critical_mask]
            y_pred_non_critical = y_pred[non_critical_mask]
            
            metrics["non_critical_accuracy"] = accuracy_score(y_true_non_critical, y_pred_non_critical)
            metrics["non_critical_samples"] = int(np.sum(non_critical_mask))
        
        return metrics
    
    def calculate_comprehensive_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                      y_pred_proba: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Calculate comprehensive set of metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted class labels.
            y_pred_proba: Predicted probabilities (optional).
            
        Returns:
            Dictionary containing all metrics.
        """
        all_metrics = {}
        
        # Basic metrics
        all_metrics["basic_metrics"] = self.calculate_basic_metrics(y_true, y_pred)
        
        # Per-class metrics
        all_metrics["per_class_metrics"] = self.calculate_per_class_metrics(y_true, y_pred)
        
        # Confusion matrix metrics
        all_metrics["confusion_matrix_metrics"] = self.calculate_confusion_matrix_metrics(y_true, y_pred)
        
        # Class balance metrics
        all_metrics["class_balance_metrics"] = self.calculate_class_balance_metrics(y_true)
        
        # Top-k accuracy (if probabilities provided)
        if y_pred_proba is not None:
            all_metrics["top_k_accuracy"] = self.calculate_top_k_accuracy(y_true, y_pred_proba)
            all_metrics["confidence_metrics"] = self.calculate_confidence_metrics(y_true, y_pred_proba)
        
        # Critical class metrics
        all_metrics["critical_class_metrics"] = self.calculate_critical_class_metrics(y_true, y_pred)
        
        return all_metrics


class TensorFlowMetrics:
    """TensorFlow custom metrics for training."""
    
    def __init__(self, num_classes: int):
        """Initialize TensorFlow metrics.
        
        Args:
            num_classes: Number of classes.
        """
        self.num_classes = num_classes
    
    def top_k_accuracy(self, k: int = 5):
        """Create top-k accuracy metric.
        
        Args:
            k: Value for top-k accuracy.
            
        Returns:
            TensorFlow metric function.
        """
        def top_k_metric(y_true, y_pred):
            y_true = tf.argmax(y_true, axis=1)
            top_k = tf.math.top_k(y_pred, k=k)
            correct = tf.reduce_sum(tf.cast(tf.math.in_top_k(y_true, y_pred, k), tf.float32))
            total = tf.cast(tf.size(y_true), tf.float32)
            return correct / total
        
        return top_k_metric
    
    def macro_f1_score(self):
        """Create macro F1 score metric.
        
        Returns:
            TensorFlow metric function.
        """
        def macro_f1(y_true, y_pred):
            y_true = tf.argmax(y_true, axis=1)
            y_pred = tf.argmax(y_pred, axis=1)
            
            # Calculate per-class F1
            f1_scores = []
            for i in range(self.num_classes):
                true_positives = tf.reduce_sum(tf.cast((y_true == i) & (y_pred == i), tf.float32))
                predicted_positives = tf.reduce_sum(tf.cast(y_pred == i, tf.float32))
                actual_positives = tf.reduce_sum(tf.cast(y_true == i, tf.float32))
                
                precision = true_positives / (predicted_positives + 1e-10)
                recall = true_positives / (actual_positives + 1e-10)
                f1 = 2 * precision * recall / (precision + recall + 1e-10)
                
                f1_scores.append(f1)
            
            return tf.reduce_mean(f1_scores)
        
        return macro_f1


def get_metrics_calculator(num_classes: Optional[int] = None) -> TrafficSignMetrics:
    """Get metrics calculator instance.
    
    Args:
        num_classes: Number of classes.
        
    Returns:
        TrafficSignMetrics instance.
    """
    return TrafficSignMetrics(num_classes)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                     y_pred_proba: Optional[np.ndarray] = None,
                     num_classes: Optional[int] = None) -> Dict[str, Any]:
    """Calculate metrics with default configuration.
    
    Args:
        y_true: True labels.
        y_pred: Predicted class labels.
        y_pred_proba: Predicted probabilities (optional).
        num_classes: Number of classes.
        
    Returns:
        Comprehensive metrics dictionary.
    """
    calculator = get_metrics_calculator(num_classes)
    return calculator.calculate_comprehensive_metrics(y_true, y_pred, y_pred_proba)
