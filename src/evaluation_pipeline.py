"""Evaluation pipeline module for the Traffic Sign Recognition system.

This module provides comprehensive model evaluation including metrics calculation,
confusion matrix generation, misclassification analysis, and visualization.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
from datetime import datetime
import time

import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

from .config import get_config
from .model_custom import CustomCNN
from .model_transfer import TransferLearningModel
from .dataset import get_dataset_manager
from .data_preprocessing import ImagePreprocessor
from .exceptions import EvaluationError
from .logger import get_logger, log_performance


class ModelEvaluator:
    """Comprehensive model evaluation with detailed metrics and visualizations."""
    
    def __init__(self, model_path: str, model_type: str = "custom_cnn"):
        """Initialize model evaluator.
        
        Args:
            model_path: Path to the trained model.
            model_type: Type of model ("custom_cnn" or "transfer_learning").
        """
        self.logger = get_logger(__name__)
        self.config = get_config()
        
        self.model_path = model_path
        self.model_type = model_type
        self.preprocessor = ImagePreprocessor()
        
        # Load model
        self.model = self._load_model()
        
        # Evaluation results storage
        self.evaluation_results = {}
        
        self.logger.info(f"ModelEvaluator initialized: model_type={model_type}, path={model_path}")
    
    def _load_model(self) -> Union[CustomCNN, TransferLearningModel]:
        """Load the trained model.
        
        Returns:
            Loaded model instance.
        """
        try:
            if self.model_type == "custom_cnn":
                model = CustomCNN()
                model.load_model(self.model_path)
            elif self.model_type == "transfer_learning":
                model = TransferLearningModel()
                model.load_model(self.model_path)
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")
            
            return model
            
        except Exception as e:
            raise EvaluationError(self.model_type, "model_loading", f"Failed to load model: {str(e)}")
    
    def predict_dataset(self, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
        """Get predictions for entire dataset.
        
        Args:
            dataset: TensorFlow dataset.
            
        Returns:
            Tuple of (predictions, true_labels).
        """
        self.logger.info("Generating predictions for dataset")
        
        predictions = []
        true_labels = []
        
        for batch in dataset:
            if len(batch) == 2:
                images, labels = batch
                true_labels.extend(np.argmax(labels.numpy(), axis=1))
            else:
                images = batch
                true_labels.extend([None] * len(images))
            
            # Get predictions
            batch_predictions = self.model.model.predict(images, verbose=0)
            predictions.extend(batch_predictions)
        
        predictions = np.array(predictions)
        true_labels = np.array(true_labels)
        
        return predictions, true_labels
    
    def calculate_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate basic classification metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted probabilities.
            
        Returns:
            Dictionary of basic metrics.
        """
        # Convert probabilities to class predictions
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred_classes),
            "precision_macro": precision_score(y_true, y_pred_classes, average='macro', zero_division=0),
            "precision_micro": precision_score(y_true, y_pred_classes, average='micro', zero_division=0),
            "recall_macro": recall_score(y_true, y_pred_classes, average='macro', zero_division=0),
            "recall_micro": recall_score(y_true, y_pred_classes, average='micro', zero_division=0),
            "f1_macro": f1_score(y_true, y_pred_classes, average='macro', zero_division=0),
            "f1_micro": f1_score(y_true, y_pred_classes, average='micro', zero_division=0)
        }
        
        # Add per-class metrics
        precision_per_class = precision_score(y_true, y_pred_classes, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred_classes, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred_classes, average=None, zero_division=0)
        
        metrics["precision_per_class"] = precision_per_class.tolist()
        metrics["recall_per_class"] = recall_per_class.tolist()
        metrics["f1_per_class"] = f1_per_class.tolist()
        
        return metrics
    
    def generate_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Generate confusion matrix.
        
        Args:
            y_true: True labels.
            y_pred: Predicted probabilities.
            
        Returns:
            Confusion matrix array.
        """
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        cm = confusion_matrix(y_true, y_pred_classes)
        
        return cm
    
    def plot_confusion_matrix(self, cm: np.ndarray, 
                             class_names: Optional[List[str]] = None,
                             save_path: Optional[str] = None) -> None:
        """Plot and save confusion matrix.
        
        Args:
            cm: Confusion matrix.
            class_names: List of class names.
            save_path: Path to save the plot.
        """
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(len(cm))]
        
        plt.figure(figsize=(15, 12))
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        
        plt.title('Confusion Matrix', fontsize=16)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Confusion matrix saved to: {save_path}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_path = f"reports/confusion_matrix_{timestamp}.png"
            plt.savefig(default_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Confusion matrix saved to: {default_path}")
        
        plt.close()
    
    def analyze_misclassifications(self, dataset: tf.data.Dataset, 
                                  max_samples: int = 20) -> Dict[str, Any]:
        """Analyze misclassified samples.
        
        Args:
            dataset: Dataset to analyze.
            max_samples: Maximum number of misclassified samples to analyze.
            
        Returns:
            Dictionary containing misclassification analysis.
        """
        self.logger.info("Analyzing misclassifications")
        
        predictions, true_labels = self.predict_dataset(dataset)
        pred_classes = np.argmax(predictions, axis=1)
        
        # Find misclassified samples
        misclassified_indices = np.where(true_labels != pred_classes)[0]
        
        if len(misclassified_indices) == 0:
            return {"message": "No misclassifications found"}
        
        # Sample misclassifications
        if len(misclassified_indices) > max_samples:
            misclassified_indices = np.random.choice(misclassified_indices, max_samples, replace=False)
        
        misclassification_analysis = {
            "total_misclassified": len(np.where(true_labels != pred_classes)[0]),
            "misclassification_rate": len(np.where(true_labels != pred_classes)[0]) / len(true_labels),
            "samples": []
        }
        
        # Get dataset manager for class names
        dataset_manager = get_dataset_manager()
        class_names = dataset_manager.get_class_names()
        
        # Analyze each misclassification
        dataset_iter = iter(dataset)
        sample_count = 0
        
        for batch_idx, batch in enumerate(dataset_iter):
            if len(batch) == 2:
                images, labels = batch
                batch_true = np.argmax(labels.numpy(), axis=1)
                batch_pred = np.argmax(self.model.model.predict(images, verbose=0), axis=1)
                
                for img_idx, (true_label, pred_label) in enumerate(zip(batch_true, batch_pred)):
                    global_idx = sample_count + img_idx
                    
                    if global_idx in misclassified_indices:
                        confidence = np.max(self.model.model.predict(
                            images[img_idx:img_idx+1], verbose=0
                        ))
                        
                        misclassification_analysis["samples"].append({
                            "true_class": int(true_label),
                            "predicted_class": int(pred_label),
                            "true_class_name": class_names[true_label] if true_label < len(class_names) else f"Class_{true_label}",
                            "predicted_class_name": class_names[pred_label] if pred_label < len(class_names) else f"Class_{pred_label}",
                            "confidence": float(confidence),
                            "sample_index": int(global_idx)
                        })
                
                sample_count += len(images)
                
                if len(misclassification_analysis["samples"]) >= max_samples:
                    break
        
        return misclassification_analysis
    
    def plot_training_curves(self, history: Dict[str, Any], 
                           save_path: Optional[str] = None) -> None:
        """Plot training curves.
        
        Args:
            history: Training history dictionary.
            save_path: Path to save the plot.
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Handle different history formats
        if hasattr(history, 'history'):
            history_data = history.history
        elif isinstance(history, dict):
            # Check if it's progressive training history
            if any(isinstance(v, dict) for v in history.values()):
                # Combine all stages
                history_data = {}
                for stage_hist in history.values():
                    if hasattr(stage_hist, 'history'):
                        stage_data = stage_hist.history
                    else:
                        stage_data = stage_hist
                    
                    for key, values in stage_data.items():
                        if key not in history_data:
                            history_data[key] = []
                        history_data[key].extend(values)
            else:
                history_data = history
        else:
            self.logger.warning("Unknown history format")
            return
        
        # Plot accuracy
        if 'accuracy' in history_data:
            axes[0, 0].plot(history_data['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in history_data:
            axes[0, 0].plot(history_data['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot loss
        if 'loss' in history_data:
            axes[0, 1].plot(history_data['loss'], label='Training Loss')
        if 'val_loss' in history_data:
            axes[0, 1].plot(history_data['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot precision
        if 'precision' in history_data:
            axes[1, 0].plot(history_data['precision'], label='Training Precision')
        if 'val_precision' in history_data:
            axes[1, 0].plot(history_data['val_precision'], label='Validation Precision')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Plot recall
        if 'recall' in history_data:
            axes[1, 1].plot(history_data['recall'], label='Training Recall')
        if 'val_recall' in history_data:
            axes[1, 1].plot(history_data['val_recall'], label='Validation Recall')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Training curves saved to: {save_path}")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_path = f"reports/training_curves_{timestamp}.png"
            plt.savefig(default_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Training curves saved to: {default_path}")
        
        plt.close()
    
    def benchmark_inference_speed(self, dataset: tf.data.Dataset, 
                                num_samples: int = 1000) -> Dict[str, float]:
        """Benchmark inference speed.
        
        Args:
            dataset: Dataset for benchmarking.
            num_samples: Number of samples for benchmarking.
            
        Returns:
            Dictionary containing speed metrics.
        """
        self.logger.info("Benchmarking inference speed")
        
        # Get sample images
        sample_images = []
        dataset_iter = iter(dataset)
        
        for batch in dataset_iter:
            if len(batch) == 2:
                images, _ = batch
            else:
                images = batch
            
            sample_images.extend(images.numpy())
            
            if len(sample_images) >= num_samples:
                break
        
        sample_images = np.array(sample_images[:num_samples])
        
        # Benchmark single image inference
        start_time = time.time()
        for i in range(num_samples):
            _ = self.model.model.predict(sample_images[i:i+1], verbose=0)
        single_image_time = (time.time() - start_time) / num_samples
        
        # Benchmark batch inference
        batch_sizes = [1, 8, 16, 32, 64]
        batch_times = {}
        
        for batch_size in batch_sizes:
            if batch_size > num_samples:
                continue
            
            num_batches = num_samples // batch_size
            start_time = time.time()
            
            for i in range(num_batches):
                start_idx = i * batch_size
                end_idx = start_idx + batch_size
                _ = self.model.model.predict(sample_images[start_idx:end_idx], verbose=0)
            
            batch_time = (time.time() - start_time) / num_batches
            batch_times[f"batch_size_{batch_size}"] = batch_time
        
        speed_metrics = {
            "single_image_inference_time_ms": single_image_time * 1000,
            "images_per_second": 1.0 / single_image_time,
            **batch_times
        }
        
        self.logger.info(f"Inference benchmark completed: {speed_metrics['images_per_second']:.2f} images/second")
        
        return speed_metrics
    
    def generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                     class_names: Optional[List[str]] = None) -> str:
        """Generate detailed classification report.
        
        Args:
            y_true: True labels.
            y_pred: Predicted probabilities.
            class_names: List of class names.
            
        Returns:
            Classification report string.
        """
        if class_names is None:
            class_names = [f"Class_{i}" for i in range(self.config.data.num_classes)]
        
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        report = classification_report(
            y_true, y_pred_classes,
            target_names=class_names,
            digits=4,
            zero_division=0
        )
        
        return report
    
    def run_full_evaluation(self, test_dataset: tf.data.Dataset,
                           training_history: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run comprehensive model evaluation.
        
        Args:
            test_dataset: Test dataset.
            training_history: Training history for plotting curves.
            
        Returns:
            Complete evaluation results.
        """
        self.logger.info("Starting comprehensive model evaluation")
        
        # Get predictions
        predictions, true_labels = self.predict_dataset(test_dataset)
        
        # Calculate metrics
        basic_metrics = self.calculate_basic_metrics(true_labels, predictions)
        self.evaluation_results["basic_metrics"] = basic_metrics
        
        # Generate confusion matrix
        cm = self.generate_confusion_matrix(true_labels, predictions)
        self.evaluation_results["confusion_matrix"] = cm.tolist()
        
        # Plot confusion matrix
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        cm_path = f"reports/confusion_matrix_{timestamp}.png"
        self.plot_confusion_matrix(cm, save_path=cm_path)
        self.evaluation_results["confusion_matrix_plot"] = cm_path
        
        # Analyze misclassifications
        misclassifications = self.analyze_misclassifications(test_dataset)
        self.evaluation_results["misclassification_analysis"] = misclassifications
        
        # Generate classification report
        dataset_manager = get_dataset_manager()
        class_names = dataset_manager.get_class_names()
        classification_report_str = self.generate_classification_report(
            true_labels, predictions, class_names
        )
        self.evaluation_results["classification_report"] = classification_report_str
        
        # Benchmark inference speed
        speed_metrics = self.benchmark_inference_speed(test_dataset)
        self.evaluation_results["inference_speed"] = speed_metrics
        
        # Plot training curves if history is provided
        if training_history is not None:
            curves_path = f"reports/training_curves_{timestamp}.png"
            self.plot_training_curves(training_history, save_path=curves_path)
            self.evaluation_results["training_curves_plot"] = curves_path
        
        # Add model information
        self.evaluation_results["model_info"] = self.model.get_model_info()
        
        # Save evaluation results
        self._save_evaluation_results()
        
        self.logger.info("Comprehensive evaluation completed")
        
        return self.evaluation_results
    
    def _save_evaluation_results(self) -> None:
        """Save evaluation results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = f"reports/evaluation_results_{timestamp}.json"
        
        # Ensure results are JSON serializable
        serializable_results = {}
        for key, value in self.evaluation_results.items():
            if isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            else:
                serializable_results[key] = value
        
        Path(results_path).parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2, default=str)
        
        self.logger.info(f"Evaluation results saved to: {results_path}")


@log_performance
def evaluate_model(model_path: str, model_type: str = "custom_cnn",
                  test_dataset: Optional[tf.data.Dataset] = None,
                  training_history: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Evaluate a model with default configuration.
    
    Args:
        model_path: Path to the trained model.
        model_type: Type of model.
        test_dataset: Test dataset. If None, loads from dataset manager.
        training_history: Training history for plotting curves.
        
    Returns:
        Evaluation results dictionary.
    """
    evaluator = ModelEvaluator(model_path, model_type)
    
    if test_dataset is None:
        dataset_manager = get_dataset_manager()
        datasets = dataset_manager.load_datasets(create_test_set=True)
        test_dataset = datasets["test"]
    
    return evaluator.run_full_evaluation(test_dataset, training_history)
