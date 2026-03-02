"""Training pipeline module for the Traffic Sign Recognition system.

This module provides a comprehensive training pipeline with MLflow integration,
early stopping, learning rate scheduling, and experiment tracking.
"""

import os
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau
import mlflow
import mlflow.tensorflow
import mlflow.keras

from .config import get_config
from .model_custom import CustomCNN, LearningRateScheduler, ModelCheckpointExtended
from .model_transfer import TransferLearningModel
from .dataset import get_dataset_manager
from .experiment_tracking import ExperimentTracker
from .exceptions import TrainingError, ExperimentTrackingError
from .logger import get_logger, log_performance
from .reproducibility import setup_reproducibility


class TrainingPipeline:
    """Comprehensive training pipeline with experiment tracking."""
    
    def __init__(self, model_type: str = "custom_cnn",
                 experiment_name: Optional[str] = None,
                 config_overrides: Optional[Dict[str, Any]] = None):
        """Initialize training pipeline.
        
        Args:
            model_type: Type of model to train ("custom_cnn" or "transfer_learning").
            experiment_name: Name for MLflow experiment.
            config_overrides: Configuration overrides.
        """
        self.logger = get_logger(__name__)
        self.config = get_config()
        
        # Apply config overrides
        if config_overrides:
            self._apply_config_overrides(config_overrides)
        
        # Training configuration
        self.model_type = model_type
        self.experiment_name = experiment_name or self.config.mlflow.experiment_name
        
        # Initialize components
        self.dataset_manager = get_dataset_manager()
        self.experiment_tracker = ExperimentTracker(self.experiment_name)
        self.model = None
        
        # Training state
        self.training_history = None
        self.best_model_path = None
        self.training_start_time = None
        self.training_end_time = None
        
        self.logger.info(f"TrainingPipeline initialized: model_type={model_type}, "
                        f"experiment={self.experiment_name}")
    
    def _apply_config_overrides(self, overrides: Dict[str, Any]) -> None:
        """Apply configuration overrides.
        
        Args:
            overrides: Dictionary of configuration overrides.
        """
        for key, value in overrides.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
                self.logger.info(f"Applied config override: {key} = {value}")
    
    def setup_model(self) -> None:
        """Setup and build the model for training."""
        self.logger.info(f"Setting up {self.model_type} model")
        
        try:
            if self.model_type == "custom_cnn":
                self.model = CustomCNN(
                    model_config=self.config.custom_cnn.__dict__
                )
                self.model.build_model()
                self.model.compile_model()
                
            elif self.model_type == "transfer_learning":
                self.model = TransferLearningModel(
                    model_config=self.config.transfer_learning.__dict__
                )
                self.model.build_model()
                self.model.compile_model()
                
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")
            
            # Log model architecture
            model_summary = self.model.get_model_summary()
            self.logger.info(f"Model architecture:\n{model_summary}")
            
            # Log model info to experiment tracker
            model_info = self.model.get_model_info()
            self.experiment_tracker.log_model_info(model_info)
            
        except Exception as e:
            raise TrainingError(self.model_type, None, f"Failed to setup model: {str(e)}")
    
    def setup_callbacks(self, model_save_path: str) -> List[Callback]:
        """Setup training callbacks.
        
        Args:
            model_save_path: Path to save the best model.
            
        Returns:
            List of training callbacks.
        """
        callbacks = []
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_accuracy',
            patience=self.config.training.early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Learning rate reduction
        reduce_lr = ReduceLROnPlateau(
            monitor='val_accuracy',
            factor=0.5,
            patience=self.config.training.reduce_lr_patience,
            min_lr=self.config.training.min_lr,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # Model checkpoint
        checkpoint = ModelCheckpointExtended(
            filepath=model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            save_weights_only=False
        )
        callbacks.append(checkpoint)
        
        # Custom learning rate scheduler
        lr_scheduler = LearningRateScheduler(
            initial_lr=0.001,
            warmup_epochs=5,
            total_epochs=self.config.training.epochs
        )
        callbacks.append(lr_scheduler)
        
        # MLflow callback
        mlflow_callback = MLflowCallback()
        callbacks.append(mlflow_callback)
        
        return callbacks
    
    def prepare_data(self, validate_data: bool = True) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """Prepare training, validation, and test datasets.
        
        Args:
            validate_data: Whether to validate dataset before training.
            
        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset).
        """
        self.logger.info("Preparing training data")
        
        if validate_data:
            # Validate dataset
            validation_results = self.dataset_manager.validate_dataset(sample_size=1000)
            if not validation_results["overall_valid"]:
                self.logger.warning("Dataset validation failed, proceeding anyway")
        
        # Load datasets
        datasets = self.dataset_manager.load_datasets(create_test_set=True)
        
        train_dataset = datasets["train"]
        val_dataset = datasets["validation"]
        test_dataset = datasets["test"]
        
        # Log dataset information
        dataset_info = self.dataset_manager.get_data_statistics()
        self.experiment_tracker.log_dataset_info(dataset_info)
        
        self.logger.info("Data preparation completed")
        
        return train_dataset, val_dataset, test_dataset
    
    def train_model(self, train_dataset: tf.data.Dataset,
                   val_dataset: tf.data.Dataset,
                   model_save_path: Optional[str] = None) -> Dict[str, Any]:
        """Train the model.
        
        Args:
            train_dataset: Training dataset.
            val_dataset: Validation dataset.
            model_save_path: Path to save the best model.
            
        Returns:
            Training history dictionary.
        """
        self.logger.info("Starting model training")
        self.training_start_time = time.time()
        
        # Setup model save path
        if model_save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_save_path = f"models/{self.model_type}_{timestamp}_best.h5"
        
        self.best_model_path = model_save_path
        
        # Create save directory
        Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Setup callbacks
        callbacks = self.setup_callbacks(model_save_path)
        
        # Log training parameters
        training_params = {
            "model_type": self.model_type,
            "epochs": self.config.training.epochs,
            "batch_size": self.config.data.batch_size,
            "optimizer": "adam",
            "learning_rate": 0.001,
            "loss_function": "categorical_crossentropy"
        }
        self.experiment_tracker.log_training_params(training_params)
        
        try:
            # Start training
            with self.experiment_tracker.start_run():
                if self.model_type == "transfer_learning":
                    # Use progressive training for transfer learning
                    self.training_history = self.model.train_progressive(
                        train_dataset, val_dataset, callbacks
                    )
                else:
                    # Standard training for custom CNN
                    self.training_history = self.model.model.fit(
                        train_dataset,
                        validation_data=val_dataset,
                        epochs=self.config.training.epochs,
                        callbacks=callbacks,
                        verbose=1
                    )
                
                # Log training completion
                self.training_end_time = time.time()
                training_time = self.training_end_time - self.training_start_time
                
                self.experiment_tracker.log_metric("training_time_seconds", training_time)
                self.logger.info(f"Training completed in {training_time:.2f} seconds")
                
                # Save final model
                final_model_path = model_save_path.replace("_best", "_final")
                self.model.save_model(final_model_path)
                
                return self.training_history
                
        except Exception as e:
            raise TrainingError(self.model_type, None, f"Training failed: {str(e)}")
    
    def evaluate_model(self, test_dataset: tf.data.Dataset) -> Dict[str, Any]:
        """Evaluate the trained model on test set.
        
        Args:
            test_dataset: Test dataset.
            
        Returns:
            Evaluation results dictionary.
        """
        self.logger.info("Starting model evaluation")
        
        try:
            # Load best model
            if self.best_model_path and Path(self.best_model_path).exists():
                self.model.load_model(self.best_model_path)
            
            # Evaluate on test set
            evaluation_results = self.model.model.evaluate(test_dataset, verbose=1)
            
            # Parse results
            metric_names = self.model.model.metrics_names
            results_dict = dict(zip(metric_names, evaluation_results))
            
            # Log evaluation results
            self.experiment_tracker.log_evaluation_results(results_dict)
            
            self.logger.info(f"Evaluation completed: {results_dict}")
            
            return results_dict
            
        except Exception as e:
            raise TrainingError(self.model_type, None, f"Evaluation failed: {str(e)}")
    
    def run_full_pipeline(self, validate_data: bool = True,
                         save_model: bool = True) -> Dict[str, Any]:
        """Run the complete training pipeline.
        
        Args:
            validate_data: Whether to validate dataset before training.
            save_model: Whether to save the trained model.
            
        Returns:
            Complete pipeline results dictionary.
        """
        self.logger.info("Starting full training pipeline")
        
        # Setup reproducibility
        setup_reproducibility()
        
        # Setup model
        self.setup_model()
        
        # Prepare data
        train_dataset, val_dataset, test_dataset = self.prepare_data(validate_data)
        
        # Train model
        training_history = self.train_model(train_dataset, val_dataset)
        
        # Evaluate model
        evaluation_results = self.evaluate_model(test_dataset)
        
        # Compile results
        pipeline_results = {
            "model_type": self.model_type,
            "training_history": training_history,
            "evaluation_results": evaluation_results,
            "best_model_path": self.best_model_path,
            "training_time": self.training_end_time - self.training_start_time if self.training_end_time else None,
            "model_info": self.model.get_model_info()
        }
        
        # Save pipeline results
        self._save_pipeline_results(pipeline_results)
        
        self.logger.info("Full training pipeline completed successfully")
        
        return pipeline_results
    
    def _save_pipeline_results(self, results: Dict[str, Any]) -> None:
        """Save pipeline results to file.
        
        Args:
            results: Pipeline results dictionary.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = f"experiments/training_results_{self.model_type}_{timestamp}.json"
        
        # Convert non-serializable objects
        serializable_results = {}
        for key, value in results.items():
            if key == "training_history":
                if hasattr(value, 'history'):
                    serializable_results[key] = value.history
                elif isinstance(value, dict):
                    # For progressive training history
                    serializable_results[key] = {
                        stage: history.history if hasattr(history, 'history') else history
                        for stage, history in value.items()
                    }
            else:
                serializable_results[key] = value
        
        # Save results
        Path(results_path).parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2, default=str)
        
        self.logger.info(f"Pipeline results saved to: {results_path}")


class MLflowCallback(Callback):
    """MLflow callback for real-time experiment tracking."""
    
    def __init__(self):
        """Initialize MLflow callback."""
        super().__init__()
        self.logger = get_logger(__name__)
    
    def on_epoch_end(self, epoch, logs=None):
        """Log metrics at the end of each epoch."""
        logs = logs or {}
        
        try:
            # Log all metrics
            for metric, value in logs.items():
                mlflow.log_metric(metric, value, step=epoch)
            
        except Exception as e:
            self.logger.warning(f"Failed to log metrics to MLflow: {e}")


@log_performance
def train_model(model_type: str = "custom_cnn",
               experiment_name: Optional[str] = None,
               config_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Train a model with default pipeline configuration.
    
    Args:
        model_type: Type of model to train.
        experiment_name: Name for MLflow experiment.
        config_overrides: Configuration overrides.
        
    Returns:
        Training results dictionary.
    """
    pipeline = TrainingPipeline(model_type, experiment_name, config_overrides)
    return pipeline.run_full_pipeline()


def compare_models(model_types: List[str] = None,
                  experiment_name: str = "model_comparison") -> Dict[str, Any]:
    """Compare multiple models with the same dataset.
    
    Args:
        model_types: List of model types to compare.
        experiment_name: Name for comparison experiment.
        
    Returns:
        Comparison results dictionary.
    """
    logger = get_logger(__name__)
    
    if model_types is None:
        model_types = ["custom_cnn", "transfer_learning"]
    
    logger.info(f"Starting model comparison: {model_types}")
    
    comparison_results = {}
    
    for model_type in model_types:
        logger.info(f"Training {model_type}")
        
        try:
            # Train model
            pipeline = TrainingPipeline(
                model_type=model_type,
                experiment_name=f"{experiment_name}_{model_type}"
            )
            
            results = pipeline.run_full_pipeline(validate_data=False)
            comparison_results[model_type] = results
            
        except Exception as e:
            logger.error(f"Failed to train {model_type}: {e}")
            comparison_results[model_type] = {"error": str(e)}
    
    # Save comparison results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    comparison_path = f"experiments/model_comparison_{timestamp}.json"
    
    Path(comparison_path).parent.mkdir(parents=True, exist_ok=True)
    with open(comparison_path, 'w') as f:
        json.dump(comparison_results, f, indent=2, default=str)
    
    logger.info(f"Model comparison completed. Results saved to: {comparison_path}")
    
    return comparison_results
