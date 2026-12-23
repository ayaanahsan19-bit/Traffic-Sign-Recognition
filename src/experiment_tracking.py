"""Experiment tracking module for the Traffic Sign Recognition system.

This module provides MLflow integration for experiment tracking, model logging,
and performance monitoring throughout the ML pipeline.
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import hashlib

import mlflow
import mlflow.tensorflow
import mlflow.keras
import tensorflow as tf

from .config import get_config
from .exceptions import ExperimentTrackingError
from .logger import get_logger


class ExperimentTracker:
    """MLflow-based experiment tracking for traffic sign recognition."""
    
    def __init__(self, experiment_name: str, tracking_uri: Optional[str] = None):
        """Initialize experiment tracker.
        
        Args:
            experiment_name: Name of the MLflow experiment.
            tracking_uri: MLflow tracking URI. If None, uses config default.
        """
        self.logger = get_logger(__name__)
        self.config = get_config()
        
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri or self.config.mlflow.tracking_uri
        
        # Setup MLflow
        self._setup_mlflow()
        
        # Current run context
        self.current_run = None
        
        self.logger.info(f"ExperimentTracker initialized: experiment={experiment_name}")
    
    def _setup_mlflow(self) -> None:
        """Setup MLflow configuration."""
        try:
            # Create tracking directory if it doesn't exist
            tracking_path = Path(self.tracking_uri)
            tracking_path.mkdir(parents=True, exist_ok=True)
            
            # Set tracking URI
            mlflow.set_tracking_uri(self.tracking_uri)
            
            # Create or get experiment
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                mlflow.create_experiment(self.experiment_name)
                self.logger.info(f"Created new MLflow experiment: {self.experiment_name}")
            else:
                self.logger.info(f"Using existing MLflow experiment: {self.experiment_name}")
            
            # Set experiment
            mlflow.set_experiment(self.experiment_name)
            
        except Exception as e:
            raise ExperimentTrackingError("mlflow_setup", f"Failed to setup MLflow: {str(e)}")
    
    def start_run(self, run_name: Optional[str] = None, 
                 tags: Optional[Dict[str, str]] = None) -> mlflow.ActiveRun:
        """Start a new MLflow run.
        
        Args:
            run_name: Name for the run.
            tags: Dictionary of tags for the run.
            
        Returns:
            Active MLflow run.
        """
        try:
            if run_name is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                run_name = f"run_{timestamp}"
            
            # Add default tags
            default_tags = {
                "project": "traffic_sign_recognition",
                "timestamp": datetime.now().isoformat()
            }
            
            if tags:
                default_tags.update(tags)
            
            self.current_run = mlflow.start_run(run_name=run_name, tags=default_tags)
            
            self.logger.info(f"Started MLflow run: {run_name} (ID: {self.current_run.info.run_id})")
            
            return self.current_run
            
        except Exception as e:
            raise ExperimentTrackingError("run_start", f"Failed to start run: {str(e)}")
    
    def end_run(self) -> None:
        """End the current MLflow run."""
        try:
            if self.current_run is not None:
                mlflow.end_run()
                self.logger.info(f"Ended MLflow run: {self.current_run.info.run_id}")
                self.current_run = None
            else:
                self.logger.warning("No active run to end")
                
        except Exception as e:
            raise ExperimentTrackingError("run_end", f"Failed to end run: {str(e)}")
    
    def log_param(self, key: str, value: Union[str, int, float, bool]) -> None:
        """Log a parameter to the current run.
        
        Args:
            key: Parameter key.
            value: Parameter value.
        """
        try:
            mlflow.log_param(key, value)
            
        except Exception as e:
            self.logger.warning(f"Failed to log parameter {key}: {str(e)}")
    
    def log_params(self, params: Dict[str, Union[str, int, float, bool]]) -> None:
        """Log multiple parameters to the current run.
        
        Args:
            params: Dictionary of parameters.
        """
        try:
            mlflow.log_params(params)
            
        except Exception as e:
            self.logger.warning(f"Failed to log parameters: {str(e)}")
    
    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a metric to the current run.
        
        Args:
            key: Metric key.
            value: Metric value.
            step: Step number.
        """
        try:
            mlflow.log_metric(key, value, step=step)
            
        except Exception as e:
            self.logger.warning(f"Failed to log metric {key}: {str(e)}")
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log multiple metrics to the current run.
        
        Args:
            metrics: Dictionary of metrics.
            step: Step number.
        """
        try:
            mlflow.log_metrics(metrics, step=step)
            
        except Exception as e:
            self.logger.warning(f"Failed to log metrics: {str(e)}")
    
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> None:
        """Log an artifact to the current run.
        
        Args:
            local_path: Path to the local file.
            artifact_path: Destination path in MLflow.
        """
        try:
            mlflow.log_artifact(local_path, artifact_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to log artifact {local_path}: {str(e)}")
    
    def log_artifacts(self, local_dir: str, artifact_path: Optional[str] = None) -> None:
        """Log multiple artifacts from a directory.
        
        Args:
            local_dir: Path to the local directory.
            artifact_path: Destination path in MLflow.
        """
        try:
            mlflow.log_artifacts(local_dir, artifact_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to log artifacts from {local_dir}: {str(e)}")
    
    def log_model_info(self, model_info: Dict[str, Any]) -> None:
        """Log model information.
        
        Args:
            model_info: Dictionary containing model information.
        """
        try:
            # Log model parameters
            model_params = {}
            for key, value in model_info.items():
                if isinstance(value, (str, int, float, bool)):
                    model_params[f"model_{key}"] = value
                elif isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, (str, int, float, bool)):
                            model_params[f"model_{key}_{sub_key}"] = sub_value
            
            self.log_params(model_params)
            
        except Exception as e:
            self.logger.warning(f"Failed to log model info: {str(e)}")
    
    def log_dataset_info(self, dataset_info: Dict[str, Any]) -> None:
        """Log dataset information.
        
        Args:
            dataset_info: Dictionary containing dataset information.
        """
        try:
            # Log dataset parameters
            dataset_params = {}
            for split, info in dataset_info.items():
                if isinstance(info, dict):
                    for key, value in info.items():
                        if isinstance(value, (int, float)):
                            dataset_params[f"dataset_{split}_{key}"] = value
            
            self.log_params(dataset_params)
            
        except Exception as e:
            self.logger.warning(f"Failed to log dataset info: {str(e)}")
    
    def log_training_params(self, training_params: Dict[str, Any]) -> None:
        """Log training parameters.
        
        Args:
            training_params: Dictionary containing training parameters.
        """
        try:
            self.log_params(training_params)
            
        except Exception as e:
            self.logger.warning(f"Failed to log training params: {str(e)}")
    
    def log_evaluation_results(self, evaluation_results: Dict[str, Any]) -> None:
        """Log evaluation results.
        
        Args:
            evaluation_results: Dictionary containing evaluation results.
        """
        try:
            # Log basic metrics
            if "basic_metrics" in evaluation_results:
                basic_metrics = evaluation_results["basic_metrics"]
                for key, value in basic_metrics.items():
                    if isinstance(value, (int, float)):
                        self.log_metric(f"eval_{key}", value)
            
            # Log inference speed metrics
            if "inference_speed" in evaluation_results:
                speed_metrics = evaluation_results["inference_speed"]
                for key, value in speed_metrics.items():
                    if isinstance(value, (int, float)):
                        self.log_metric(f"speed_{key}", value)
            
            # Log misclassification rate
            if "misclassification_analysis" in evaluation_results:
                misclass_analysis = evaluation_results["misclassification_analysis"]
                if "misclassification_rate" in misclass_analysis:
                    self.log_metric("eval_misclassification_rate", 
                                  misclass_analysis["misclassification_rate"])
            
        except Exception as e:
            self.logger.warning(f"Failed to log evaluation results: {str(e)}")
    
    def log_keras_model(self, model: tf.keras.Model, 
                       artifact_path: str = "model") -> None:
        """Log a Keras model to MLflow.
        
        Args:
            model: Keras model to log.
            artifact_path: Path for the model artifact.
        """
        try:
            mlflow.keras.log_model(model, artifact_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to log Keras model: {str(e)}")
    
    def log_model_file(self, model_path: str, artifact_path: str = "model") -> None:
        """Log a model file to MLflow.
        
        Args:
            model_path: Path to the model file.
            artifact_path: Path for the model artifact.
        """
        try:
            mlflow.log_artifact(model_path, artifact_path)
            
        except Exception as e:
            self.logger.warning(f"Failed to log model file: {str(e)}")
    
    def log_config_snapshot(self, config_path: str) -> None:
        """Log configuration snapshot.
        
        Args:
            config_path: Path to configuration file.
        """
        try:
            self.log_artifact(config_path, "config")
            
        except Exception as e:
            self.logger.warning(f"Failed to log config snapshot: {str(e)}")
    
    def create_experiment_summary(self) -> Dict[str, Any]:
        """Create a summary of the current experiment.
        
        Returns:
            Dictionary containing experiment summary.
        """
        try:
            # Get experiment info
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            
            # Get all runs for this experiment
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            
            # Calculate summary statistics
            summary = {
                "experiment_name": self.experiment_name,
                "experiment_id": experiment.experiment_id,
                "total_runs": len(runs),
                "creation_time": experiment.creation_time,
                "last_updated": experiment.last_update_time,
                "artifact_location": experiment.artifact_location,
                "runs": []
            }
            
            # Add run information
            for _, run in runs.iterrows():
                run_info = {
                    "run_id": run["run_id"],
                    "name": run["tags"].get("mlflow.runName", "Unnamed"),
                    "status": run["status"],
                    "start_time": run["start_time"],
                    "end_time": run["end_time"],
                    "metrics": {}
                }
                
                # Add key metrics
                key_metrics = ["accuracy", "val_accuracy", "loss", "val_loss"]
                for metric in key_metrics:
                    if metric in run.columns:
                        run_info["metrics"][metric] = run[metric]
                
                summary["runs"].append(run_info)
            
            return summary
            
        except Exception as e:
            self.logger.warning(f"Failed to create experiment summary: {str(e)}")
            return {}
    
    def save_experiment_summary(self, output_path: str) -> None:
        """Save experiment summary to file.
        
        Args:
            output_path: Path to save the summary.
        """
        try:
            summary = self.create_experiment_summary()
            
            # Save summary
            summary_path = Path(output_path)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            self.logger.info(f"Experiment summary saved to: {output_path}")
            
        except Exception as e:
            self.logger.warning(f"Failed to save experiment summary: {str(e)}")
    
    def cleanup_experiments(self, keep_last_n: int = 10) -> None:
        """Clean up old experiments, keeping only the last N runs.
        
        Args:
            keep_last_n: Number of recent runs to keep.
        """
        try:
            # Get experiment info
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            
            # Get all runs for this experiment
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            
            # Sort by start time (newest first)
            runs = runs.sort_values('start_time', ascending=False)
            
            # Delete old runs
            if len(runs) > keep_last_n:
                runs_to_delete = runs.iloc[keep_last_n:]
                
                for _, run in runs_to_delete.iterrows():
                    mlflow.delete_run(run["run_id"])
                    self.logger.info(f"Deleted old run: {run['run_id']}")
            
        except Exception as e:
            self.logger.warning(f"Failed to cleanup experiments: {str(e)}")
    
    def __enter__(self):
        """Context manager entry."""
        self.start_run()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.end_run()


class ModelRegistry:
    """Model registry for managing model versions and metadata."""
    
    def __init__(self, registry_name: str = "traffic_sign_models"):
        """Initialize model registry.
        
        Args:
            registry_name: Name of the model registry.
        """
        self.logger = get_logger(__name__)
        self.registry_name = registry_name
        
        # Create registry directory
        self.registry_path = Path("models") / "registry" / registry_name
        self.registry_path.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"ModelRegistry initialized: {registry_name}")
    
    def register_model(self, model_path: str, model_name: str, 
                      model_info: Dict[str, Any], 
                      performance_metrics: Dict[str, float]) -> str:
        """Register a model with metadata.
        
        Args:
            model_path: Path to the model file.
            model_name: Name for the model.
            model_info: Model information dictionary.
            performance_metrics: Performance metrics dictionary.
            
        Returns:
            Model version identifier.
        """
        try:
            # Generate model version
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_hash = self._calculate_model_hash(model_path)
            version = f"{model_name}_v_{timestamp}_{model_hash[:8]}"
            
            # Create model directory
            model_dir = self.registry_path / version
            model_dir.mkdir(exist_ok=True)
            
            # Copy model file
            model_file = Path(model_path)
            if model_file.is_file():
                shutil.copy2(model_file, model_dir / model_file.name)
            else:
                # Copy directory
                if model_dir.exists():
                    shutil.rmtree(model_dir / model_file.name)
                shutil.copytree(model_file, model_dir / model_file.name)
            
            # Save metadata
            metadata = {
                "version": version,
                "model_name": model_name,
                "registered_at": datetime.now().isoformat(),
                "model_info": model_info,
                "performance_metrics": performance_metrics,
                "model_hash": model_hash,
                "model_path": str(model_dir / model_file.name)
            }
            
            with open(model_dir / "metadata.json", 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            # Update registry index
            self._update_registry_index(metadata)
            
            self.logger.info(f"Model registered: {version}")
            
            return version
            
        except Exception as e:
            raise ExperimentTrackingError("model_registration", f"Failed to register model: {str(e)}")
    
    def _calculate_model_hash(self, model_path: str) -> str:
        """Calculate hash of model file for integrity checking.
        
        Args:
            model_path: Path to model file.
            
        Returns:
            SHA256 hash string.
        """
        hash_sha256 = hashlib.sha256()
        
        if Path(model_path).is_file():
            with open(model_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
        else:
            # For directories, hash all files
            for root, dirs, files in os.walk(model_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    with open(file_path, "rb") as f:
                        for chunk in iter(lambda: f.read(4096), b""):
                            hash_sha256.update(chunk)
        
        return hash_sha256.hexdigest()
    
    def _update_registry_index(self, metadata: Dict[str, Any]) -> None:
        """Update the registry index file.
        
        Args:
            metadata: Model metadata to add to index.
        """
        index_path = self.registry_path / "index.json"
        
        # Load existing index
        if index_path.exists():
            with open(index_path, 'r') as f:
                index = json.load(f)
        else:
            index = {"models": []}
        
        # Add new model
        index["models"].append(metadata)
        
        # Sort by registration date
        index["models"].sort(key=lambda x: x["registered_at"], reverse=True)
        
        # Save index
        with open(index_path, 'w') as f:
            json.dump(index, f, indent=2, default=str)
    
    def get_model_versions(self, model_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get list of registered model versions.
        
        Args:
            model_name: Filter by model name. If None, returns all models.
            
        Returns:
            List of model version dictionaries.
        """
        index_path = self.registry_path / "index.json"
        
        if not index_path.exists():
            return []
        
        with open(index_path, 'r') as f:
            index = json.load(f)
        
        models = index["models"]
        
        if model_name is not None:
            models = [m for m in models if m["model_name"] == model_name]
        
        return models
    
    def get_best_model(self, metric: str = "accuracy", 
                      model_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get the best model based on a specific metric.
        
        Args:
            metric: Metric to use for comparison.
            model_name: Filter by model name. If None, searches all models.
            
        Returns:
            Best model metadata or None if no models found.
        """
        models = self.get_model_versions(model_name)
        
        if not models:
            return None
        
        # Filter models that have the specified metric
        valid_models = [m for m in models if metric in m["performance_metrics"]]
        
        if not valid_models:
            return None
        
        # Find best model
        best_model = max(valid_models, key=lambda x: x["performance_metrics"][metric])
        
        return best_model


def get_experiment_tracker(experiment_name: str, 
                          tracking_uri: Optional[str] = None) -> ExperimentTracker:
    """Get experiment tracker instance.
    
    Args:
        experiment_name: Name of the experiment.
        tracking_uri: MLflow tracking URI.
        
    Returns:
        ExperimentTracker instance.
    """
    return ExperimentTracker(experiment_name, tracking_uri)


# Fix: allow a run to start while another is already active
_original_start_run = mlflow.start_run

def _start_run_nested(*args, **kwargs):
    kwargs.setdefault("nested", True)
    return _original_start_run(*args, **kwargs)

mlflow.start_run = _start_run_nested
