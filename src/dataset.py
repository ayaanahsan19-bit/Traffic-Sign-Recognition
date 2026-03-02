"""Dataset management module for the Traffic Sign Recognition system.

This module provides high-level dataset operations including loading,
splitting, and managing dataset metadata.
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from datetime import datetime

import numpy as np
import tensorflow as tf

from .config import get_config
from .data_validation import DatasetValidator
from .data_preprocessing import DataPreparation, ImagePreprocessor
from .exceptions import DatasetNotFoundError, DataValidationError
from .logger import get_logger


class DatasetManager:
    """High-level dataset management for traffic sign recognition."""
    
    def __init__(self, dataset_path: Optional[str] = None):
        """Initialize dataset manager.
        
        Args:
            dataset_path: Path to the dataset. If None, uses config default.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        self.dataset_path = Path(dataset_path or config.data.raw_path)
        self.validator = DatasetValidator(str(self.dataset_path))
        self.preparer = DataPreparation(str(self.dataset_path))
        self.preprocessor = ImagePreprocessor()
        
        # Cache for loaded data
        self._metadata_cache = None
        self._datasets_cache = None
        
        self.logger.info(f"Dataset manager initialized with path: {self.dataset_path}")
    
    def validate_dataset(self, sample_size: Optional[int] = None, 
                        save_report: bool = True) -> Dict[str, Any]:
        """Validate the dataset structure and integrity.
        
        Args:
            sample_size: Number of images to validate for integrity check.
            save_report: Whether to save validation report.
            
        Returns:
            Validation results dictionary.
        """
        self.logger.info("Starting dataset validation")
        
        validation_results = self.validator.run_full_validation(sample_size)
        
        if save_report:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = f"reports/validation_report_{timestamp}.json"
            self.validator.save_validation_report(report_path)
        
        return validation_results
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """Get comprehensive dataset information.
        
        Returns:
            Dictionary containing dataset statistics and metadata.
        """
        self.logger.info("Collecting dataset information")
        
        try:
            # Load metadata
            if self._metadata_cache is None:
                self._metadata_cache = self.preparer.load_dataset_metadata()
            
            metadata = self._metadata_cache
            
            # Basic statistics
            info = {
                "dataset_path": str(self.dataset_path),
                "last_updated": datetime.now().isoformat(),
                "splits": {}
            }
            
            # Training data info
            if "train" in metadata:
                train_df = metadata["train"]
                info["splits"]["train"] = {
                    "total_samples": len(train_df),
                    "unique_classes": train_df["ClassId"].nunique(),
                    "class_range": [train_df["ClassId"].min(), train_df["ClassId"].max()]
                }
                
                # Class distribution
                class_counts = train_df["ClassId"].value_counts().sort_index()
                info["splits"]["train"]["class_distribution"] = class_counts.to_dict()
                info["splits"]["train"]["min_samples_per_class"] = class_counts.min()
                info["splits"]["train"]["max_samples_per_class"] = class_counts.max()
                info["splits"]["train"]["imbalance_ratio"] = class_counts.max() / class_counts.min()
            
            # Test data info
            if "test" in metadata:
                test_df = metadata["test"]
                info["splits"]["test"] = {
                    "total_samples": len(test_df),
                    "unique_classes": test_df["ClassId"].nunique(),
                    "class_range": [test_df["ClassId"].min(), test_df["ClassId"].max()]
                }
            
            # Meta data info
            if "meta" in metadata:
                info["metadata_entries"] = len(metadata["meta"])
            
            return info
            
        except Exception as e:
            self.logger.error(f"Error collecting dataset information: {e}")
            raise DataValidationError("dataset_info_collection", "Successful collection", str(e))
    
    def load_datasets(self, force_reload: bool = False, 
                     create_test_set: bool = True) -> Dict[str, tf.data.Dataset]:
        """Load prepared datasets for training.
        
        Args:
            force_reload: Whether to force reload even if cached.
            create_test_set: Whether to create a test set.
            
        Returns:
            Dictionary containing TensorFlow datasets.
        """
        if self._datasets_cache is None or force_reload:
            self.logger.info("Loading datasets")
            self._datasets_cache = self.preparer.prepare_datasets(create_test_set)
        else:
            self.logger.info("Using cached datasets")
        
        return self._datasets_cache
    
    def get_class_names(self) -> List[str]:
        """Get class names for the dataset.
        
        Returns:
            List of class names.
        """
        # GTSRB class names (simplified version)
        class_names = [
            "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)", 
            "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
            "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
            "No passing", "No passing for vehicles over 3.5 metric tons",
            "Right-of-way at the next intersection", "Priority road", "Yield", "Stop",
            "No vehicles", "Vehicles over 3.5 metric tons prohibited", "No entry",
            "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
            "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
            "Road work", "Traffic signals", "Pedestrians", "Children crossing",
            "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
            "End of all speed and passing limits", "Turn right ahead", "Turn left ahead",
            "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
            "Keep left", "Roundabout mandatory", "End of no passing",
            "End of no passing by vehicles over 3.5 metric tons"
        ]
        
        config = get_config()
        num_classes = config.data.num_classes
        
        if len(class_names) != num_classes:
            self.logger.warning(
                f"Number of class names ({len(class_names)}) doesn't match "
                f"configured number of classes ({num_classes})"
            )
            # Generate generic class names if needed
            class_names = [f"Class_{i}" for i in range(num_classes)]
        
        return class_names
    
    def get_sample_images(self, num_samples: int = 5, 
                         class_id: Optional[int] = None) -> Tuple[List[np.ndarray], List[int]]:
        """Get sample images from the dataset.
        
        Args:
            num_samples: Number of samples to retrieve.
            class_id: Specific class to sample from. If None, samples from all classes.
            
        Returns:
            Tuple of (images, labels).
        """
        self.logger.info(f"Getting {num_samples} sample images")
        
        try:
            # Get training data paths and labels
            train_paths, train_labels = self.preparer.get_image_paths_and_labels("train")
            
            # Filter by class if specified
            if class_id is not None:
                indices = [i for i, label in enumerate(train_labels) if label == class_id]
                if not indices:
                    raise ValueError(f"No samples found for class {class_id}")
                paths = [train_paths[i] for i in indices]
                labels = [train_labels[i] for i in indices]
            else:
                paths = train_paths
                labels = train_labels
            
            # Sample randomly
            if len(paths) > num_samples:
                import random
                indices = random.sample(range(len(paths)), num_samples)
                paths = [paths[i] for i in indices]
                labels = [labels[i] for i in indices]
            
            # Load and preprocess images
            images = []
            valid_labels = []
            
            for path, label in zip(paths, labels):
                try:
                    image = self.preprocessor.preprocess_image(path, normalize=False)
                    images.append(image)
                    valid_labels.append(label)
                except Exception as e:
                    self.logger.warning(f"Skipping corrupt image {path}: {e}")
                    continue
            
            return images, valid_labels
            
        except Exception as e:
            self.logger.error(f"Error getting sample images: {e}")
            raise DataValidationError("sample_retrieval", "Successful retrieval", str(e))
    
    def analyze_dataset_quality(self) -> Dict[str, Any]:
        """Analyze dataset quality metrics.
        
        Returns:
            Dictionary containing quality analysis results.
        """
        self.logger.info("Analyzing dataset quality")
        
        try:
            quality_report = {
                "image_quality": {},
                "class_balance": {},
                "data_consistency": {}
            }
            
            # Get training data
            train_paths, train_labels = self.preparer.get_image_paths_and_labels("train")
            
            # Analyze image quality
            image_sizes = []
            corrupt_count = 0
            
            for path in train_paths[:1000]:  # Sample first 1000 images
                try:
                    image = self.preprocessor.load_image(path)
                    image_sizes.append(image.shape[:2])  # Height, width
                except Exception:
                    corrupt_count += 1
            
            if image_sizes:
                image_sizes = np.array(image_sizes)
                quality_report["image_quality"] = {
                    "sample_size": len(image_sizes),
                    "corrupt_images": corrupt_count,
                    "corrupt_rate": corrupt_count / len(image_sizes),
                    "avg_height": image_sizes[:, 0].mean(),
                    "avg_width": image_sizes[:, 1].mean(),
                    "height_std": image_sizes[:, 0].std(),
                    "width_std": image_sizes[:, 1].std(),
                    "size_variance": image_sizes.var(axis=0).mean()
                }
            
            # Analyze class balance
            unique_labels, label_counts = np.unique(train_labels, return_counts=True)
            quality_report["class_balance"] = {
                "total_classes": len(unique_labels),
                "expected_classes": get_config().data.num_classes,
                "missing_classes": set(range(get_config().data.num_classes)) - set(unique_labels),
                "min_samples": label_counts.min(),
                "max_samples": label_counts.max(),
                "mean_samples": label_counts.mean(),
                "std_samples": label_counts.std(),
                "imbalance_ratio": label_counts.max() / label_counts.min()
            }
            
            # Check data consistency
            train_df = pd.read_csv(self.dataset_path / "Train.csv")
            quality_report["data_consistency"] = {
                "csv_entries": len(train_df),
                "actual_files": len(train_paths),
                "missing_files": len(train_df) - len(train_paths),
                "duplicate_filenames": train_df["Filename"].duplicated().sum(),
                "unique_classes_in_csv": train_df["ClassId"].nunique(),
                "class_range_in_csv": [train_df["ClassId"].min(), train_df["ClassId"].max()]
            }
            
            return quality_report
            
        except Exception as e:
            self.logger.error(f"Error analyzing dataset quality: {e}")
            raise DataValidationError("quality_analysis", "Successful analysis", str(e))
    
    def create_dataset_snapshot(self, output_path: str) -> None:
        """Create a comprehensive dataset snapshot.
        
        Args:
            output_path: Path to save the snapshot.
        """
        self.logger.info("Creating dataset snapshot")
        
        try:
            snapshot = {
                "timestamp": datetime.now().isoformat(),
                "dataset_info": self.get_dataset_info(),
                "validation_results": self.validate_dataset(save_report=False),
                "quality_analysis": self.analyze_dataset_quality(),
                "class_names": self.get_class_names()
            }
            
            # Save snapshot
            snapshot_path = Path(output_path)
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(snapshot_path, 'w') as f:
                json.dump(snapshot, f, indent=2, default=str)
            
            self.logger.info(f"Dataset snapshot saved to: {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error creating dataset snapshot: {e}")
            raise DataValidationError("snapshot_creation", "Successful creation", str(e))
    
    def get_data_statistics(self) -> Dict[str, Any]:
        """Get comprehensive data statistics.
        
        Returns:
            Dictionary containing data statistics.
        """
        self.logger.info("Computing data statistics")
        
        try:
            # Load datasets
            datasets = self.load_datasets()
            
            stats = {}
            
            for split_name, dataset in datasets.items():
                # Count samples
                sample_count = 0
                for batch in dataset:
                    sample_count += batch[0].shape[0]
                
                stats[split_name] = {
                    "total_samples": sample_count,
                    "batch_size": get_config().data.batch_size,
                    "num_batches": sample_count // get_config().data.batch_size,
                    "steps_per_epoch": sample_count // get_config().data.batch_size
                }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error computing data statistics: {e}")
            raise DataValidationError("statistics_computation", "Successful computation", str(e))
    
    def clear_cache(self) -> None:
        """Clear cached data."""
        self._metadata_cache = None
        self._datasets_cache = None
        self.logger.info("Dataset cache cleared")


def get_dataset_manager(dataset_path: Optional[str] = None) -> DatasetManager:
    """Get dataset manager instance.
    
    Args:
        dataset_path: Path to the dataset. If None, uses config default.
        
    Returns:
        Dataset manager instance.
    """
    return DatasetManager(dataset_path)
