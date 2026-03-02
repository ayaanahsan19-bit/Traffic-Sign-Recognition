"""Data validation module for the Traffic Sign Recognition dataset.

This module provides comprehensive validation of the GTSRB dataset structure,
CSV files, and image integrity to ensure data quality before training.
"""

import os
import csv
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict

import cv2
import numpy as np

from .config import get_config
from .exceptions import (
    DatasetNotFoundError,
    InvalidDatasetStructureError,
    CorruptImageError,
    DataValidationError
)
from .logger import get_logger


class DatasetValidator:
    """Validator for the GTSRB dataset structure and integrity."""
    
    def __init__(self, dataset_path: Optional[str] = None):
        """Initialize dataset validator.
        
        Args:
            dataset_path: Path to the dataset. If None, uses config default.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        self.dataset_path = Path(dataset_path or config.data.raw_path)
        self.expected_classes = set(range(config.data.num_classes))
        
        self.validation_results = {
            "structure_valid": False,
            "csv_valid": False,
            "images_valid": False,
            "issues": [],
            "statistics": {}
        }
    
    def validate_dataset_structure(self) -> bool:
        """Validate the overall dataset structure.
        
        Returns:
            True if structure is valid, False otherwise.
            
        Raises:
            DatasetNotFoundError: If dataset directory doesn't exist.
            InvalidDatasetStructureError: If structure doesn't match expectations.
        """
        self.logger.info("Validating dataset structure")
        
        try:
            # Check if dataset directory exists
            if not self.dataset_path.exists():
                raise DatasetNotFoundError(str(self.dataset_path))
            
            # Check required directories
            required_dirs = ["Train", "Test", "Meta"]
            found_dirs = []
            
            for dir_name in required_dirs:
                dir_path = self.dataset_path / dir_name
                if dir_path.exists() and dir_path.is_dir():
                    found_dirs.append(dir_name)
                else:
                    self.validation_results["issues"].append(
                        f"Missing required directory: {dir_name}"
                    )
            
            # Check required CSV files
            required_csvs = ["Train.csv", "Test.csv", "Meta.csv"]
            found_csvs = []
            
            for csv_name in required_csvs:
                csv_path = self.dataset_path / csv_name
                if csv_path.exists() and csv_path.is_file():
                    found_csvs.append(csv_name)
                else:
                    self.validation_results["issues"].append(
                        f"Missing required CSV file: {csv_name}"
                    )
            
            # Validate training directory structure
            train_dir = self.dataset_path / "Train"
            if train_dir.exists():
                class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
                found_classes = set()
                
                for class_dir in class_dirs:
                    try:
                        class_id = int(class_dir.name)
                        found_classes.add(class_id)
                    except ValueError:
                        self.validation_results["issues"].append(
                            f"Invalid class directory name: {class_dir.name}"
                        )
                
                missing_classes = self.expected_classes - found_classes
                extra_classes = found_classes - self.expected_classes
                
                if missing_classes:
                    self.validation_results["issues"].append(
                        f"Missing class directories: {sorted(missing_classes)}"
                    )
                
                if extra_classes:
                    self.validation_results["issues"].append(
                        f"Extra class directories: {sorted(extra_classes)}"
                    )
                
                self.validation_results["statistics"]["found_classes"] = len(found_classes)
                self.validation_results["statistics"]["expected_classes"] = len(self.expected_classes)
            
            # Determine if structure is valid
            structure_valid = (
                len(found_dirs) == len(required_dirs) and
                len(found_csvs) == len(required_csvs) and
                not missing_classes and
                not extra_classes
            )
            
            self.validation_results["structure_valid"] = structure_valid
            
            if structure_valid:
                self.logger.info("Dataset structure validation passed")
            else:
                self.logger.warning("Dataset structure validation failed")
            
            return structure_valid
            
        except Exception as e:
            self.logger.error(f"Error during structure validation: {e}")
            raise
    
    def validate_csv_files(self) -> bool:
        """Validate CSV file format and content.
        
        Returns:
            True if CSV files are valid, False otherwise.
        """
        self.logger.info("Validating CSV files")
        
        try:
            csv_files = ["Train.csv", "Test.csv", "Meta.csv"]
            csv_valid = True
            
            for csv_name in csv_files:
                csv_path = self.dataset_path / csv_name
                
                if not csv_path.exists():
                    self.validation_results["issues"].append(f"CSV file not found: {csv_name}")
                    csv_valid = False
                    continue
                
                try:
                    # Read CSV file
                    df = pd.read_csv(csv_path)
                    
                    # Validate Train.csv and Test.csv structure
                    if csv_name in ["Train.csv", "Test.csv"]:
                        required_columns = ["Filename", "ClassId"]
                        missing_columns = [col for col in required_columns if col not in df.columns]
                        
                        if missing_columns:
                            self.validation_results["issues"].append(
                                f"Missing columns in {csv_name}: {missing_columns}"
                            )
                            csv_valid = False
                        
                        # Validate ClassId range
                        if "ClassId" in df.columns:
                            invalid_classes = df["ClassId"][~df["ClassId"].isin(self.expected_classes)]
                            if not invalid_classes.empty:
                                self.validation_results["issues"].append(
                                    f"Invalid ClassIds in {csv_name}: {invalid_classes.unique().tolist()}"
                                )
                                csv_valid = False
                        
                        # Check for duplicate filenames
                        if "Filename" in df.columns:
                            duplicates = df["Filename"].duplicated().sum()
                            if duplicates > 0:
                                self.validation_results["issues"].append(
                                    f"Found {duplicates} duplicate filenames in {csv_name}"
                                )
                                csv_valid = False
                        
                        # Store statistics
                        self.validation_results["statistics"][f"{csv_name.lower()}_samples"] = len(df)
                    
                    # Validate Meta.csv structure
                    elif csv_name == "Meta.csv":
                        # Meta.csv typically contains class information
                        if len(df.columns) < 1:
                            self.validation_results["issues"].append(
                                f"Meta.csv appears to be empty or malformed"
                            )
                            csv_valid = False
                        
                        self.validation_results["statistics"]["meta_entries"] = len(df)
                    
                    self.logger.info(f"CSV validation passed for {csv_name}")
                    
                except Exception as e:
                    self.validation_results["issues"].append(
                        f"Error reading {csv_name}: {str(e)}"
                    )
                    csv_valid = False
            
            self.validation_results["csv_valid"] = csv_valid
            
            if csv_valid:
                self.logger.info("All CSV files validation passed")
            else:
                self.logger.warning("CSV files validation failed")
            
            return csv_valid
            
        except Exception as e:
            self.logger.error(f"Error during CSV validation: {e}")
            return False
    
    def validate_image_integrity(self, sample_size: Optional[int] = None) -> bool:
        """Validate image file integrity and format.
        
        Args:
            sample_size: Number of images to validate. If None, validates all.
            
        Returns:
            True if images are valid, False otherwise.
        """
        self.logger.info("Validating image integrity")
        
        try:
            corrupt_images = []
            processed_count = 0
            total_images = 0
            
            # Get all image paths
            image_paths = []
            
            # Training images
            train_dir = self.dataset_path / "Train"
            if train_dir.exists():
                for class_dir in train_dir.iterdir():
                    if class_dir.is_dir():
                        for img_path in class_dir.iterdir():
                            if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']:
                                image_paths.append(img_path)
            
            # Test images (if they exist in Test directory)
            test_dir = self.dataset_path / "Test"
            if test_dir.exists():
                for img_path in test_dir.iterdir():
                    if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']:
                        image_paths.append(img_path)
            
            total_images = len(image_paths)
            self.validation_results["statistics"]["total_images"] = total_images
            
            if total_images == 0:
                self.validation_results["issues"].append("No image files found")
                return False
            
            # Sample images if sample_size is specified
            if sample_size and sample_size < total_images:
                import random
                image_paths = random.sample(image_paths, sample_size)
            
            # Validate each image
            for img_path in image_paths:
                try:
                    # Try to read image
                    img = cv2.imread(str(img_path))
                    
                    if img is None:
                        raise CorruptImageError(str(img_path), "Cannot read image file")
                    
                    # Check image dimensions
                    if img.size == 0:
                        raise CorruptImageError(str(img_path), "Image has zero size")
                    
                    # Check if image has valid channels
                    if len(img.shape) not in [2, 3]:
                        raise CorruptImageError(
                            str(img_path), 
                            f"Invalid image shape: {img.shape}"
                        )
                    
                    processed_count += 1
                    
                except CorruptImageError:
                    corrupt_images.append(str(img_path))
                except Exception as e:
                    corrupt_images.append(f"{img_path}: {str(e)}")
            
            # Store results
            self.validation_results["statistics"]["validated_images"] = processed_count
            self.validation_results["statistics"]["corrupt_images"] = len(corrupt_images)
            
            if corrupt_images:
                self.validation_results["issues"].extend(
                    [f"Corrupt image: {img}" for img in corrupt_images[:10]]
                )
                if len(corrupt_images) > 10:
                    self.validation_results["issues"].append(
                        f"... and {len(corrupt_images) - 10} more corrupt images"
                    )
            
            images_valid = len(corrupt_images) == 0
            self.validation_results["images_valid"] = images_valid
            
            if images_valid:
                self.logger.info(f"Image integrity validation passed ({processed_count} images)")
            else:
                self.logger.warning(
                    f"Image integrity validation failed: {len(corrupt_images)}/{total_images} corrupt"
                )
            
            return images_valid
            
        except Exception as e:
            self.logger.error(f"Error during image validation: {e}")
            return False
    
    def analyze_class_distribution(self) -> Dict[str, any]:
        """Analyze class distribution in the dataset.
        
        Returns:
            Dictionary containing class distribution statistics.
        """
        self.logger.info("Analyzing class distribution")
        
        try:
            class_counts = defaultdict(int)
            
            # Analyze training data from CSV
            train_csv = self.dataset_path / "Train.csv"
            if train_csv.exists():
                df = pd.read_csv(train_csv)
                class_counts.update(df["ClassId"].value_counts().to_dict())
            
            # Analyze actual files in directories
            train_dir = self.dataset_path / "Train"
            if train_dir.exists():
                for class_dir in train_dir.iterdir():
                    if class_dir.is_dir():
                        try:
                            class_id = int(class_dir.name)
                            file_count = len([
                                f for f in class_dir.iterdir() 
                                if f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']
                            ])
                            class_counts[class_id] = max(class_counts[class_id], file_count)
                        except ValueError:
                            continue
            
            # Calculate statistics
            if class_counts:
                counts = list(class_counts.values())
                distribution_stats = {
                    "class_counts": dict(sorted(class_counts.items())),
                    "total_samples": sum(counts),
                    "min_samples": min(counts),
                    "max_samples": max(counts),
                    "mean_samples": np.mean(counts),
                    "std_samples": np.std(counts),
                    "median_samples": np.median(counts)
                }
                
                # Check for class imbalance
                imbalance_ratio = distribution_stats["max_samples"] / distribution_stats["min_samples"]
                distribution_stats["imbalance_ratio"] = imbalance_ratio
                
                if imbalance_ratio > 10:
                    self.validation_results["issues"].append(
                        f"High class imbalance detected: ratio = {imbalance_ratio:.2f}"
                    )
                
                self.validation_results["statistics"]["class_distribution"] = distribution_stats
                self.logger.info(f"Class distribution analysis completed: {len(class_counts)} classes")
                
                return distribution_stats
            else:
                self.validation_results["issues"].append("No class data found for distribution analysis")
                return {}
                
        except Exception as e:
            self.logger.error(f"Error during class distribution analysis: {e}")
            return {}
    
    def run_full_validation(self, sample_size: Optional[int] = None) -> Dict[str, any]:
        """Run complete dataset validation.
        
        Args:
            sample_size: Number of images to validate for integrity check.
            
        Returns:
            Complete validation results dictionary.
        """
        self.logger.info("Starting full dataset validation")
        
        # Reset validation results
        self.validation_results = {
            "structure_valid": False,
            "csv_valid": False,
            "images_valid": False,
            "issues": [],
            "statistics": {}
        }
        
        # Run all validations
        structure_valid = self.validate_dataset_structure()
        csv_valid = self.validate_csv_files()
        images_valid = self.validate_image_integrity(sample_size)
        
        # Analyze class distribution
        class_distribution = self.analyze_class_distribution()
        
        # Overall validation status
        overall_valid = structure_valid and csv_valid and images_valid
        
        validation_summary = {
            "overall_valid": overall_valid,
            "structure_valid": structure_valid,
            "csv_valid": csv_valid,
            "images_valid": images_valid,
            "issues": self.validation_results["issues"],
            "statistics": self.validation_results["statistics"],
            "class_distribution": class_distribution
        }
        
        if overall_valid:
            self.logger.info("Full dataset validation passed")
        else:
            self.logger.warning(f"Dataset validation failed with {len(self.validation_results['issues'])} issues")
        
        return validation_summary
    
    def save_validation_report(self, output_path: str) -> None:
        """Save validation report to file.
        
        Args:
            output_path: Path to save the validation report.
        """
        import json
        from pathlib import Path
        
        report_path = Path(output_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Add timestamp to report
        from datetime import datetime
        validation_report = {
            "timestamp": datetime.now().isoformat(),
            "dataset_path": str(self.dataset_path),
            "validation_results": self.validation_results
        }
        
        with open(report_path, 'w') as f:
            json.dump(validation_report, f, indent=2, default=str)
        
        self.logger.info(f"Validation report saved to: {output_path}")


def validate_dataset(dataset_path: Optional[str] = None, sample_size: Optional[int] = None) -> Dict[str, any]:
    """Validate dataset with default parameters.
    
    Args:
        dataset_path: Path to the dataset. If None, uses config default.
        sample_size: Number of images to validate for integrity check.
        
    Returns:
        Validation results dictionary.
    """
    validator = DatasetValidator(dataset_path)
    return validator.run_full_validation(sample_size)
