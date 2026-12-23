"""Data preprocessing module for the Traffic Sign Recognition system.

This module handles image preprocessing, normalization, and data preparation
for training and inference pipelines.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional, Union, Dict, Any
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from .config import get_config
from .exceptions import CorruptImageError, DataValidationError
from .logger import get_logger


class ImagePreprocessor:
    """Handles image preprocessing operations for traffic sign recognition."""
    
    def __init__(self, target_size: Optional[Tuple[int, int]] = None):
        """Initialize image preprocessor.
        
        Args:
            target_size: Target size for resizing images. If None, uses config default.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        self.target_size = tuple(target_size or config.data.image_size)
        self.num_classes = config.data.num_classes
        
        self.logger.info(f"Image preprocessor initialized with target size: {self.target_size}")
    
    def load_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """Load and validate an image file.
        
        Args:
            image_path: Path to the image file.
            
        Returns:
            Loaded image as numpy array.
            
        Raises:
            CorruptImageError: If image cannot be loaded or is invalid.
        """
        try:
            image_path = Path(image_path)
            
            # Load image using OpenCV
            image = cv2.imread(str(image_path))
            
            if image is None:
                raise CorruptImageError(str(image_path), "Cannot read image file")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            return image
            
        except Exception as e:
            if isinstance(e, CorruptImageError):
                raise
            raise CorruptImageError(str(image_path), f"Error loading image: {str(e)}")
    
    def resize_image(self, image: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Resize image to target size.
        
        Args:
            image: Input image array.
            target_size: Target size as (height, width). If None, uses default.
            
        Returns:
            Resized image array.
        """
        target = target_size or self.target_size
        
        # Use INTER_AREA for shrinking, INTER_CUBIC for enlargement
        if image.shape[0] > target[0] or image.shape[1] > target[1]:
            interpolation = cv2.INTER_AREA
        else:
            interpolation = cv2.INTER_CUBIC
        
        resized = cv2.resize(image, (target[1], target[0]), interpolation=interpolation)
        
        return resized
    
    def normalize_image(self, image: np.ndarray, method: str = "standard") -> np.ndarray:
        """Normalize image pixel values.
        
        Args:
            image: Input image array.
            method: Normalization method ("standard", "minmax", "imagenet").
            
        Returns:
            Normalized image array.
        """
        image = image.astype(np.float32)
        
        if method == "standard":
            # Standard normalization to [0, 1]
            image = image / 255.0
        elif method == "minmax":
            # Min-max normalization
            image = (image - image.min()) / (image.max() - image.min())
        elif method == "imagenet":
            # ImageNet preprocessing (for transfer learning)
            image = image / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = (image - mean) / std
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        return image
    
    def preprocess_image(self, image: Union[str, Path, np.ndarray], 
                        normalize: bool = True,
                        method: str = "standard") -> np.ndarray:
        """Complete preprocessing pipeline for a single image.
        
        Args:
            image: Input image (path or array).
            normalize: Whether to normalize the image.
            method: Normalization method.
            
        Returns:
            Preprocessed image array.
        """
        # Load image if path is provided
        if isinstance(image, (str, Path)):
            image = self.load_image(image)
        
        # Resize image
        processed = self.resize_image(image)
        
        # Normalize if requested
        if normalize:
            processed = self.normalize_image(processed, method)
        
        return processed
    
    def batch_preprocess(self, image_paths: List[Union[str, Path]], 
                        labels: Optional[List[int]] = None,
                        normalize: bool = True,
                        method: str = "standard") -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Preprocess a batch of images.
        
        Args:
            image_paths: List of image paths.
            labels: Optional list of labels corresponding to images.
            normalize: Whether to normalize images.
            method: Normalization method.
            
        Returns:
            Preprocessed images array, and labels if provided.
        """
        self.logger.info(f"Preprocessing batch of {len(image_paths)} images")
        
        processed_images = []
        valid_indices = []
        
        for i, img_path in enumerate(image_paths):
            try:
                processed = self.preprocess_image(img_path, normalize, method)
                processed_images.append(processed)
                valid_indices.append(i)
            except CorruptImageError as e:
                self.logger.warning(f"Skipping corrupt image: {e}")
                continue
        
        if not processed_images:
            raise DataValidationError("batch_preprocessing", "No valid images", "All images were corrupt")
        
        # Convert to numpy array
        images_array = np.array(processed_images)
        
        if labels is not None:
            # Filter labels to match valid images
            valid_labels = [labels[i] for i in valid_indices]
            return images_array, np.array(valid_labels)
        
        return images_array
    
    def convert_to_one_hot(self, labels: np.ndarray) -> np.ndarray:
        """Convert integer labels to one-hot encoding.
        
        Args:
            labels: Array of integer labels.
            
        Returns:
            One-hot encoded labels array.
        """
        return tf.keras.utils.to_categorical(labels, num_classes=self.num_classes)
    
    def apply_histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """Apply histogram equalization to enhance image contrast.
        
        Args:
            image: Input image array.
            
        Returns:
            Contrast-enhanced image array.
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Apply histogram equalization to L channel
        lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return enhanced
    
    def apply_clahe(self, image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
        
        Args:
            image: Input image array.
            clip_limit: Threshold for contrast limiting.
            tile_grid_size: Size of the grid for histogram equalization.
            
        Returns:
            CLAHE-enhanced image array.
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return enhanced


class DataPreparation:
    """Handles data preparation and dataset creation for training."""
    
    def __init__(self, dataset_path: Optional[str] = None):
        """Initialize data preparation.
        
        Args:
            dataset_path: Path to the dataset. If None, uses config default.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        self.dataset_path = Path(dataset_path or config.data.raw_path)
        self.preprocessor = ImagePreprocessor()
        
        self.validation_split = config.data.validation_split
        self.test_split = config.data.test_split
        self.batch_size = config.data.batch_size
        
        self.logger.info(f"Data preparation initialized with dataset path: {self.dataset_path}")
    
    def load_dataset_metadata(self) -> Dict[str, pd.DataFrame]:
        """Load dataset metadata from CSV files.
        
        Returns:
            Dictionary containing DataFrames for train, test, and meta data.
        """
        self.logger.info("Loading dataset metadata")
        
        metadata = {}
        
        # Load training data
        train_csv = self.dataset_path / "Train.csv"
        if train_csv.exists():
            metadata["train"] = pd.read_csv(train_csv)
            self.logger.info(f"Loaded training metadata: {len(metadata['train'])} samples")
        
        # Load test data
        test_csv = self.dataset_path / "Test.csv"
        if test_csv.exists():
            metadata["test"] = pd.read_csv(test_csv)
            self.logger.info(f"Loaded test metadata: {len(metadata['test'])} samples")
        
        # Load meta data
        meta_csv = self.dataset_path / "Meta.csv"
        if meta_csv.exists():
            metadata["meta"] = pd.read_csv(meta_csv)
            self.logger.info(f"Loaded metadata: {len(metadata['meta'])} entries")
        
        return metadata
    
    def get_image_paths_and_labels(self, split: str = "train") -> Tuple[List[str], List[int]]:
        """Get image paths and labels for a specific dataset split.
        
        Args:
            split: Dataset split ("train", "test").
            
        Returns:
            Tuple of (image_paths, labels).
        """
        metadata = self.load_dataset_metadata()
        
        if split not in metadata:
            raise ValueError(f"Split '{split}' not found in metadata")
        
        df = metadata[split]
        
        # Construct full image paths
        if split == "train":
            image_paths = [
                str(self.dataset_path / "Train" / str(class_id) / filename)
                for filename, class_id in zip(df["Filename"], df["ClassId"])
            ]
        else:  # test
            image_paths = [
                str(self.dataset_path / "Test" / filename)
                for filename in df["Filename"]
            ]
        
        labels = df["ClassId"].tolist()
        
        return image_paths, labels
    
    def create_train_val_split(self, image_paths: List[str], labels: List[int], 
                              stratify: bool = True) -> Tuple[List[str], List[str], List[int], List[int]]:
        """Create training and validation splits.
        
        Args:
            image_paths: List of image paths.
            labels: List of corresponding labels.
            stratify: Whether to use stratified splitting.
            
        Returns:
            Tuple of (train_paths, val_paths, train_labels, val_labels).
        """
        self.logger.info(f"Creating train/validation split with ratio {1-self.validation_split}:{self.validation_split}")
        
        if stratify:
            train_paths, val_paths, train_labels, val_labels = train_test_split(
                image_paths, labels,
                test_size=self.validation_split,
                random_state=42,
                stratify=labels
            )
        else:
            train_paths, val_paths, train_labels, val_labels = train_test_split(
                image_paths, labels,
                test_size=self.validation_split,
                random_state=42
            )
        
        self.logger.info(f"Split created - Train: {len(train_paths)}, Val: {len(val_paths)}")
        
        return train_paths, val_paths, train_labels, val_labels
    
    def create_tf_dataset(self, image_paths: List[str], 
                         labels: Optional[List[int]] = None,
                         batch_size: Optional[int] = None,
                         shuffle: bool = True,
                         augment: bool = False,
                         target_size: Optional[Tuple[int, int]] = None) -> tf.data.Dataset:
        """Create TensorFlow dataset from image paths and labels.
        
        Args:
            image_paths: List of image paths.
            labels: Optional list of labels.
            batch_size: Batch size. If None, uses config default.
            shuffle: Whether to shuffle the dataset.
            augment: Whether to apply data augmentation.
            target_size: Target image size. If None, uses config default.
            
        Returns:
            TensorFlow dataset.
        """
        batch_sz = batch_size or self.batch_size
        
        def load_and_preprocess(path, label=None):
            """Load and preprocess a single image."""
            # Load image
            image = tf.io.read_file(path)
            image = tf.image.decode_image(image, channels=3, expand_animations=False)
            image = tf.cast(image, tf.float32)
            
            # Resize
            target = target_size or self.preprocessor.target_size
            image = tf.image.resize(image, target)
            
            # Normalize
            image = image / 255.0
            
            if augment:
                # Apply data augmentation
                image = tf.image.random_flip_left_right(image)
                image = tf.image.random_brightness(image, 0.2)
                image = tf.image.random_contrast(image, 0.8, 1.2)
                shape = image.shape
                size = tf.shape(image)[:2]
                scale = tf.random.uniform([], 0.9, 1.1)
                new_size = tf.cast(tf.cast(size, tf.float32) * scale, tf.int32)
                image = tf.image.resize(image, new_size)
                image = tf.image.resize_with_crop_or_pad(image, size[0], size[1])
                image.set_shape(shape)
            
            if label is not None:
                # Convert label to one-hot
                one_hot_label = tf.one_hot(label, depth=self.preprocessor.num_classes)
                return image, one_hot_label
            
            return image
        
        # Create dataset
        if labels is not None:
            dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
            dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        else:
            dataset = tf.data.Dataset.from_tensor_slices(image_paths)
            dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Shuffle if requested
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(image_paths))
        
        # Batch and prefetch
        dataset = dataset.batch(batch_sz)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    def prepare_datasets(self, create_test_set: bool = True) -> Dict[str, tf.data.Dataset]:
        """Prepare all datasets (train, validation, test) for training.
        
        Args:
            create_test_set: Whether to create a test set from training data.
            
        Returns:
            Dictionary containing TensorFlow datasets.
        """
        self.logger.info("Preparing datasets for training")
        
        # Load training data
        train_paths, train_labels = self.get_image_paths_and_labels("train")
        
        # Create train/validation split
        train_paths, val_paths, train_labels, val_labels = self.create_train_val_split(
            train_paths, train_labels
        )
        
        # Create datasets
        datasets = {}
        
        # Training dataset with augmentation
        datasets["train"] = self.create_tf_dataset(
            train_paths, train_labels,
            shuffle=True,
            augment=True
        )
        
        # Validation dataset without augmentation
        datasets["validation"] = self.create_tf_dataset(
            val_paths, val_labels,
            shuffle=False,
            augment=False
        )
        
        # Test dataset (if requested)
        if create_test_set:
            # Further split training data for test set
            test_size = int(len(train_paths) * self.test_split / (1 - self.validation_split))
            test_paths, train_paths, test_labels, train_labels = train_test_split(
                train_paths, train_labels,
                test_size=len(train_paths) - test_size,
                random_state=42,
                stratify=train_labels
            )
            
            # Recreate training dataset
            datasets["train"] = self.create_tf_dataset(
                train_paths, train_labels,
                shuffle=True,
                augment=True
            )
            
            # Create test dataset
            datasets["test"] = self.create_tf_dataset(
                test_paths, test_labels,
                shuffle=False,
                augment=False
            )
        
        self.logger.info("Datasets prepared successfully")
        
        # Log dataset information
        for name, dataset in datasets.items():
            self.logger.info(f"{name.capitalize()} dataset: {dataset}")
        
        return datasets
    
    def save_dataset_info(self, datasets: Dict[str, tf.data.Dataset], output_path: str) -> None:
        """Save dataset information to file.
        
        Args:
            datasets: Dictionary of datasets.
            output_path: Path to save the information.
        """
        import json
        from pathlib import Path
        
        info_path = Path(output_path)
        info_path.parent.mkdir(parents=True, exist_ok=True)
        
        dataset_info = {}
        
        for name, dataset in datasets.items():
            # Count samples
            sample_count = sum(1 for _ in dataset)
            
            dataset_info[name] = {
                "sample_count": sample_count,
                "batch_size": self.batch_size,
                "steps_per_epoch": sample_count // self.batch_size
            }
        
        with open(info_path, 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        self.logger.info(f"Dataset information saved to: {output_path}")


def prepare_training_data(dataset_path: Optional[str] = None) -> Dict[str, tf.data.Dataset]:
    """Prepare training data with default parameters.
    
    Args:
        dataset_path: Path to the dataset. If None, uses config default.
        
    Returns:
        Dictionary containing prepared datasets.
    """
    preparer = DataPreparation(dataset_path)
    return preparer.prepare_datasets()
