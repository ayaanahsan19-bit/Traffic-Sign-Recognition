"""Data augmentation module for the Traffic Sign Recognition system.

This module provides comprehensive data augmentation techniques specifically
tailored for traffic sign images to improve model generalization.
"""

import random
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import tensorflow as tf
from tensorflow.keras.layers import Layer
import cv2

from .config import get_config
from .logger import get_logger


class TrafficSignAugmentation:
    """Specialized augmentation techniques for traffic sign images."""
    
    def __init__(self, augmentation_config: Optional[Dict[str, Any]] = None):
        """Initialize traffic sign augmentation.
        
        Args:
            augmentation_config: Augmentation configuration. If None, uses config default.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        aug_config = augmentation_config or config.augmentation
        
        self.rotation_range = aug_config.rotation_range
        self.zoom_range = aug_config.zoom_range
        self.brightness_range = aug_config.brightness_range
        self.width_shift_range = aug_config.width_shift_range
        self.height_shift_range = aug_config.height_shift_range
        self.horizontal_flip = aug_config.horizontal_flip
        
        self.logger.info("Traffic sign augmentation initialized")
    
    def random_rotation(self, image: np.ndarray, angle_range: Optional[float] = None) -> np.ndarray:
        """Apply random rotation to image.
        
        Args:
            image: Input image array.
            angle_range: Maximum rotation angle in degrees.
            
        Returns:
            Rotated image array.
        """
        angle_range = angle_range or self.rotation_range
        angle = random.uniform(-angle_range, angle_range)
        
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        # Create rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Apply rotation
        rotated = cv2.warpAffine(image, rotation_matrix, (width, height), 
                                borderMode=cv2.BORDER_REFLECT_101)
        
        return rotated
    
    def random_zoom(self, image: np.ndarray, zoom_range: Optional[float] = None) -> np.ndarray:
        """Apply random zoom to image.
        
        Args:
            image: Input image array.
            zoom_range: Zoom range as a fraction.
            
        Returns:
            Zoomed image array.
        """
        zoom_range = zoom_range or self.zoom_range
        zoom_factor = random.uniform(1 - zoom_range, 1 + zoom_range)
        
        height, width = image.shape[:2]
        new_height, new_width = int(height * zoom_factor), int(width * zoom_factor)
        
        # Resize image
        if zoom_factor > 1:
            # Zoom in - crop the center
            resized = cv2.resize(image, (new_width, new_height))
            start_x = (new_width - width) // 2
            start_y = (new_height - height) // 2
            zoomed = resized[start_y:start_y + height, start_x:start_x + width]
        else:
            # Zoom out - resize and pad
            resized = cv2.resize(image, (new_width, new_height))
            zoomed = np.zeros_like(image)
            start_x = (width - new_width) // 2
            start_y = (height - new_height) // 2
            zoomed[start_y:start_y + new_height, start_x:start_x + new_width] = resized
        
        return zoomed
    
    def random_brightness(self, image: np.ndarray, 
                         brightness_range: Optional[Tuple[float, float]] = None) -> np.ndarray:
        """Apply random brightness adjustment.
        
        Args:
            image: Input image array.
            brightness_range: Brightness adjustment range.
            
        Returns:
            Brightness-adjusted image array.
        """
        brightness_range = brightness_range or self.brightness_range
        brightness_factor = random.uniform(brightness_range[0], brightness_range[1])
        
        # Convert to float to avoid overflow
        image_float = image.astype(np.float32)
        adjusted = image_float * brightness_factor
        
        # Clip values to valid range
        adjusted = np.clip(adjusted, 0, 255)
        
        return adjusted.astype(np.uint8)
    
    def random_shift(self, image: np.ndarray, 
                    width_shift_range: Optional[float] = None,
                    height_shift_range: Optional[float] = None) -> np.ndarray:
        """Apply random translation to image.
        
        Args:
            image: Input image array.
            width_shift_range: Maximum horizontal shift as fraction.
            height_shift_range: Maximum vertical shift as fraction.
            
        Returns:
            Shifted image array.
        """
        width_shift_range = width_shift_range or self.width_shift_range
        height_shift_range = height_shift_range or self.height_shift_range
        
        height, width = image.shape[:2]
        
        # Calculate shift amounts
        max_dx = int(width * width_shift_range)
        max_dy = int(height * height_shift_range)
        
        dx = random.randint(-max_dx, max_dx)
        dy = random.randint(-max_dy, max_dy)
        
        # Create translation matrix
        translation_matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        
        # Apply translation
        shifted = cv2.warpAffine(image, translation_matrix, (width, height),
                                borderMode=cv2.BORDER_REFLECT_101)
        
        return shifted
    
    def random_noise(self, image: np.ndarray, noise_factor: float = 0.1) -> np.ndarray:
        """Add random Gaussian noise to image.
        
        Args:
            image: Input image array.
            noise_factor: Noise intensity factor.
            
        Returns:
            Noisy image array.
        """
        # Generate Gaussian noise
        noise = np.random.normal(0, noise_factor * 255, image.shape)
        
        # Add noise to image
        noisy = image.astype(np.float32) + noise
        
        # Clip values to valid range
        noisy = np.clip(noisy, 0, 255)
        
        return noisy.astype(np.uint8)
    
    def random_blur(self, image: np.ndarray, max_kernel_size: int = 3) -> np.ndarray:
        """Apply random Gaussian blur to image.
        
        Args:
            image: Input image array.
            max_kernel_size: Maximum kernel size for blur.
            
        Returns:
            Blurred image array.
        """
        # Random kernel size (odd number)
        kernel_size = random.choice([1, 3, 5]) if max_kernel_size >= 5 else random.choice([1, 3])
        
        if kernel_size == 1:
            return image
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        
        return blurred
    
    def random_contrast(self, image: np.ndarray, contrast_range: Tuple[float, float] = (0.8, 1.2)) -> np.ndarray:
        """Apply random contrast adjustment.
        
        Args:
            image: Input image array.
            contrast_range: Contrast adjustment range.
            
        Returns:
            Contrast-adjusted image array.
        """
        contrast_factor = random.uniform(contrast_range[0], contrast_range[1])
        
        # Convert to float
        image_float = image.astype(np.float32)
        
        # Apply contrast adjustment
        mean = image_float.mean()
        adjusted = (image_float - mean) * contrast_factor + mean
        
        # Clip values to valid range
        adjusted = np.clip(adjusted, 0, 255)
        
        return adjusted.astype(np.uint8)
    
    def weather_effects(self, image: np.ndarray) -> np.ndarray:
        """Apply weather effects (rain, fog simulation).
        
        Args:
            image: Input image array.
            
        Returns:
            Image with weather effects.
        """
        effect_type = random.choice(['rain', 'fog', 'none'])
        
        if effect_type == 'rain':
            # Simulate rain with random lines
            rainy = image.copy()
            num_drops = random.randint(50, 200)
            
            for _ in range(num_drops):
                x = random.randint(0, image.shape[1] - 1)
                y = random.randint(0, image.shape[0] - 1)
                length = random.randint(10, 30)
                
                # Draw rain drop
                cv2.line(rainy, (x, y), (x, y + length), (200, 200, 200), 1)
            
            return rainy
        
        elif effect_type == 'fog':
            # Simulate fog with white overlay
            fog_overlay = np.ones_like(image) * 200
            fog_alpha = random.uniform(0.1, 0.3)
            
            foggy = cv2.addWeighted(image, 1 - fog_alpha, fog_overlay, fog_alpha, 0)
            
            return foggy
        
        else:
            return image
    
    def perspective_transform(self, image: np.ndarray) -> np.ndarray:
        """Apply random perspective transformation.
        
        Args:
            image: Input image array.
            
        Returns:
            Perspective-transformed image.
        """
        height, width = image.shape[:2]
        
        # Define source points (corners)
        src_points = np.float32([
            [0, 0],
            [width, 0],
            [width, height],
            [0, height]
        ])
        
        # Define destination points with random perturbation
        max_offset = min(width, height) // 10
        
        dst_points = np.float32([
            [random.randint(0, max_offset), random.randint(0, max_offset)],
            [width - random.randint(0, max_offset), random.randint(0, max_offset)],
            [width - random.randint(0, max_offset), height - random.randint(0, max_offset)],
            [random.randint(0, max_offset), height - random.randint(0, max_offset)]
        ])
        
        # Get perspective transformation matrix
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        
        # Apply transformation
        transformed = cv2.warpPerspective(image, matrix, (width, height))
        
        return transformed
    
    def augment_image(self, image: np.ndarray, 
                     augment_probability: float = 0.8) -> np.ndarray:
        """Apply random augmentation to image.
        
        Args:
            image: Input image array.
            augment_probability: Probability of applying each augmentation.
            
        Returns:
            Augmented image array.
        """
        augmented = image.copy()
        
        # Apply augmentations based on probability
        if random.random() < augment_probability:
            # Rotation
            augmented = self.random_rotation(augmented)
        
        if random.random() < augment_probability:
            # Zoom
            augmented = self.random_zoom(augmented)
        
        if random.random() < augment_probability:
            # Brightness
            augmented = self.random_brightness(augmented)
        
        if random.random() < augment_probability:
            # Shift
            augmented = self.random_shift(augmented)
        
        if random.random() < augment_probability * 0.5:  # Less aggressive
            # Noise
            augmented = self.random_noise(augmented)
        
        if random.random() < augment_probability * 0.3:  # Even less aggressive
            # Blur
            augmented = self.random_blur(augmented)
        
        if random.random() < augment_probability:
            # Contrast
            augmented = self.random_contrast(augmented)
        
        if random.random() < augment_probability * 0.2:  # Rare
            # Weather effects
            augmented = self.weather_effects(augmented)
        
        if random.random() < augment_probability * 0.3:  # Rare
            # Perspective transform
            augmented = self.perspective_transform(augmented)
        
        # Horizontal flip (if enabled)
        if self.horizontal_flip and random.random() < augment_probability:
            augmented = cv2.flip(augmented, 1)
        
        return augmented
    
    def create_augmented_batch(self, images: np.ndarray, 
                             augment_probability: float = 0.8) -> np.ndarray:
        """Create augmented batch of images.
        
        Args:
            images: Batch of images (batch_size, height, width, channels).
            augment_probability: Probability of applying augmentation to each image.
            
        Returns:
            Augmented batch of images.
        """
        augmented_images = []
        
        for image in images:
            if random.random() < augment_probability:
                augmented = self.augment_image(image)
            else:
                augmented = image.copy()
            
            augmented_images.append(augmented)
        
        return np.array(augmented_images)


class KerasAugmentationLayer(Layer):
    """Keras layer for on-the-fly augmentation during training."""
    
    def __init__(self, augmentation_config: Optional[Dict[str, Any]] = None, **kwargs):
        """Initialize Keras augmentation layer.
        
        Args:
            augmentation_config: Augmentation configuration.
            **kwargs: Additional layer arguments.
        """
        super().__init__(**kwargs)
        self.augmentor = TrafficSignAugmentation(augmentation_config)
    
    def call(self, inputs, training=None):
        """Apply augmentation during training.
        
        Args:
            inputs: Input tensor.
            training: Whether in training mode.
            
        Returns:
            Augmented or original tensor.
        """
        if training:
            # Convert tensor to numpy, apply augmentation, convert back
            # Note: This is less efficient than native TF operations
            # but provides more advanced augmentations
            def augment_fn(image):
                # Convert back to 0-255 range for OpenCV operations
                image_np = image * 255.0
                image_np = image_np.numpy().astype(np.uint8)
                
                # Apply augmentation
                augmented = self.augmentor.augment_image(image_np)
                
                # Convert back to normalized tensor
                augmented = augmented.astype(np.float32) / 255.0
                return tf.convert_to_tensor(augmented)
            
            # Apply augmentation to each image in batch
            augmented_images = tf.map_fn(
                augment_fn,
                inputs,
                fn_output_signature=inputs.dtype
            )
            
            return augmented_images
        else:
            return inputs
    
    def get_config(self):
        """Get layer configuration."""
        config = super().get_config()
        return config


class TensorFlowAugmentation:
    """TensorFlow-native augmentation for better performance."""
    
    def __init__(self, augmentation_config: Optional[Dict[str, Any]] = None):
        """Initialize TensorFlow augmentation.
        
        Args:
            augmentation_config: Augmentation configuration.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        aug_config = augmentation_config or config.augmentation
        
        self.rotation_range = aug_config.rotation_range / 180.0 * np.pi  # Convert to radians
        self.zoom_range = aug_config.zoom_range
        self.brightness_range = aug_config.brightness_range
        self.width_shift_range = aug_config.width_shift_range
        self.height_shift_range = aug_config.height_shift_range
        self.horizontal_flip = aug_config.horizontal_flip
    
    def augment_dataset(self, dataset: tf.data.Dataset) -> tf.data.Dataset:
        """Apply augmentation to TensorFlow dataset.
        
        Args:
            dataset: Input dataset.
            
        Returns:
            Augmented dataset.
        """
        def augment_image(image, label):
            """Apply augmentations to a single image."""
            # Random flip
            if self.horizontal_flip:
                image = tf.image.random_flip_left_right(image)
            
            # Random brightness
            image = tf.image.random_brightness(
                image, 
                max_delta=(self.brightness_range[1] - self.brightness_range[0]) / 2
            )
            
            # Random contrast
            image = tf.image.random_contrast(image, 0.8, 1.2)
            
            # Random saturation
            image = tf.image.random_saturation(image, 0.8, 1.2)
            
            # Random hue
            image = tf.image.random_hue(image, 0.1)
            
            # Random rotation (approximate)
            if self.rotation_range > 0:
                angles = tf.random.uniform([], -self.rotation_range, self.rotation_range)
                image = tfa.image.rotate(image, angles, fill_mode='reflect')
            
            # Random zoom and crop
            if self.zoom_range > 0:
                # Random crop and resize
                original_size = tf.shape(image)[:2]
                crop_size = tf.cast(tf.cast(original_size, tf.float32) * (1 - self.zoom_range), tf.int32)
                
                # Random crop
                image = tf.image.random_crop(image, [crop_size[0], crop_size[1], 3])
                
                # Resize back
                image = tf.image.resize(image, original_size)
            
            # Random translation
            if self.width_shift_range > 0 or self.height_shift_range > 0:
                image = tf.image.resize_with_crop_or_pad(
                    image,
                    tf.cast(original_size[0] * (1 + self.height_shift_range), tf.int32),
                    tf.cast(original_size[1] * (1 + self.width_shift_range), tf.int32)
                )
                image = tf.image.random_crop(image, original_size)
            
            # Ensure pixel values are in valid range
            image = tf.clip_by_value(image, 0.0, 1.0)
            
            return image, label
        
        # Apply augmentation
        augmented_dataset = dataset.map(
            augment_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        return augmented_dataset


def get_augmentor(augmentation_type: str = "traffic_sign", 
                 augmentation_config: Optional[Dict[str, Any]] = None):
    """Get augmentor instance.
    
    Args:
        augmentation_type: Type of augmentor ("traffic_sign", "tensorflow", "keras").
        augmentation_config: Augmentation configuration.
        
    Returns:
        Augmentor instance.
    """
    if augmentation_type == "traffic_sign":
        return TrafficSignAugmentation(augmentation_config)
    elif augmentation_type == "tensorflow":
        return TensorFlowAugmentation(augmentation_config)
    elif augmentation_type == "keras":
        return KerasAugmentationLayer(augmentation_config)
    else:
        raise ValueError(f"Unknown augmentation type: {augmentation_type}")
