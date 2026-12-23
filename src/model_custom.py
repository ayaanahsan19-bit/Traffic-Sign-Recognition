"""Custom CNN model implementation for Traffic Sign Recognition.

This module implements a configurable custom CNN architecture specifically
designed for traffic sign classification with regularization and optimization.
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any, List
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import Callback

from .config import get_config
from .exceptions import ModelLoadError, TrainingError
from .logger import get_logger


class CustomCNN:
    """Custom CNN architecture for traffic sign recognition."""
    
    def __init__(self, input_shape: Optional[Tuple[int, int, int]] = None,
                 num_classes: Optional[int] = None,
                 model_config: Optional[Dict[str, Any]] = None):
        """Initialize custom CNN model.
        
        Args:
            input_shape: Input image shape (height, width, channels).
            num_classes: Number of output classes.
            model_config: Model configuration parameters.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        # Configuration
        self.input_shape = input_shape or tuple(config.data.image_size + [3])
        self.num_classes = num_classes or config.data.num_classes
        model_cfg = model_config or config.custom_cnn.__dict__
        
        self.depth = model_cfg.get("depth", 4)
        self.filters_base = model_cfg.get("filters_base", 32)
        self.dropout_rate = model_cfg.get("dropout_rate", 0.5)
        self.l2_reg = model_cfg.get("l2_reg", 0.001)
        self.model_name = model_cfg.get("name", "CustomCNN")
        
        # Model components
        self.model = None
        self.history = None
        
        self.logger.info(f"CustomCNN initialized: input_shape={self.input_shape}, "
                        f"num_classes={self.num_classes}, depth={self.depth}")
    
    def _conv_block(self, x: tf.Tensor, filters: int, kernel_size: int = 3, 
                   block_name: str = "") -> tf.Tensor:
        """Create a convolutional block with BatchNorm and activation.
        
        Args:
            x: Input tensor.
            filters: Number of filters.
            kernel_size: Kernel size.
            block_name: Name prefix for the block.
            
        Returns:
            Output tensor.
        """
        # Convolution
        x = layers.Conv2D(
            filters,
            kernel_size,
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name=f'{block_name}_conv'
        )(x)
        
        # Batch normalization
        x = layers.BatchNormalization(name=f'{block_name}_bn')(x)
        
        # Activation
        x = layers.ReLU(name=f'{block_name}_relu')(x)
        
        return x
    
    def _residual_block(self, x: tf.Tensor, filters: int, block_name: str = "") -> tf.Tensor:
        """Create a residual block for better gradient flow.
        
        Args:
            x: Input tensor.
            filters: Number of filters.
            block_name: Name prefix for the block.
            
        Returns:
            Output tensor.
        """
        # Shortcut connection
        shortcut = x
        
        # First convolution
        x = self._conv_block(x, filters, 3, f'{block_name}_conv1')
        
        # Second convolution
        x = layers.Conv2D(
            filters,
            3,
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name=f'{block_name}_conv2'
        )(x)
        
        # Batch normalization
        x = layers.BatchNormalization(name=f'{block_name}_bn2')(x)
        
        # Adjust shortcut if needed
        if shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(
                filters,
                1,
                padding='same',
                kernel_regularizer=regularizers.l2(self.l2_reg),
                name=f'{block_name}_shortcut'
            )(shortcut)
            shortcut = layers.BatchNormalization(name=f'{block_name}_shortcut_bn')(shortcut)
        
        # Add residual connection
        x = layers.Add(name=f'{block_name}_add')([x, shortcut])
        x = layers.ReLU(name=f'{block_name}_relu')(x)
        
        return x
    
    def build_model(self) -> tf.keras.Model:
        """Build the custom CNN model architecture.
        
        Returns:
            Compiled Keras model.
        """
        self.logger.info("Building CustomCNN model")
        
        # Input layer
        inputs = layers.Input(shape=self.input_shape, name='input_layer')
        
        # Initial convolution block
        x = self._conv_block(inputs, self.filters_base, 3, 'initial')
        x = layers.MaxPooling2D(2, name='initial_pool')(x)
        
        # Build convolutional blocks
        filters = self.filters_base
        
        for i in range(self.depth):
            filters *= 2  # Double filters every block
            
            # Add residual blocks for deeper networks
            if i >= 2:  # Add residual connections from block 3 onwards
                x = self._residual_block(x, filters, f'block_{i+1}')
            else:
                x = self._conv_block(x, filters, 3, f'block_{i+1}_conv1')
                x = self._conv_block(x, filters, 3, f'block_{i+1}_conv2')
            
            # Max pooling
            x = layers.MaxPooling2D(2, name=f'block_{i+1}_pool')(x)
            
            # Dropout for regularization
            x = layers.Dropout(self.dropout_rate * 0.5, name=f'block_{i+1}_dropout')(x)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D(name='gap')(x)
        
        # Dense layers
        x = layers.Dense(
            filters,
            activation='relu',
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name='fc1'
        )(x)
        x = layers.BatchNormalization(name='fc1_bn')(x)
        x = layers.Dropout(self.dropout_rate, name='fc1_dropout')(x)
        
        # Output layer
        outputs = layers.Dense(
            self.num_classes,
            activation='softmax',
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name='output'
        )(x)
        
        # Create model
        self.model = models.Model(inputs=inputs, outputs=outputs, name=self.model_name)
        
        self.logger.info(f"Model built with {self.model.count_params():,} parameters")
        
        return self.model
    
    def compile_model(self, optimizer: str = 'adam', 
                     learning_rate: float = 0.001,
                     loss: str = 'categorical_crossentropy',
                     metrics: List[str] = None) -> None:
        """Compile the model with specified optimizer and loss.
        
        Args:
            optimizer: Optimizer name or instance.
            learning_rate: Learning rate for optimizer.
            loss: Loss function.
            metrics: List of metrics to track.
        """
        if self.model is None:
            raise ModelLoadError("", "Model not built. Call build_model() first.")
        
        # Configure optimizer
        if optimizer == 'adam':
            opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer == 'rmsprop':
            opt = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            opt = optimizer
        
        # Default metrics
        if metrics is None:
            metrics = ['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
        
        # Compile model
        self.model.compile(
            optimizer=opt,
            loss=loss,
            metrics=metrics
        )
        
        self.logger.info(f"Model compiled with optimizer: {optimizer}, lr: {learning_rate}")
    
    def get_model_summary(self) -> str:
        """Get model architecture summary.
        
        Returns:
            Model summary string.
        """
        if self.model is None:
            return "Model not built yet."
        
        import io
        import sys
        
        # Capture model summary
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        
        self.model.summary()
        
        sys.stdout = old_stdout
        return buffer.getvalue()
    
    def save_model(self, filepath: str, save_format: str = 'h5') -> None:
        """Save the trained model.
        
        Args:
            filepath: Path to save the model.
            save_format: Format to save ('h5' or 'tf').
        """
        if self.model is None:
            raise ModelLoadError(filepath, "No model to save")
        
        try:
            if save_format == 'h5':
                self.model.save(f"{filepath}.h5", save_format='h5')
            elif save_format == 'tf':
                self.model.save(filepath, save_format='tf')
            else:
                raise ValueError(f"Unsupported save format: {save_format}")
            
            self.logger.info(f"Model saved to {filepath}")
            
        except Exception as e:
            raise ModelLoadError(filepath, f"Error saving model: {str(e)}")
    
    def load_model(self, filepath: str, custom_objects: Optional[Dict] = None) -> None:
        """Load a trained model.
        
        Args:
            filepath: Path to the saved model.
            custom_objects: Custom objects for loading.
        """
        try:
            if filepath.endswith('.h5'):
                self.model = tf.keras.models.load_model(filepath, custom_objects=custom_objects)
            else:
                self.model = tf.keras.models.load_model(filepath, custom_objects=custom_objects)
            
            self.logger.info(f"Model loaded from {filepath}")
            
        except Exception as e:
            raise ModelLoadError(filepath, f"Error loading model: {str(e)}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information.
        
        Returns:
            Dictionary containing model information.
        """
        if self.model is None:
            return {"status": "Model not built"}
        
        return {
            "model_name": self.model.name,
            "input_shape": self.input_shape,
            "num_classes": self.num_classes,
            "total_parameters": self.model.count_params(),
            "trainable_parameters": sum([tf.keras.backend.count_params(w) 
                                        for w in self.model.trainable_weights]),
            "architecture": {
                "depth": self.depth,
                "filters_base": self.filters_base,
                "dropout_rate": self.dropout_rate,
                "l2_regularization": self.l2_reg
            }
        }


class LearningRateScheduler(Callback):
    """Custom learning rate scheduler with warmup and cosine decay."""
    
    def __init__(self, initial_lr: float = 0.001, 
                 warmup_epochs: int = 5,
                 total_epochs: int = 50,
                 min_lr: float = 1e-6):
        """Initialize learning rate scheduler.
        
        Args:
            initial_lr: Initial learning rate.
            warmup_epochs: Number of warmup epochs.
            total_epochs: Total training epochs.
            min_lr: Minimum learning rate.
        """
        super().__init__()
        self.initial_lr = initial_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.current_epoch = 0
    
    def on_epoch_begin(self, epoch, logs=None):
        """Update learning rate at the beginning of each epoch."""
        self.current_epoch = epoch
        
        if epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.initial_lr * (epoch + 1) / self.warmup_epochs
        else:
            # Cosine decay
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.initial_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        
        tf.keras.backend.set_value(self.model.optimizer.lr, lr)
        
        # Log learning rate
        if logs is not None:
            logs['lr'] = lr


class ModelCheckpointExtended(Callback):
    logger = __import__("logging").getLogger(__name__)
    """Extended model checkpoint with validation metrics tracking."""
    
    def __init__(self, filepath: str, monitor: str = 'val_accuracy',
                 save_best_only: bool = True, mode: str = 'max',
                 save_weights_only: bool = False):
        """Initialize extended model checkpoint.
        
        Args:
            filepath: Path to save the model.
            monitor: Metric to monitor.
            save_best_only: Whether to save only the best model.
            mode: 'max' or 'min' for monitoring.
            save_weights_only: Whether to save only weights.
        """
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.mode = mode
        self.save_weights_only = save_weights_only
        
        self.best = -np.inf if mode == 'max' else np.inf
        self.epochs_since_improvement = 0
        
        # Create directory if it doesn't exist
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    def on_epoch_end(self, epoch, logs=None):
        """Save model if metrics improve."""
        logs = logs or {}
        current = logs.get(self.monitor)
        
        if current is None:
            return
        
        if (self.mode == 'max' and current > self.best) or \
           (self.mode == 'min' and current < self.best):
            
            self.best = current
            self.epochs_since_improvement = 0
            
            if self.save_weights_only:
                self.model.save_weights(self.filepath)
            else:
                self.model.save(self.filepath)
            
            self.logger.info(f"Model saved at epoch {epoch} with {self.monitor}: {current:.4f}")
        else:
            self.epochs_since_improvement += 1


def create_custom_cnn(input_shape: Optional[Tuple[int, int, int]] = None,
                     num_classes: Optional[int] = None,
                     model_config: Optional[Dict[str, Any]] = None) -> CustomCNN:
    """Create a custom CNN model instance.
    
    Args:
        input_shape: Input image shape.
        num_classes: Number of output classes.
        model_config: Model configuration.
        
    Returns:
        CustomCNN model instance.
    """
    model = CustomCNN(input_shape, num_classes, model_config)
    model.build_model()
    return model


def get_default_model_config() -> Dict[str, Any]:
    """Get default model configuration.
    
    Returns:
        Default configuration dictionary.
    """
    config = get_config()
    return config.custom_cnn.__dict__
