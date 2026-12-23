"""Transfer learning model implementation for Traffic Sign Recognition.

This module implements transfer learning using pre-trained backbones
with fine-tuning strategies optimized for traffic sign classification.
"""

from typing import Tuple, Optional, Dict, Any, List
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0, ResNet50V2
from tensorflow.keras.callbacks import Callback
import numpy as np
from .config import get_config
from .exceptions import ModelLoadError, TrainingError
from .logger import get_logger


class TransferLearningModel:
    """Transfer learning model with configurable backbone and fine-tuning."""
    
    def __init__(self, backbone: str = "MobileNetV2",
                 input_shape: Optional[Tuple[int, int, int]] = None,
                 num_classes: Optional[int] = None,
                 model_config: Optional[Dict[str, Any]] = None):
        """Initialize transfer learning model.
        
        Args:
            backbone: Pre-trained backbone architecture.
            input_shape: Input image shape.
            num_classes: Number of output classes.
            model_config: Model configuration parameters.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        # Configuration
        self.backbone_name = backbone
        self.input_shape = input_shape or tuple(config.transfer_learning.input_shape)
        self.num_classes = num_classes or config.data.num_classes
        model_cfg = model_config or config.transfer_learning.__dict__
        
        self.base_trainable = model_cfg.get("base_trainable", False)
        self.fine_tune_at = model_cfg.get("fine_tune_at", 100)
        self.dropout_rate = model_cfg.get("dropout_rate", 0.3)
        self.l2_reg = model_cfg.get("l2_reg", 0.001)
        self.model_name = model_cfg.get("name", "TransferLearning")
        
        # Model components
        self.base_model = None
        self.model = None
        self.history = None
        
        # Supported backbones
        self.supported_backbones = {
            "MobileNetV2": MobileNetV2,
            "EfficientNetB0": EfficientNetB0,
            "ResNet50V2": ResNet50V2
        }
        
        if backbone not in self.supported_backbones:
            raise ValueError(f"Unsupported backbone: {backbone}. "
                           f"Supported: {list(self.supported_backbones.keys())}")
        
        self.logger.info(f"TransferLearningModel initialized: backbone={backbone}, "
                        f"input_shape={self.input_shape}, num_classes={self.num_classes}")
    
    def _get_preprocessing_function(self):
        """Get preprocessing function for the selected backbone.
        
        Returns:
            Preprocessing function.
        """
        if self.backbone_name == "MobileNetV2":
            return tf.keras.applications.mobilenet_v2.preprocess_input
        elif self.backbone_name == "EfficientNetB0":
            return tf.keras.applications.efficientnet.preprocess_input
        elif self.backbone_name == "ResNet50V2":
            return tf.keras.applications.resnet_v2.preprocess_input
        else:
            return lambda x: x  # Identity function
    
    def _create_base_model(self) -> tf.keras.Model:
        """Create the base model with pre-trained weights.
        
        Returns:
            Base model instance.
        """
        self.logger.info(f"Creating base model: {self.backbone_name}")
        
        backbone_class = self.supported_backbones[self.backbone_name]
        
        # Create base model
        self.base_model = backbone_class(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape,
            pooling='avg'  # Global average pooling
        )
        
        # Set base model trainable status
        self.base_model.trainable = self.base_trainable
        
        self.logger.info(f"Base model created with {self.base_model.count_params():,} parameters")
        
        return self.base_model
    
    def _create_classification_head(self, base_output: tf.Tensor) -> tf.Tensor:
        """Create classification head on top of base model.
        
        Args:
            base_output: Output tensor from base model.
            
        Returns:
            Classification head output tensor.
        """
        # Dense layers
        x = layers.Dense(
            256,
            activation='relu',
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name='fc1'
        )(base_output)
        x = layers.BatchNormalization(name='fc1_bn')(x)
        x = layers.Dropout(self.dropout_rate, name='fc1_dropout')(x)
        
        # Additional dense layer
        x = layers.Dense(
            128,
            activation='relu',
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name='fc2'
        )(x)
        x = layers.BatchNormalization(name='fc2_bn')(x)
        x = layers.Dropout(self.dropout_rate * 0.5, name='fc2_dropout')(x)
        
        # Output layer
        outputs = layers.Dense(
            self.num_classes,
            activation='softmax',
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name='output'
        )(x)
        
        return outputs
    
    def build_model(self) -> tf.keras.Model:
        """Build the complete transfer learning model.
        
        Returns:
            Compiled Keras model.
        """
        self.logger.info("Building transfer learning model")
        
        # Create base model
        base_model = self._create_base_model()
        
        # Input layer
        inputs = layers.Input(shape=self.input_shape, name='input_layer')
        
        # Preprocessing
        preprocessing_fn = self._get_preprocessing_function()
        x = layers.Lambda(preprocessing_fn, name='preprocessing')(inputs)
        
        # Base model
        x = base_model(x, training=False)  # Set training=False for inference mode
        
        # Classification head
        outputs = self._create_classification_head(x)
        
        # Create complete model
        self.model = models.Model(inputs=inputs, outputs=outputs, name=self.model_name)
        
        self.logger.info(f"Model built with {self.model.count_params():,} parameters")
        
        return self.model
    
    def set_trainable_layers(self, fine_tune_at: Optional[int] = None) -> None:
        """Set which layers of the base model are trainable.
        
        Args:
            fine_tune_at: Layer index from which to start fine-tuning.
        """
        if self.base_model is None:
            raise ModelLoadError("", "Base model not created. Call build_model() first.")
        
        fine_tune_at = fine_tune_at or self.fine_tune_at
        
        # Make the base model trainable
        self.base_model.trainable = True
        
        # Freeze all layers before fine_tune_at
        for layer in self.base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        # Unfreeze layers from fine_tune_at onwards
        for layer in self.base_model.layers[fine_tune_at:]:
            layer.trainable = True
        
        # Count trainable layers
        trainable_count = sum([1 for layer in self.base_model.layers if layer.trainable])
        
        self.logger.info(f"Set {trainable_count}/{len(self.base_model.layers)} layers as trainable "
                        f"(from layer {fine_tune_at})")
    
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
    
    def get_training_stages(self) -> List[Dict[str, Any]]:
        """Get training stages for progressive fine-tuning.
        
        Returns:
            List of training stage configurations.
        """
        stages = []
        
        # Stage 1: Train only the classification head
        stages.append({
            "name": "head_training",
            "description": "Train only classification head",
            "base_trainable": False,
            "learning_rate": 0.001,
            "epochs": 10
        })
        
        # Stage 2: Fine-tune top layers
        stages.append({
            "name": "top_layers_fine_tuning",
            "description": "Fine-tune top layers of base model",
            "base_trainable": True,
            "fine_tune_at": len(self.base_model.layers) // 2,
            "learning_rate": 0.0001,
            "epochs": 15
        })
        
        # Stage 3: Full fine-tuning
        stages.append({
            "name": "full_fine_tuning",
            "description": "Fine-tune entire model",
            "base_trainable": True,
            "fine_tune_at": 0,
            "learning_rate": 0.00001,
            "epochs": 20
        })
        
        return stages
    
    def train_progressive(self, train_dataset, val_dataset, 
                         callbacks: Optional[List[Callback]] = None) -> Dict[str, Any]:
        """Train the model using progressive fine-tuning stages.
        
        Args:
            train_dataset: Training dataset.
            val_dataset: Validation dataset.
            callbacks: List of training callbacks.
            
        Returns:
            Training history dictionary.
        """
        self.logger.info("Starting progressive training")
        
        if self.model is None:
            raise ModelLoadError("", "Model not built. Call build_model() first.")
        
        stages = self.get_training_stages()
        training_history = {}
        
        for stage in stages:
            self.logger.info(f"Starting training stage: {stage['name']}")
            
            # Configure trainable layers
            if stage["base_trainable"]:
                self.set_trainable_layers(stage.get("fine_tune_at", 0))
            else:
                self.base_model.trainable = False
            
            # Re-compile with new learning rate
            self.compile_model(learning_rate=stage["learning_rate"])
            
            # Train for this stage
            stage_history = self.model.fit(
                train_dataset,
                validation_data=val_dataset,
                epochs=stage["epochs"],
                callbacks=callbacks,
                verbose=1
            )
            
            training_history[stage["name"]] = stage_history
            
            self.logger.info(f"Completed training stage: {stage['name']}")
        
        return training_history
    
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
            
            # Extract base model if available
            if hasattr(self.model, 'layers'):
                for layer in self.model.layers:
                    if isinstance(layer, (MobileNetV2, EfficientNetB0, ResNet50V2)):
                        self.base_model = layer
                        break
            
            self.logger.info(f"Model loaded from {filepath}")
            
        except Exception as e:
            raise ModelLoadError(filepath, f"Error loading model: {str(e)}")
    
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
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get comprehensive model information.
        
        Returns:
            Dictionary containing model information.
        """
        if self.model is None:
            return {"status": "Model not built"}
        
        trainable_params = sum([tf.keras.backend.count_params(w) 
                               for w in self.model.trainable_weights])
        non_trainable_params = sum([tf.keras.backend.count_params(w) 
                                   for w in self.model.non_trainable_weights])
        
        return {
            "model_name": self.model.name,
            "backbone": self.backbone_name,
            "input_shape": self.input_shape,
            "num_classes": self.num_classes,
            "total_parameters": self.model.count_params(),
            "trainable_parameters": trainable_params,
            "non_trainable_parameters": non_trainable_params,
            "base_model_trainable": self.base_trainable,
            "fine_tune_at": self.fine_tune_at,
            "dropout_rate": self.dropout_rate,
            "l2_regularization": self.l2_reg
        }
    
    def extract_features(self, dataset, layer_name: Optional[str] = None) -> tf.Tensor:
        """Extract features from intermediate layer.
        
        Args:
            dataset: Input dataset.
            layer_name: Name of layer to extract features from. If None, uses base model output.
            
        Returns:
            Feature tensor.
        """
        if self.model is None:
            raise ModelLoadError("", "Model not built. Call build_model() first.")
        
        # Create feature extractor model
        if layer_name:
            feature_layer = self.model.get_layer(layer_name).output
        else:
            # Use base model output
            feature_layer = self.base_model.output if self.base_model else self.model.layers[-2].output
        
        feature_extractor = models.Model(inputs=self.model.input, outputs=feature_layer)
        
        # Extract features
        features = feature_extractor.predict(dataset)
        
        return features


class GradCAM:
    """Gradient-weighted Class Activation Mapping for model explainability."""
    
    def __init__(self, model: tf.keras.Model, layer_name: Optional[str] = None):
        """Initialize GradCAM.
        
        Args:
            model: Trained model.
            layer_name: Name of convolutional layer to use. If None, finds last conv layer.
        """
        self.model = model
        self.layer_name = layer_name
        
        # Find the last convolutional layer if not specified
        if layer_name is None:
            for layer in reversed(model.layers):
                if isinstance(layer, tf.keras.layers.Conv2D):
                    self.layer_name = layer.name
                    break
        
        if self.layer_name is None:
            raise ValueError("No convolutional layer found in the model")
        
        # Create GradCAM model
        self.grad_model = models.Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(self.layer_name).output, model.output]
        )
    
    def generate_heatmap(self, img_array: np.ndarray, 
                        class_idx: int, eps: float = 1e-8) -> np.ndarray:
        """Generate GradCAM heatmap.
        
        Args:
            img_array: Preprocessed image array.
            class_idx: Target class index.
            eps: Small value to avoid division by zero.
            
        Returns:
            Heatmap array.
        """
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(img_array)
            loss = predictions[:, class_idx]
        
        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight the convolutional layer outputs with the computed gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # Normalize heatmap
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def overlay_heatmap(self, img: np.ndarray, heatmap: np.ndarray, 
                       alpha: float = 0.4) -> np.ndarray:
        """Overlay heatmap on original image.
        
        Args:
            img: Original image.
            heatmap: GradCAM heatmap.
            alpha: Overlay transparency.
            
        Returns:
            Image with heatmap overlay.
        """
        # Resize heatmap to match image size
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        
        # Convert heatmap to RGB
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Overlay heatmap
        superimposed_img = heatmap * alpha + img
        superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
        
        return superimposed_img


def create_transfer_model(backbone: str = "MobileNetV2",
                        input_shape: Optional[Tuple[int, int, int]] = None,
                        num_classes: Optional[int] = None,
                        model_config: Optional[Dict[str, Any]] = None) -> TransferLearningModel:
    """Create a transfer learning model instance.
    
    Args:
        backbone: Pre-trained backbone architecture.
        input_shape: Input image shape.
        num_classes: Number of output classes.
        model_config: Model configuration.
        
    Returns:
        TransferLearningModel instance.
    """
    model = TransferLearningModel(backbone, input_shape, num_classes, model_config)
    model.build_model()
    return model


def get_available_backbones() -> List[str]:
    """Get list of available backbone architectures.
    
    Returns:
        List of backbone names.
    """
    return ["MobileNetV2", "EfficientNetB0", "ResNet50V2"]
