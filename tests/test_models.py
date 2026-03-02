"""Unit tests for model modules.

This module contains comprehensive tests for custom CNN and transfer learning models.
"""

import pytest
import tempfile
import shutil
import numpy as np
import tensorflow as tf
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.model_custom import CustomCNN
from src.model_transfer import TransferLearningModel
from src.exceptions import ModelLoadError


class TestCustomCNN:
    """Test suite for CustomCNN class."""
    
    @pytest.fixture
    def model_config(self):
        """Create model configuration for testing."""
        return {
            "name": "TestCNN",
            "depth": 3,
            "filters_base": 16,
            "dropout_rate": 0.3,
            "l2_reg": 0.001
        }
    
    @pytest.fixture
    def custom_cnn(self, model_config):
        """Create CustomCNN instance for testing."""
        return CustomCNN(
            input_shape=(32, 32, 3),
            num_classes=10,
            model_config=model_config
        )
    
    def test_init(self, custom_cnn, model_config):
        """Test CustomCNN initialization."""
        assert custom_cnn.input_shape == (32, 32, 3)
        assert custom_cnn.num_classes == 10
        assert custom_cnn.depth == model_config["depth"]
        assert custom_cnn.filters_base == model_config["filters_base"]
        assert custom_cnn.dropout_rate == model_config["dropout_rate"]
        assert custom_cnn.l2_reg == model_config["l2_reg"]
        assert custom_cnn.model is None
    
    def test_build_model(self, custom_cnn):
        """Test model building."""
        model = custom_cnn.build_model()
        
        assert model is not None
        assert custom_cnn.model is not None
        assert isinstance(model, tf.keras.Model)
        assert model.input_shape == (None, 32, 32, 3)
        assert model.output_shape == (None, 10)
        assert model.count_params() > 0
    
    def test_compile_model(self, custom_cnn):
        """Test model compilation."""
        custom_cnn.build_model()
        custom_cnn.compile_model()
        
        assert custom_cnn.model.optimizer is not None
        assert custom_cnn.model.loss is not None
        assert len(custom_cnn.model.metrics) > 0
    
    def test_get_model_summary(self, custom_cnn):
        """Test model summary generation."""
        custom_cnn.build_model()
        summary = custom_cnn.get_model_summary()
        
        assert isinstance(summary, str)
        assert "Model: " in summary
        assert "Total params:" in summary
        assert "Trainable params:" in summary
    
    def test_save_and_load_model(self, custom_cnn):
        """Test model saving and loading."""
        # Build and compile model
        custom_cnn.build_model()
        custom_cnn.compile_model()
        
        # Create temporary directory
        temp_dir = tempfile.mkdtemp()
        model_path = Path(temp_dir) / "test_model"
        
        try:
            # Save model
            custom_cnn.save_model(str(model_path))
            assert (model_path.with_suffix('.h5')).exists()
            
            # Create new instance and load model
            new_model = CustomCNN(input_shape=(32, 32, 3), num_classes=10)
            new_model.load_model(str(model_path.with_suffix('.h5')))
            
            assert new_model.model is not None
            assert new_model.model.input_shape == (None, 32, 32, 3)
            assert new_model.model.output_shape == (None, 10)
            
        finally:
            shutil.rmtree(temp_dir)
    
    def test_get_model_info(self, custom_cnn):
        """Test model information retrieval."""
        custom_cnn.build_model()
        info = custom_cnn.get_model_info()
        
        assert "model_name" in info
        assert "input_shape" in info
        assert "num_classes" in info
        assert "total_parameters" in info
        assert "trainable_parameters" in info
        assert "architecture" in info
    
    def test_conv_block(self, custom_cnn):
        """Test convolutional block creation."""
        custom_cnn.build_model()
        
        # Test the conv_block method indirectly through model building
        # If model builds successfully, conv_block works
        assert custom_cnn.model is not None
    
    def test_residual_block(self, custom_cnn):
        """Test residual block creation."""
        custom_cnn.build_model()
        
        # Test the residual_block method indirectly through model building
        # If model builds successfully, residual_block works
        assert custom_cnn.model is not None


class TestTransferLearningModel:
    """Test suite for TransferLearningModel class."""
    
    @pytest.fixture
    def transfer_config(self):
        """Create transfer learning configuration for testing."""
        return {
            "name": "TestTransfer",
            "input_shape": [96, 96, 3],
            "base_trainable": False,
            "fine_tune_at": 100,
            "dropout_rate": 0.3,
            "l2_reg": 0.001
        }
    
    @pytest.fixture
    def transfer_model(self, transfer_config):
        """Create TransferLearningModel instance for testing."""
        return TransferLearningModel(
            backbone="MobileNetV2",
            input_shape=(96, 96, 3),
            num_classes=10,
            model_config=transfer_config
        )
    
    def test_init(self, transfer_model, transfer_config):
        """Test TransferLearningModel initialization."""
        assert transfer_model.backbone_name == "MobileNetV2"
        assert transfer_model.input_shape == (96, 96, 3)
        assert transfer_model.num_classes == 10
        assert transfer_model.base_trainable == transfer_config["base_trainable"]
        assert transfer_model.fine_tune_at == transfer_config["fine_tune_at"]
    
    def test_init_invalid_backbone(self):
        """Test initialization with invalid backbone."""
        with pytest.raises(ValueError):
            TransferLearningModel(backbone="InvalidBackbone")
    
    def test_build_model(self, transfer_model):
        """Test model building."""
        model = transfer_model.build_model()
        
        assert model is not None
        assert isinstance(model, tf.keras.Model)
        assert model.input_shape == (None, 96, 96, 3)
        assert model.output_shape == (None, 10)
        assert model.count_params() > 0
    
    def test_compile_model(self, transfer_model):
        """Test model compilation."""
        transfer_model.build_model()
        transfer_model.compile_model()
        
        assert transfer_model.model.optimizer is not None
        assert transfer_model.model.loss is not None
        assert len(transfer_model.model.metrics) > 0
    
    def test_set_trainable_layers(self, transfer_model):
        """Test setting trainable layers."""
        transfer_model.build_model()
        
        # Test setting trainable layers
        transfer_model.set_trainable_layers(fine_tune_at=50)
        
        # Verify that some layers are trainable and some are not
        trainable_count = sum(1 for layer in transfer_model.base_model.layers if layer.trainable)
        total_count = len(transfer_model.base_model.layers)
        
        assert trainable_count > 0
        assert trainable_count < total_count
    
    def test_get_training_stages(self, transfer_model):
        """Test training stages configuration."""
        stages = transfer_model.get_training_stages()
        
        assert isinstance(stages, list)
        assert len(stages) == 3
        assert all("name" in stage for stage in stages)
        assert all("learning_rate" in stage for stage in stages)
        assert all("epochs" in stage for stage in stages)
    
    def test_get_model_summary(self, transfer_model):
        """Test model summary generation."""
        transfer_model.build_model()
        summary = transfer_model.get_model_summary()
        
        assert isinstance(summary, str)
        assert "Model: " in summary
        assert "Total params:" in summary
    
    def test_save_and_load_model(self, transfer_model):
        """Test model saving and loading."""
        # Build and compile model
        transfer_model.build_model()
        transfer_model.compile_model()
        
        # Create temporary directory
        temp_dir = tempfile.mkdtemp()
        model_path = Path(temp_dir) / "test_transfer_model"
        
        try:
            # Save model
            transfer_model.save_model(str(model_path))
            assert (model_path.with_suffix('.h5')).exists()
            
            # Create new instance and load model
            new_model = TransferLearningModel(
                backbone="MobileNetV2",
                input_shape=(96, 96, 3),
                num_classes=10
            )
            new_model.load_model(str(model_path.with_suffix('.h5')))
            
            assert new_model.model is not None
            assert new_model.model.input_shape == (None, 96, 96, 3)
            assert new_model.model.output_shape == (None, 10)
            
        finally:
            shutil.rmtree(temp_dir)
    
    def test_get_model_info(self, transfer_model):
        """Test model information retrieval."""
        transfer_model.build_model()
        info = transfer_model.get_model_info()
        
        assert "model_name" in info
        assert "backbone" in info
        assert "input_shape" in info
        assert "num_classes" in info
        assert "total_parameters" in info
        assert "trainable_parameters" in info
        assert "base_model_trainable" in info
    
    def test_extract_features(self, transfer_model):
        """Test feature extraction."""
        transfer_model.build_model()
        
        # Create dummy dataset
        dummy_images = np.random.random((4, 96, 96, 3)).astype(np.float32)
        dummy_dataset = tf.data.Dataset.from_tensor_slices(dummy_images).batch(2)
        
        # Extract features
        features = transfer_model.extract_features(dummy_dataset)
        
        assert features.shape[0] == 4  # Number of samples
        assert len(features.shape) == 2  # Should be flattened features


class TestModelUtilities:
    """Test suite for model utility functions."""
    
    def test_create_custom_cnn(self):
        """Test CustomCNN creation utility."""
        from src.model_custom import create_custom_cnn
        
        model = create_custom_cnn(
            input_shape=(32, 32, 3),
            num_classes=10
        )
        
        assert isinstance(model, CustomCNN)
        assert model.model is not None
        assert model.input_shape == (32, 32, 3)
        assert model.num_classes == 10
    
    def test_create_transfer_model(self):
        """Test TransferLearningModel creation utility."""
        from src.model_transfer import create_transfer_model
        
        model = create_transfer_model(
            backbone="MobileNetV2",
            input_shape=(96, 96, 3),
            num_classes=10
        )
        
        assert isinstance(model, TransferLearningModel)
        assert model.model is not None
        assert model.backbone_name == "MobileNetV2"
        assert model.input_shape == (96, 96, 3)
        assert model.num_classes == 10
    
    def test_get_available_backbones(self):
        """Test getting available backbones."""
        from src.model_transfer import get_available_backbones
        
        backbones = get_available_backbones()
        
        assert isinstance(backbones, list)
        assert "MobileNetV2" in backbones
        assert "EfficientNetB0" in backbones
        assert "ResNet50V2" in backbones


class TestModelIntegration:
    """Integration tests for model components."""
    
    def test_model_prediction_pipeline(self):
        """Test complete model prediction pipeline."""
        # Create custom CNN
        custom_model = create_custom_cnn(input_shape=(32, 32, 3), num_classes=10)
        custom_model.compile_model()
        
        # Create dummy input
        dummy_input = np.random.random((1, 32, 32, 3)).astype(np.float32)
        
        # Make prediction
        predictions = custom_model.model.predict(dummy_input, verbose=0)
        
        assert predictions.shape == (1, 10)
        assert np.allclose(predictions.sum(axis=1), 1.0)  # Probabilities should sum to 1
    
    def test_model_training_step(self):
        """Test single training step."""
        # Create simple model
        custom_model = create_custom_cnn(input_shape=(32, 32, 3), num_classes=10)
        custom_model.compile_model()
        
        # Create dummy data
        dummy_x = np.random.random((4, 32, 32, 3)).astype(np.float32)
        dummy_y = tf.keras.utils.to_categorical(np.random.randint(0, 10, 4), 10)
        
        # Perform one training step
        history = custom_model.model.fit(
            dummy_x, dummy_y,
            epochs=1,
            batch_size=2,
            verbose=0
        )
        
        assert 'loss' in history.history
        assert 'accuracy' in history.history


if __name__ == "__main__":
    pytest.main([__file__])
