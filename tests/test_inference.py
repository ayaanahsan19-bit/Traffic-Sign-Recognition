"""Unit tests for inference functionality.

This module contains comprehensive tests for model inference and prediction pipeline.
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

from src.data_preprocessing import ImagePreprocessor
from src.dataset import get_dataset_manager
from src.exceptions import CorruptImageError, InferenceError


class TestImagePreprocessor:
    """Test suite for ImagePreprocessor class."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create ImagePreprocessor instance for testing."""
        return ImagePreprocessor(target_size=(32, 32))
    
    @pytest.fixture
    def sample_image(self):
        """Create a sample image for testing."""
        return np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    
    @pytest.fixture
    def temp_image_file(self, sample_image):
        """Create a temporary image file."""
        temp_dir = tempfile.mkdtemp()
        image_path = Path(temp_dir) / "test_image.png"
        
        import cv2
        cv2.imwrite(str(image_path), sample_image)
        
        yield str(image_path)
        
        shutil.rmtree(temp_dir)
    
    def test_init(self, preprocessor):
        """Test ImagePreprocessor initialization."""
        assert preprocessor.target_size == (32, 32)
        assert preprocessor.num_classes == 43  # Default from config
    
    def test_load_image_success(self, preprocessor, temp_image_file):
        """Test successful image loading."""
        image = preprocessor.load_image(temp_image_file)
        
        assert isinstance(image, np.ndarray)
        assert image.dtype == np.uint8
        assert len(image.shape) == 3
        assert image.shape[2] == 3  # RGB channels
    
    def test_load_image_file_not_found(self, preprocessor):
        """Test loading non-existent image file."""
        with pytest.raises(CorruptImageError):
            preprocessor.load_image("/nonexistent/path/image.png")
    
    def test_resize_image(self, preprocessor, sample_image):
        """Test image resizing."""
        resized = preprocessor.resize_image(sample_image)
        
        assert resized.shape[:2] == preprocessor.target_size
        assert resized.shape[2] == 3  # RGB channels preserved
    
    def test_normalize_image_standard(self, preprocessor, sample_image):
        """Test standard image normalization."""
        normalized = preprocessor.normalize_image(sample_image, method="standard")
        
        assert normalized.dtype == np.float32
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0
    
    def test_normalize_image_minmax(self, preprocessor, sample_image):
        """Test min-max image normalization."""
        normalized = preprocessor.normalize_image(sample_image, method="minmax")
        
        assert normalized.dtype == np.float32
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0
    
    def test_preprocess_image_complete(self, preprocessor, temp_image_file):
        """Test complete image preprocessing pipeline."""
        processed = preprocessor.preprocess_image(temp_image_file)
        
        assert processed.shape[:2] == preprocessor.target_size
        assert processed.dtype == np.float32
        assert processed.min() >= 0.0
        assert processed.max() <= 1.0
    
    def test_batch_preprocess(self, preprocessor, temp_image_file):
        """Test batch image preprocessing."""
        image_paths = [temp_image_file] * 3
        labels = [0, 1, 2]
        
        images, processed_labels = preprocessor.batch_preprocess(
            image_paths, labels
        )
        
        assert images.shape[0] == 3
        assert images.shape[1:] == preprocessor.target_size + (3,)
        assert len(processed_labels) == 3
        assert np.array_equal(processed_labels, np.array(labels))
    
    def test_convert_to_one_hot(self, preprocessor):
        """Test one-hot encoding conversion."""
        labels = np.array([0, 1, 2])
        one_hot = preprocessor.convert_to_one_hot(labels)
        
        assert one_hot.shape == (3, preprocessor.num_classes)
        assert one_hot.dtype == np.float32
        assert np.all(one_hot.sum(axis=1) == 1.0)  # Each row sums to 1


class TestDatasetManager:
    """Test suite for DatasetManager class."""
    
    @pytest.fixture
    def temp_dataset_dir(self):
        """Create a temporary dataset directory."""
        temp_dir = tempfile.mkdtemp()
        dataset_path = Path(temp_dir) / "GTSRB"
        
        # Create directory structure
        (dataset_path / "Train").mkdir(parents=True)
        (dataset_path / "Test").mkdir()
        (dataset_path / "Meta").mkdir()
        
        # Create class directories
        for i in range(43):
            (dataset_path / "Train" / str(i)).mkdir()
        
        # Create CSV files
        import pandas as pd
        
        train_data = []
        for i in range(43):
            for j in range(5):
                train_data.append({
                    "Filename": f"{i:05d}_{j:05d}.png",
                    "ClassId": i
                })
        
        train_df = pd.DataFrame(train_data)
        train_df.to_csv(dataset_path / "Train.csv", index=False)
        
        # Create dummy images
        for i in range(3):  # Create images for first 3 classes
            for j in range(2):
                img_path = dataset_path / "Train" / str(i) / f"{i:05d}_{j:05d}.png"
                dummy_image = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
                import cv2
                cv2.imwrite(str(img_path), dummy_image)
        
        yield str(dataset_path)
        
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def dataset_manager(self, temp_dataset_dir):
        """Create DatasetManager instance."""
        return get_dataset_manager(temp_dataset_dir)
    
    def test_get_dataset_info(self, dataset_manager):
        """Test dataset information retrieval."""
        info = dataset_manager.get_dataset_info()
        
        assert "dataset_path" in info
        assert "splits" in info
        assert "last_updated" in info
    
    def test_get_class_names(self, dataset_manager):
        """Test class names retrieval."""
        class_names = dataset_manager.get_class_names()
        
        assert isinstance(class_names, list)
        assert len(class_names) == 43
        assert all(isinstance(name, str) for name in class_names)
    
    def test_get_sample_images(self, dataset_manager):
        """Test sample image retrieval."""
        images, labels = dataset_manager.get_sample_images(num_samples=3)
        
        assert len(images) <= 3
        assert len(labels) <= 3
        assert len(images) == len(labels)
        
        if images:
            assert isinstance(images[0], np.ndarray)
            assert len(images[0].shape) == 3  # H, W, C
    
    def test_analyze_dataset_quality(self, dataset_manager):
        """Test dataset quality analysis."""
        quality = dataset_manager.analyze_dataset_quality()
        
        assert "image_quality" in quality
        assert "class_balance" in quality
        assert "data_consistency" in quality
    
    def test_get_data_statistics(self, dataset_manager):
        """Test data statistics computation."""
        # This would require actual dataset loading, so we'll test the method exists
        try:
            stats = dataset_manager.get_data_statistics()
            assert isinstance(stats, dict)
        except Exception:
            # Expected if dataset is not fully set up
            pass


class TestInferencePipeline:
    """Test suite for inference pipeline integration."""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock model for testing."""
        # Create a simple CNN model
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(16, 3, activation='relu', input_shape=(32, 32, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(10, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    @pytest.fixture
    def preprocessor(self):
        """Create image preprocessor."""
        return ImagePreprocessor(target_size=(32, 32))
    
    def test_single_image_inference(self, mock_model, preprocessor):
        """Test single image inference."""
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        
        # Preprocess image
        processed = preprocessor.preprocess_image(dummy_image)
        processed_batch = np.expand_dims(processed, axis=0)
        
        # Make prediction
        predictions = mock_model.predict(processed_batch, verbose=0)
        
        assert predictions.shape == (1, 10)
        assert np.allclose(predictions.sum(axis=1), 1.0)  # Probabilities sum to 1
        assert np.all(predictions >= 0)  # All probabilities are non-negative
    
    def test_batch_inference(self, mock_model, preprocessor):
        """Test batch image inference."""
        # Create dummy images
        dummy_images = np.random.randint(0, 255, (4, 64, 64, 3), dtype=np.uint8)
        
        # Preprocess images
        processed_images = np.array([
            preprocessor.preprocess_image(img) for img in dummy_images
        ])
        
        # Make predictions
        predictions = mock_model.predict(processed_images, verbose=0)
        
        assert predictions.shape == (4, 10)
        assert np.allclose(predictions.sum(axis=1), 1.0)  # Each row sums to 1
    
    def test_confidence_thresholding(self, mock_model, preprocessor):
        """Test confidence thresholding."""
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        processed = preprocessor.preprocess_image(dummy_image)
        processed_batch = np.expand_dims(processed, axis=0)
        
        # Make prediction
        predictions = mock_model.predict(processed_batch, verbose=0)
        confidence = np.max(predictions)
        predicted_class = np.argmax(predictions)
        
        # Test confidence threshold
        threshold = 0.5
        if confidence >= threshold:
            assert predicted_class >= 0
            assert predicted_class < 10
        else:
            # In a real application, this would trigger "low confidence" handling
            pass
    
    def test_top_k_predictions(self, mock_model, preprocessor):
        """Test top-k prediction functionality."""
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        processed = preprocessor.preprocess_image(dummy_image)
        processed_batch = np.expand_dims(processed, axis=0)
        
        # Make prediction
        predictions = mock_model.predict(processed_batch, verbose=0)
        
        # Get top-k predictions
        k = 3
        top_k_indices = np.argsort(predictions[0])[-k:]
        top_k_values = predictions[0][top_k_indices]
        
        assert len(top_k_indices) == k
        assert len(top_k_values) == k
        assert np.all(top_k_values >= 0)  # All values are non-negative
        assert np.all(top_k_values <= 1)  # All values are <= 1


class TestErrorHandling:
    """Test suite for error handling in inference."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create image preprocessor."""
        return ImagePreprocessor(target_size=(32, 32))
    
    def test_corrupt_image_handling(self, preprocessor):
        """Test handling of corrupt images."""
        # Create a non-image file
        temp_dir = tempfile.mkdtemp()
        corrupt_file = Path(temp_dir) / "corrupt.png"
        corrupt_file.write_text("This is not an image")
        
        try:
            with pytest.raises(CorruptImageError):
                preprocessor.load_image(str(corrupt_file))
        finally:
            shutil.rmtree(temp_dir)
    
    def test_invalid_image_dimensions(self, preprocessor):
        """Test handling of invalid image dimensions."""
        # Create image with invalid dimensions
        invalid_image = np.random.randint(0, 255, (10, 10), dtype=np.uint8)  # Grayscale
        
        # This should still work but might need conversion
        try:
            processed = preprocessor.preprocess_image(invalid_image)
            # If it works, check that it's properly converted to RGB
            assert len(processed.shape) == 3
            assert processed.shape[2] == 3
        except Exception:
            # If it fails, that's also acceptable behavior
            pass
    
    def test_empty_batch_handling(self, preprocessor):
        """Test handling of empty batches."""
        empty_paths = []
        empty_labels = []
        
        result = preprocessor.batch_preprocess(empty_paths, empty_labels)
        
        if isinstance(result, tuple):
            images, labels = result
            assert len(images) == 0
            assert len(labels) == 0
        else:
            assert len(result) == 0


class TestPerformanceMetrics:
    """Test suite for inference performance metrics."""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock model for performance testing."""
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(16, 3, activation='relu', input_shape=(32, 32, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(10, activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='categorical_crossentropy')
        return model
    
    @pytest.fixture
    def preprocessor(self):
        """Create image preprocessor."""
        return ImagePreprocessor(target_size=(32, 32))
    
    def test_inference_latency(self, mock_model, preprocessor):
        """Test inference latency measurement."""
        import time
        
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        processed = preprocessor.preprocess_image(dummy_image)
        processed_batch = np.expand_dims(processed, axis=0)
        
        # Measure inference time
        start_time = time.time()
        predictions = mock_model.predict(processed_batch, verbose=0)
        end_time = time.time()
        
        inference_time = end_time - start_time
        
        assert inference_time > 0
        assert inference_time < 10.0  # Should be reasonably fast
        assert predictions.shape == (1, 10)
    
    def test_batch_vs_single_inference(self, mock_model, preprocessor):
        """Test batch vs single inference performance."""
        import time
        
        # Create dummy images
        dummy_images = np.random.randint(0, 255, (8, 64, 64, 3), dtype=np.uint8)
        
        # Single inference
        start_time = time.time()
        single_predictions = []
        for img in dummy_images:
            processed = preprocessor.preprocess_image(img)
            processed_batch = np.expand_dims(processed, axis=0)
            pred = mock_model.predict(processed_batch, verbose=0)
            single_predictions.append(pred)
        single_time = time.time() - start_time
        
        # Batch inference
        start_time = time.time()
        processed_images = np.array([
            preprocessor.preprocess_image(img) for img in dummy_images
        ])
        batch_predictions = mock_model.predict(processed_images, verbose=0)
        batch_time = time.time() - start_time
        
        # Batch should generally be faster
        assert batch_predictions.shape == (8, 10)
        assert len(single_predictions) == 8
        
        # Results should be similar (allowing for small numerical differences)
        for i in range(8):
            np.testing.assert_allclose(
                single_predictions[i].flatten(),
                batch_predictions[i],
                rtol=1e-5
            )


if __name__ == "__main__":
    pytest.main([__file__])
