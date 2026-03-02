"""Unit tests for data validation module.

This module contains comprehensive tests for dataset validation functionality.
"""

import pytest
import tempfile
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data_validation import DatasetValidator
from src.exceptions import DatasetNotFoundError, InvalidDatasetStructureError


class TestDatasetValidator:
    """Test suite for DatasetValidator class."""
    
    @pytest.fixture
    def temp_dataset_dir(self):
        """Create a temporary dataset directory for testing."""
        temp_dir = tempfile.mkdtemp()
        dataset_path = Path(temp_dir) / "GTSRB"
        
        # Create directory structure
        (dataset_path / "Train").mkdir(parents=True)
        (dataset_path / "Test").mkdir()
        (dataset_path / "Meta").mkdir()
        
        # Create class directories (0-42)
        for i in range(43):
            (dataset_path / "Train" / str(i)).mkdir()
        
        # Create CSV files
        train_data = []
        for i in range(43):
            for j in range(10):  # 10 samples per class
                train_data.append({
                    "Filename": f"{i:05d}_{j:05d}.png",
                    "ClassId": i
                })
        
        train_df = pd.DataFrame(train_data)
        train_df.to_csv(dataset_path / "Train.csv", index=False)
        
        # Test CSV
        test_data = [
            {"Filename": f"test_{i:05d}.png", "ClassId": i % 43}
            for i in range(100)
        ]
        test_df = pd.DataFrame(test_data)
        test_df.to_csv(dataset_path / "Test.csv", index=False)
        
        # Meta CSV
        meta_data = [
            {"ClassId": i, "ClassName": f"Class_{i}"}
            for i in range(43)
        ]
        meta_df = pd.DataFrame(meta_data)
        meta_df.to_csv(dataset_path / "Meta.csv", index=False)
        
        # Add some dummy images
        for i in range(5):  # Add images to first 5 classes
            for j in range(3):  # 3 images per class
                img_path = dataset_path / "Train" / str(i) / f"{i:05d}_{j:05d}.png"
                dummy_image = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
                import cv2
                cv2.imwrite(str(img_path), dummy_image)
        
        yield str(dataset_path)
        
        # Cleanup
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def validator(self, temp_dataset_dir):
        """Create DatasetValidator instance."""
        return DatasetValidator(temp_dataset_dir)
    
    def test_init(self, temp_dataset_dir):
        """Test DatasetValidator initialization."""
        validator = DatasetValidator(temp_dataset_dir)
        
        assert validator.dataset_path == Path(temp_dataset_dir)
        assert validator.expected_classes == set(range(43))
        assert isinstance(validator.validation_results, dict)
    
    def test_validate_dataset_structure_success(self, validator):
        """Test successful dataset structure validation."""
        result = validator.validate_dataset_structure()
        
        assert result is True
        assert validator.validation_results["structure_valid"] is True
    
    def test_validate_dataset_structure_missing_dir(self):
        """Test validation with missing dataset directory."""
        validator = DatasetValidator("/nonexistent/path")
        
        with pytest.raises(DatasetNotFoundError):
            validator.validate_dataset_structure()
    
    def test_validate_dataset_structure_missing_required_dirs(self, temp_dataset_dir):
        """Test validation with missing required directories."""
        # Remove a required directory
        (Path(temp_dataset_dir) / "Test").rmdir()
        
        validator = DatasetValidator(temp_dataset_dir)
        result = validator.validate_dataset_structure()
        
        assert result is False
        assert validator.validation_results["structure_valid"] is False
        assert any("Missing required directory: Test" in issue for issue in validator.validation_results["issues"])
    
    def test_validate_csv_files_success(self, validator):
        """Test successful CSV file validation."""
        result = validator.validate_csv_files()
        
        assert result is True
        assert validator.validation_results["csv_valid"] is True
    
    def test_validate_csv_files_missing_csv(self, temp_dataset_dir):
        """Test validation with missing CSV file."""
        # Remove a CSV file
        (Path(temp_dataset_dir) / "Train.csv").unlink()
        
        validator = DatasetValidator(temp_dataset_dir)
        result = validator.validate_csv_files()
        
        assert result is False
        assert validator.validation_results["csv_valid"] is False
        assert any("Missing required CSV file: Train.csv" in issue for issue in validator.validation_results["issues"])
    
    def test_validate_csv_files_invalid_columns(self, temp_dataset_dir):
        """Test validation with invalid CSV columns."""
        # Create invalid CSV
        invalid_data = [{"WrongColumn": "value"}]
        invalid_df = pd.DataFrame(invalid_data)
        invalid_df.to_csv(Path(temp_dataset_dir) / "Train.csv", index=False)
        
        validator = DatasetValidator(temp_dataset_dir)
        result = validator.validate_csv_files()
        
        assert result is False
        assert any("Missing columns" in issue for issue in validator.validation_results["issues"])
    
    def test_validate_image_integrity_success(self, validator):
        """Test successful image integrity validation."""
        result = validator.validate_image_integrity(sample_size=10)
        
        assert result is True
        assert validator.validation_results["images_valid"] is True
    
    def test_validate_image_integrity_no_images(self, temp_dataset_dir):
        """Test validation with no images."""
        # Remove all images
        for class_dir in (Path(temp_dataset_dir) / "Train").iterdir():
            if class_dir.is_dir():
                for img_file in class_dir.iterdir():
                    img_file.unlink()
        
        validator = DatasetValidator(temp_dataset_dir)
        result = validator.validate_image_integrity()
        
        assert result is False
        assert any("No image files found" in issue for issue in validator.validation_results["issues"])
    
    def test_analyze_class_distribution(self, validator):
        """Test class distribution analysis."""
        distribution = validator.analyze_class_distribution()
        
        assert "class_counts" in distribution
        assert "total_samples" in distribution
        assert "min_samples" in distribution
        assert "max_samples" in distribution
        assert "mean_samples" in distribution
        assert "std_samples" in distribution
        assert "imbalance_ratio" in distribution
    
    def test_run_full_validation(self, validator):
        """Test full validation pipeline."""
        results = validator.run_full_validation(sample_size=5)
        
        assert "overall_valid" in results
        assert "structure_valid" in results
        assert "csv_valid" in results
        assert "images_valid" in results
        assert "issues" in results
        assert "statistics" in results
        assert "class_distribution" in results
    
    def test_save_validation_report(self, validator, temp_dataset_dir):
        """Test saving validation report."""
        validator.run_full_validation()
        
        report_path = Path(temp_dataset_dir) / "test_report.json"
        validator.save_validation_report(str(report_path))
        
        assert report_path.exists()
        
        # Check if report contains expected fields
        import json
        with open(report_path, 'r') as f:
            report = json.load(f)
        
        assert "validation_results" in report
        assert "dataset_path" in report
        assert "timestamp" in report


if __name__ == "__main__":
    pytest.main([__file__])
