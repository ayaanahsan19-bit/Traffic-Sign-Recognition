"""Custom exception classes for the Traffic Sign Recognition system.

This module defines structured exception classes for different error scenarios
throughout the ML pipeline, providing better error handling and debugging.
"""

from typing import Optional


class TrafficSignRecognitionError(Exception):
    """Base exception class for the Traffic Sign Recognition system."""
    
    def __init__(self, message: str, details: Optional[str] = None):
        """Initialize base exception.
        
        Args:
            message: Error message.
            details: Additional error details.
        """
        super().__init__(message)
        self.message = message
        self.details = details
    
    def __str__(self) -> str:
        """String representation of the exception."""
        if self.details:
            return f"{self.message}\nDetails: {self.details}"
        return self.message


class DatasetNotFoundError(TrafficSignRecognitionError):
    """Raised when dataset directory or files are not found."""
    
    def __init__(self, dataset_path: str, details: Optional[str] = None):
        """Initialize dataset not found error.
        
        Args:
            dataset_path: Path to the missing dataset.
            details: Additional error details.
        """
        message = f"Dataset not found at path: {dataset_path}"
        super().__init__(message, details)
        self.dataset_path = dataset_path


class InvalidDatasetStructureError(TrafficSignRecognitionError):
    """Raised when dataset structure doesn't match expected format."""
    
    def __init__(self, expected_structure: str, actual_structure: str, details: Optional[str] = None):
        """Initialize invalid dataset structure error.
        
        Args:
            expected_structure: Description of expected structure.
            actual_structure: Description of actual structure found.
            details: Additional error details.
        """
        message = f"Invalid dataset structure. Expected: {expected_structure}, Found: {actual_structure}"
        super().__init__(message, details)
        self.expected_structure = expected_structure
        self.actual_structure = actual_structure


class CorruptImageError(TrafficSignRecognitionError):
    """Raised when an image file is corrupted or cannot be processed."""
    
    def __init__(self, image_path: str, reason: str, details: Optional[str] = None):
        """Initialize corrupt image error.
        
        Args:
            image_path: Path to the corrupt image.
            reason: Reason why the image is corrupt.
            details: Additional error details.
        """
        message = f"Corrupt image at {image_path}: {reason}"
        super().__init__(message, details)
        self.image_path = image_path
        self.reason = reason


class ModelLoadError(TrafficSignRecognitionError):
    """Raised when a model cannot be loaded or initialized."""
    
    def __init__(self, model_path: str, reason: str, details: Optional[str] = None):
        """Initialize model load error.
        
        Args:
            model_path: Path to the model file.
            reason: Reason why model loading failed.
            details: Additional error details.
        """
        message = f"Failed to load model from {model_path}: {reason}"
        super().__init__(message, details)
        self.model_path = model_path
        self.reason = reason


class InferenceError(TrafficSignRecognitionError):
    """Raised when inference fails on input data."""
    
    def __init__(self, input_info: str, reason: str, details: Optional[str] = None):
        """Initialize inference error.
        
        Args:
            input_info: Information about the input that caused the error.
            reason: Reason why inference failed.
            details: Additional error details.
        """
        message = f"Inference failed for input {input_info}: {reason}"
        super().__init__(message, details)
        self.input_info = input_info
        self.reason = reason


class ConfigError(TrafficSignRecognitionError):
    """Raised when configuration is invalid or cannot be loaded."""
    
    def __init__(self, config_path: str, reason: str, details: Optional[str] = None):
        """Initialize configuration error.
        
        Args:
            config_path: Path to the configuration file.
            reason: Reason why configuration is invalid.
            details: Additional error details.
        """
        message = f"Configuration error in {config_path}: {reason}"
        super().__init__(message, details)
        self.config_path = config_path
        self.reason = reason


class TrainingError(TrafficSignRecognitionError):
    """Raised when model training fails."""
    
    def __init__(self, model_name: str, epoch: Optional[int], reason: str, details: Optional[str] = None):
        """Initialize training error.
        
        Args:
            model_name: Name of the model being trained.
            epoch: Epoch number where error occurred (if applicable).
            reason: Reason why training failed.
            details: Additional error details.
        """
        epoch_info = f" at epoch {epoch}" if epoch is not None else ""
        message = f"Training failed for model {model_name}{epoch_info}: {reason}"
        super().__init__(message, details)
        self.model_name = model_name
        self.epoch = epoch
        self.reason = reason


class DataValidationError(TrafficSignRecognitionError):
    """Raised when data validation fails."""
    
    def __init__(self, validation_type: str, expected: str, actual: str, details: Optional[str] = None):
        """Initialize data validation error.
        
        Args:
            validation_type: Type of validation that failed.
            expected: Expected value or condition.
            actual: Actual value or condition found.
            details: Additional error details.
        """
        message = f"Data validation failed for {validation_type}. Expected: {expected}, Actual: {actual}"
        super().__init__(message, details)
        self.validation_type = validation_type
        self.expected = expected
        self.actual = actual


class EvaluationError(TrafficSignRecognitionError):
    """Raised when model evaluation fails."""
    
    def __init__(self, model_name: str, evaluation_type: str, reason: str, details: Optional[str] = None):
        """Initialize evaluation error.
        
        Args:
            model_name: Name of the model being evaluated.
            evaluation_type: Type of evaluation that failed.
            reason: Reason why evaluation failed.
            details: Additional error details.
        """
        message = f"Evaluation failed for model {model_name} ({evaluation_type}): {reason}"
        super().__init__(message, details)
        self.model_name = model_name
        self.evaluation_type = evaluation_type
        self.reason = reason


class UIError(TrafficSignRecognitionError):
    """Raised when UI operations fail."""
    
    def __init__(self, component: str, operation: str, reason: str, details: Optional[str] = None):
        """Initialize UI error.
        
        Args:
            component: UI component where error occurred.
            operation: Operation that failed.
            reason: Reason why operation failed.
            details: Additional error details.
        """
        message = f"UI error in {component} during {operation}: {reason}"
        super().__init__(message, details)
        self.component = component
        self.operation = operation
        self.reason = reason


class ExperimentTrackingError(TrafficSignRecognitionError):
    """Raised when experiment tracking operations fail."""
    
    def __init__(self, operation: str, reason: str, details: Optional[str] = None):
        """Initialize experiment tracking error.
        
        Args:
            operation: Operation that failed (e.g., logging, saving).
            reason: Reason why operation failed.
            details: Additional error details.
        """
        message = f"Experiment tracking error during {operation}: {reason}"
        super().__init__(message, details)
        self.operation = operation
        self.reason = reason
