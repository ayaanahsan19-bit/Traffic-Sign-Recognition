"""Configuration management module for the Traffic Sign Recognition system.

This module handles loading and validating configuration from YAML files,
providing centralized access to all system parameters.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

try:
    from .exceptions import ConfigError
    from .logger import get_logger
except ImportError:
    # Handle relative imports for direct execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    
    class ConfigError(Exception):
        """Configuration-related error."""
        pass
    
    def get_logger(name: str):
        """Fallback logger for config initialization."""
        import logging
        return logging.getLogger(name)


@dataclass
class SystemConfig:
    """System-level configuration."""
    random_seed: int = 42
    deterministic_ops: bool = True


@dataclass
class DataConfig:
    """Data-related configuration."""
    raw_path: str = "data/raw/GTSRB"
    processed_path: str = "data/processed"
    image_size: list = field(default_factory=lambda: [32, 32])
    batch_size: int = 32
    validation_split: float = 0.2
    test_split: float = 0.1
    num_classes: int = 43


@dataclass
class AugmentationConfig:
    """Data augmentation configuration."""
    rotation_range: float = 15
    zoom_range: float = 0.1
    brightness_range: list = field(default_factory=lambda: [0.8, 1.2])
    width_shift_range: float = 0.1
    height_shift_range: float = 0.1
    horizontal_flip: bool = False


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = ""
    depth: int = 4
    filters_base: int = 32
    dropout_rate: float = 0.5
    l2_reg: float = 0.001
    input_shape: list = field(default_factory=lambda: [96, 96, 3])
    base_trainable: bool = False
    fine_tune_at: int = 100


@dataclass
class TrainingConfig:
    """Training configuration."""
    epochs: int = 50
    early_stopping_patience: int = 10
    reduce_lr_patience: int = 5
    min_lr: float = 1e-6
    optimizer_config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    metrics: list = field(default_factory=lambda: ["accuracy", "precision", "recall", "f1_score"])
    save_confusion_matrix: bool = True
    save_misclassified: bool = True
    max_misclassified_samples: int = 20


@dataclass
class MLflowConfig:
    """MLflow configuration."""
    tracking_uri: str = "experiments/mlruns"
    experiment_name: str = "traffic_sign_recognition"


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: str = "logs/system.log"
    max_bytes: int = 10485760
    backup_count: int = 5


@dataclass
class UIConfig:
    """UI configuration."""
    title: str = "Traffic Sign Recognition System"
    confidence_threshold: float = 0.5
    max_upload_size: int = 10


class Config:
    """Central configuration manager for the Traffic Sign Recognition system.
    
    This class loads configuration from YAML files and provides typed access
    to all system parameters through dataclass attributes.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager.
        
        Args:
            config_path: Path to configuration YAML file. If None, uses default.
            
        Raises:
            ConfigError: If configuration file cannot be loaded or is invalid.
        """
        self.logger = get_logger(__name__)
        
        if config_path is None:
            config_path = self._get_default_config_path()
        
        self.config_path = Path(config_path)
        self._config_data = self._load_config()
        
        # Initialize configuration objects
        self.system = SystemConfig(**self._config_data.get("system", {}))
        self.data = DataConfig(**self._config_data.get("data", {}))
        self.augmentation = AugmentationConfig(**self._config_data.get("augmentation", {}))
        
        # Model configurations
        models_config = self._config_data.get("models", {})
        self.custom_cnn = ModelConfig(**models_config.get("custom_cnn", {}))
        self.transfer_learning = ModelConfig(**models_config.get("transfer_learning", {}))
        
        # Training configuration
        training_config = self._config_data.get("training", {})
        self.training = TrainingConfig(
            **{k: v for k, v in training_config.items() if k != "optimizers"},
            optimizer_config=training_config.get("optimizers", {})
        )
        
        self.evaluation = EvaluationConfig(**self._config_data.get("evaluation", {}))
        self.mlflow = MLflowConfig(**self._config_data.get("mlflow", {}))
        self.logging = LoggingConfig(**self._config_data.get("logging", {}))
        self.ui = UIConfig(**self._config_data.get("ui", {}))
        
        self.logger.info(f"Configuration loaded from {self.config_path}")
    
    def _get_default_config_path(self) -> str:
        """Get default configuration file path."""
        current_dir = Path(__file__).parent.parent
        return str(current_dir / "configs" / "config.yaml")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file.
        
        Returns:
            Dictionary containing configuration data.
            
        Raises:
            ConfigError: If configuration file cannot be loaded or parsed.
        """
        try:
            if not self.config_path.exists():
                raise ConfigError(f"Configuration file not found: {self.config_path}")
            
            with open(self.config_path, 'r', encoding='utf-8') as file:
                config_data = yaml.safe_load(file)
                
            if config_data is None:
                raise ConfigError("Configuration file is empty")
                
            return config_data
            
        except yaml.YAMLError as e:
            raise ConfigError(f"Error parsing YAML configuration: {e}")
        except Exception as e:
            raise ConfigError(f"Error loading configuration: {e}")
    
    def save_config(self, output_path: Optional[str] = None) -> None:
        """Save current configuration to YAML file.
        
        Args:
            output_path: Path to save configuration. If None, overwrites original.
        """
        if output_path is None:
            output_path = self.config_path
        
        config_dict = {
            "system": self.system.__dict__,
            "data": self.data.__dict__,
            "augmentation": self.augmentation.__dict__,
            "models": {
                "custom_cnn": self.custom_cnn.__dict__,
                "transfer_learning": self.transfer_learning.__dict__
            },
            "training": {
                **{k: v for k, v in self.training.__dict__.items() if k != "optimizer_config"},
                "optimizers": self.training.optimizer_config
            },
            "evaluation": self.evaluation.__dict__,
            "mlflow": self.mlflow.__dict__,
            "logging": self.logging.__dict__,
            "ui": self.ui.__dict__
        }
        
        try:
            with open(output_path, 'w', encoding='utf-8') as file:
                yaml.dump(config_dict, file, default_flow_style=False, indent=2)
            
            self.logger.info(f"Configuration saved to {output_path}")
            
        except Exception as e:
            raise ConfigError(f"Error saving configuration: {e}")
    
    def get_model_config(self, model_type: str) -> ModelConfig:
        """Get configuration for specific model type.
        
        Args:
            model_type: Type of model ("custom_cnn" or "transfer_learning").
            
        Returns:
            Model configuration object.
            
        Raises:
            ConfigError: If model type is not recognized.
        """
        if model_type == "custom_cnn":
            return self.custom_cnn
        elif model_type == "transfer_learning":
            return self.transfer_learning
        else:
            raise ConfigError(f"Unknown model type: {model_type}")
    
    def validate_paths(self) -> None:
        """Validate that all configured paths exist or can be created."""
        # Check data paths
        raw_path = Path(self.data.raw_path)
        if not raw_path.exists():
            raise ConfigError(f"Raw data path does not exist: {raw_path}")
        
        # Create necessary directories
        for path_key in ["processed_path"]:
            path = Path(getattr(self.data, path_key))
            path.mkdir(parents=True, exist_ok=True)
        
        # Create other necessary directories
        for dir_name in ["logs", "models", "reports", "experiments"]:
            Path(dir_name).mkdir(exist_ok=True)
        
        self.logger.info("Path validation completed")


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get global configuration instance.
    
    Returns:
        Global configuration object.
    """
    global _config
    if _config is None:
        _config = Config()
        _config.validate_paths()
    return _config


def reload_config(config_path: Optional[str] = None) -> Config:
    """Reload configuration from file.
    
    Args:
        config_path: Path to configuration file. If None, uses default.
        
    Returns:
        New configuration object.
    """
    global _config
    _config = Config(config_path)
    _config.validate_paths()
    return _config


# Fix: allow config.data.image_size as well as config["data"]["image_size"]
class _AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

def _wrap(value):
    if isinstance(value, dict):
        return _AttrDict({k: _wrap(v) for k, v in value.items()})
    return value

_original_get_config = get_config

def get_config(*args, **kwargs):
    return _wrap(_original_get_config(*args, **kwargs))
