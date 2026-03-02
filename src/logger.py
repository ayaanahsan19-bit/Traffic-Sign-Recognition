"""Centralized logging configuration for the Traffic Sign Recognition system.

This module provides a unified logging interface with file rotation,
console output, and configurable log levels.
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

try:
    from .config import get_config
except ImportError:
    # Handle circular import for direct execution
    def get_config():
        """Fallback config for logger initialization."""
        import yaml
        from pathlib import Path
        config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
        if config_path.exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        return {}


class ColoredFormatter(logging.Formatter):
    """Custom formatter with color support for console output."""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
        'RESET': '\033[0m'      # Reset
    }
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record with colors.
        
        Args:
            record: Log record to format.
            
        Returns:
            Formatted log string with colors.
        """
        # Save original levelname
        original_levelname = record.levelname
        
        # Add color to levelname
        if record.levelname in self.COLORS:
            record.levelname = (
                f"{self.COLORS[record.levelname]}"
                f"{record.levelname}"
                f"{self.COLORS['RESET']}"
            )
        
        # Format the message
        formatted = super().format(record)
        
        # Restore original levelname
        record.levelname = original_levelname
        
        return formatted


def setup_logging(
    level: Optional[str] = None,
    log_file: Optional[str] = None,
    console_output: bool = True,
    colored_output: bool = True
) -> None:
    """Setup centralized logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Path to log file. If None, uses config default.
        console_output: Whether to output to console.
        colored_output: Whether to use colored console output.
    """
    try:
        config = get_config()
        
        # Use provided values or config defaults
        log_level = level or config.logging.level
        log_path = log_file or config.logging.file_path
        log_format = config.logging.format
        max_bytes = config.logging.max_bytes
        backup_count = config.logging.backup_count
        
        # Create log directory if it doesn't exist
        log_file_path = Path(log_path)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, log_level.upper()))
        
        # Clear existing handlers
        root_logger.handlers.clear()
        
        # File handler with rotation
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding='utf-8'
        )
        file_formatter = logging.Formatter(log_format)
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
        
        # Console handler
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            
            if colored_output and sys.stdout.isatty():
                console_formatter = ColoredFormatter(log_format)
            else:
                console_formatter = logging.Formatter(log_format)
                
            console_handler.setFormatter(console_formatter)
            root_logger.addHandler(console_handler)
        
        # Set specific logger levels to avoid duplicate logs
        logging.getLogger("tensorflow").setLevel(logging.WARNING)
        logging.getLogger("matplotlib").setLevel(logging.WARNING)
        logging.getLogger("PIL").setLevel(logging.WARNING)
        
    except Exception as e:
        # Fallback to basic logging if setup fails
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler(sys.stdout)]
        )
        logging.error(f"Failed to setup advanced logging: {e}")


def get_logger(name: str) -> logging.Logger:
    """Get logger instance with the specified name.
    
    Args:
        name: Logger name (typically __name__).
        
    Returns:
        Logger instance.
    """
    return logging.getLogger(name)


def log_system_info() -> None:
    """Log system information for debugging."""
    logger = get_logger(__name__)
    
    try:
        import platform
        import tensorflow as tf
        import cv2
        import streamlit as st
        
        logger.info("=== System Information ===")
        logger.info(f"Python version: {platform.python_version()}")
        logger.info(f"Platform: {platform.platform()}")
        logger.info(f"TensorFlow version: {tf.__version__}")
        logger.info(f"OpenCV version: {cv2.__version__}")
        logger.info(f"Streamlit version: {st.__version__}")
        
        # GPU information
        gpu_devices = tf.config.list_physical_devices('GPU')
        if gpu_devices:
            logger.info(f"GPU devices available: {len(gpu_devices)}")
            for i, device in enumerate(gpu_devices):
                logger.info(f"  GPU {i}: {device.name}")
        else:
            logger.info("No GPU devices available")
        
        logger.info("=== End System Information ===")
        
    except ImportError as e:
        logger.warning(f"Could not import some packages for system info: {e}")
    except Exception as e:
        logger.error(f"Error logging system info: {e}")


def log_config_summary() -> None:
    """Log configuration summary for debugging."""
    logger = get_logger(__name__)
    
    try:
        config = get_config()
        
        logger.info("=== Configuration Summary ===")
        logger.info(f"Random seed: {config.system.random_seed}")
        logger.info(f"Deterministic ops: {config.system.deterministic_ops}")
        logger.info(f"Data path: {config.data.raw_path}")
        logger.info(f"Image size: {config.data.image_size}")
        logger.info(f"Batch size: {config.data.batch_size}")
        logger.info(f"Number of classes: {config.data.num_classes}")
        logger.info(f"Training epochs: {config.training.epochs}")
        logger.info(f"MLflow tracking URI: {config.mlflow.tracking_uri}")
        logger.info("=== End Configuration Summary ===")
        
    except Exception as e:
        logger.error(f"Error logging configuration summary: {e}")


class LoggerMixin:
    """Mixin class to add logging capabilities to any class."""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class."""
        return get_logger(self.__class__.__module__ + "." + self.__class__.__name__)


def log_function_call(func):
    """Decorator to log function calls with arguments and return value.
    
    Args:
        func: Function to decorate.
        
    Returns:
        Decorated function.
    """
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        logger.debug(f"Calling {func.__name__} with args={args}, kwargs={kwargs}")
        
        try:
            result = func(*args, **kwargs)
            logger.debug(f"{func.__name__} returned successfully")
            return result
        except Exception as e:
            logger.error(f"{func.__name__} raised exception: {e}")
            raise
    
    return wrapper


def log_performance(func):
    """Decorator to log function execution time.
    
    Args:
        func: Function to decorate.
        
    Returns:
        Decorated function.
    """
    import time
    
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        start_time = time.time()
        
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            logger.info(f"{func.__name__} executed in {execution_time:.3f} seconds")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"{func.__name__} failed after {execution_time:.3f} seconds: {e}")
            raise
    
    return wrapper


# Initialize logging on module import
try:
    setup_logging()
except Exception:
    # Fallback to basic logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
