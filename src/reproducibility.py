"""Reproducibility utilities for the Traffic Sign Recognition system.

This module provides functions to ensure reproducible results across
different runs by setting seeds and configuring deterministic operations.
"""

import os
import random
import numpy as np
import tensorflow as tf
from typing import Optional

from .config import get_config
from .logger import get_logger


class ReproducibilityManager:
    """Manager for ensuring reproducible results in ML experiments."""
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize reproducibility manager.
        
        Args:
            seed: Random seed to use. If None, uses config default.
        """
        self.logger = get_logger(__name__)
        config = get_config()
        
        self.seed = seed or config.system.random_seed
        self.deterministic_ops = config.system.deterministic_ops
        
        self.logger.info(f"Reproducibility manager initialized with seed: {self.seed}")
    
    def set_seeds(self) -> None:
        """Set random seeds for all relevant libraries."""
        self.logger.info("Setting random seeds for reproducibility")
        
        # Set Python random seed
        random.seed(self.seed)
        
        # Set NumPy random seed
        np.random.seed(self.seed)
        
        # Set TensorFlow random seed
        tf.random.set_seed(self.seed)
        
        # Set environment variables for additional reproducibility
        os.environ['PYTHONHASHSEED'] = str(self.seed)
        os.environ['TF_DETERMINISTIC_OPS'] = '1' if self.deterministic_ops else '0'
        
        self.logger.info(f"Random seeds set to: {self.seed}")
    
    def configure_tensorflow(self) -> None:
        """Configure TensorFlow for deterministic operations."""
        self.logger.info("Configuring TensorFlow for reproducibility")
        
        if self.deterministic_ops:
            # Enable deterministic operations
            tf.config.experimental.enable_op_determinism()
            
            # Configure GPU for reproducibility if available
            try:
                gpus = tf.config.list_physical_devices('GPU')
                if gpus:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    self.logger.info("GPU memory growth enabled for reproducibility")
            except RuntimeError as e:
                self.logger.warning(f"Could not configure GPU for reproducibility: {e}")
        
        # Configure thread pool for reproducibility
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
        
        self.logger.info("TensorFlow configured for reproducibility")
    
    def setup_reproducibility(self) -> None:
        """Setup complete reproducibility environment."""
        self.logger.info("Setting up reproducibility environment")
        
        self.set_seeds()
        self.configure_tensorflow()
        
        self.logger.info("Reproducibility environment setup complete")
    
    def get_reproducibility_info(self) -> dict:
        """Get information about current reproducibility settings.
        
        Returns:
            Dictionary containing reproducibility configuration.
        """
        return {
            "seed": self.seed,
            "deterministic_ops": self.deterministic_ops,
            "python_hash_seed": os.environ.get('PYTHONHASHSEED'),
            "tf_deterministic_ops": os.environ.get('TF_DETERMINISTIC_OPS'),
            "tf_version": tf.__version__,
            "numpy_version": np.__version__,
            "gpu_available": len(tf.config.list_physical_devices('GPU')) > 0
        }
    
    def save_reproducibility_snapshot(self, filepath: str) -> None:
        """Save reproducibility configuration snapshot.
        
        Args:
            filepath: Path to save the snapshot file.
        """
        import json
        from pathlib import Path
        
        snapshot = {
            "reproducibility_config": self.get_reproducibility_info(),
            "environment_info": {
                "python_version": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
                "platform": os.name,
                "cwd": os.getcwd()
            }
        }
        
        # Save snapshot
        snapshot_path = Path(filepath)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(snapshot_path, 'w') as f:
            json.dump(snapshot, f, indent=2)
        
        self.logger.info(f"Reproducibility snapshot saved to: {filepath}")


def setup_reproducibility(seed: Optional[int] = None) -> ReproducibilityManager:
    """Setup reproducibility for the current session.
    
    Args:
        seed: Random seed to use. If None, uses config default.
        
    Returns:
        Configured reproducibility manager.
    """
    manager = ReproducibilityManager(seed)
    manager.setup_reproducibility()
    return manager


def validate_reproducibility() -> bool:
    """Validate that reproducibility settings are properly configured.
    
    Returns:
        True if reproducibility is properly configured, False otherwise.
    """
    logger = get_logger(__name__)
    
    try:
        config = get_config()
        
        # Check environment variables
        python_hash_seed = os.environ.get('PYTHONHASHSEED')
        tf_deterministic_ops = os.environ.get('TF_DETERMINISTIC_OPS')
        
        if python_hash_seed != str(config.system.random_seed):
            logger.warning(f"PYTHONHASHSEED not set correctly: {python_hash_seed}")
            return False
        
        if config.system.deterministic_ops and tf_deterministic_ops != '1':
            logger.warning("TF_DETERMINISTIC_OPS not enabled")
            return False
        
        # Test random number generation
        test_seed = 12345
        random.seed(test_seed)
        np.random.seed(test_seed)
        tf.random.set_seed(test_seed)
        
        # Generate some random numbers
        py_rand1 = random.random()
        np_rand1 = np.random.random()
        tf_rand1 = tf.random.normal((1,)).numpy()[0]
        
        # Reset seeds and generate again
        random.seed(test_seed)
        np.random.seed(test_seed)
        tf.random.set_seed(test_seed)
        
        py_rand2 = random.random()
        np_rand2 = np.random.random()
        tf_rand2 = tf.random.normal((1,)).numpy()[0]
        
        # Check if results are identical
        if py_rand1 == py_rand2 and np_rand1 == np_rand2 and tf_rand1 == tf_rand2:
            logger.info("Reproducibility validation passed")
            return True
        else:
            logger.warning("Reproducibility validation failed - random numbers differ")
            return False
            
    except Exception as e:
        logger.error(f"Error during reproducibility validation: {e}")
        return False


class RandomState:
    """Context manager for temporary random state manipulation."""
    
    def __init__(self, seed: Optional[int] = None):
        """Initialize random state context manager.
        
        Args:
            seed: Temporary seed to use within context.
        """
        self.seed = seed
        self.logger = get_logger(__name__)
        
        # Store current state
        self.py_state = random.getstate()
        self.np_state = np.random.get_state()
        
    def __enter__(self):
        """Enter context and set temporary seed."""
        if self.seed is not None:
            self.logger.debug(f"Setting temporary random seed: {self.seed}")
            random.seed(self.seed)
            np.random.seed(self.seed)
            tf.random.set_seed(self.seed)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context and restore original state."""
        self.logger.debug("Restoring original random state")
        random.setstate(self.py_state)
        np.random.set_state(self.np_state)
        # TensorFlow doesn't have a direct way to save/restore state
        if self.seed is not None:
            config = get_config()
            tf.random.set_seed(config.system.random_seed)


# Global reproducibility manager
_reproducibility_manager: Optional[ReproducibilityManager] = None


def get_reproducibility_manager() -> ReproducibilityManager:
    """Get global reproducibility manager.
    
    Returns:
        Global reproducibility manager instance.
    """
    global _reproducibility_manager
    if _reproducibility_manager is None:
        _reproducibility_manager = setup_reproducibility()
    return _reproducibility_manager


def reset_reproducibility() -> None:
    """Reset global reproducibility manager."""
    global _reproducibility_manager
    _reproducibility_manager = None
