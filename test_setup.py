"""Simple test script to verify the system setup."""

import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

try:
    print("Testing basic imports...")
    
    # Test basic dependencies
    import tensorflow as tf
    print(f"✅ TensorFlow {tf.__version__}")
    
    import streamlit as st
    print(f"✅ Streamlit {st.__version__}")
    
    import cv2
    print(f"✅ OpenCV {cv2.__version__}")
    
    import pandas as pd
    print(f"✅ Pandas {pd.__version__}")
    
    import numpy as np
    print(f"✅ NumPy {np.__version__}")
    
    print("\nTesting configuration...")
    
    # Test basic config without circular imports
    import yaml
    config_path = Path(__file__).parent / "configs" / "config.yaml"
    
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("✅ Configuration loaded successfully")
        print(f"   Dataset path: {config.get('data', {}).get('raw_path', 'Not set')}")
        print(f"   Image size: {config.get('data', {}).get('image_size', 'Not set')}")
        print(f"   Number of classes: {config.get('data', {}).get('num_classes', 'Not set')}")
    else:
        print("❌ Configuration file not found")
    
    print("\n✅ All basic tests passed!")
    print("\nTo run the Streamlit app, use:")
    print("   streamlit run app/app.py")
    
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please install missing dependencies with:")
    print("   pip install tensorflow streamlit opencv-python pandas numpy")
except Exception as e:
    print(f"❌ Error: {e}")
