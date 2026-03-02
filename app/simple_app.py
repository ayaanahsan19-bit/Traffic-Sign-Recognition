"""Simple Streamlit app for testing without complex imports."""

import streamlit as st
import sys
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

# Add src to path for basic imports
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

st.markdown("""
# 🚦 Traffic Sign Recognition System

## System Status
""")

# Test basic imports
col1, col2, col3 = st.columns(3)

with col1:
    try:
        import tensorflow as tf
        st.success(f"✅ TensorFlow {tf.__version__}")
    except ImportError:
        st.error("❌ TensorFlow not found")

with col2:
    try:
        import cv2
        st.success(f"✅ OpenCV {cv2.__version__}")
    except ImportError:
        st.error("❌ OpenCV not found")

with col3:
    try:
        import pandas as pd
        st.success(f"✅ Pandas {pd.__version__}")
    except ImportError:
        st.error("❌ Pandas not found")

st.markdown("---")

# Load configuration
st.markdown("## Configuration")

try:
    config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    st.json(config)
    
except Exception as e:
    st.error(f"Error loading configuration: {e}")

st.markdown("---")

# Simple demo
st.markdown("## Demo: Image Classification")

# Create a simple upload interface
uploaded_file = st.file_uploader("Upload a traffic sign image", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded image", use_column_width=True)
    
    # Mock prediction (replace with actual model inference)
    mock_classes = [
        "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
        "Stop", "No entry", "Yield", "Priority road", "Road work"
    ]
    
    # Generate random predictions
    probabilities = np.random.dirichlet(np.ones(len(mock_classes)))
    predicted_class = np.argmax(probabilities)
    
    st.markdown("### Prediction Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"**Predicted Class:** {mock_classes[predicted_class]}")
        st.markdown(f"**Confidence:** {probabilities[predicted_class]:.2%}")
    
    with col2:
        # Create a simple bar chart
        df = pd.DataFrame({
            'Class': mock_classes,
            'Probability': probabilities
        })
        df = df.sort_values('Probability', ascending=True)
        
        st.bar_chart(df.set_index('Class')['Probability'])

st.markdown("---")

st.markdown("## Next Steps")

st.markdown("""
To enable full functionality:

1. **Download the GTSRB dataset** and place it in `data/raw/GTSRB/`
2. **Train a model** using the CLI: `python -m src.cli train`
3. **Load trained models** for real inference

### Available Commands:
- `python -m src.cli validate` - Validate dataset
- `python -m src.cli train` - Train model
- `python -m src.cli evaluate` - Evaluate model
- `python -m src.cli info` - System information
""")

st.markdown("---")

st.markdown("### System Information")
st.json({
    "Python Version": sys.version,
    "Streamlit Version": st.__version__,
    "Current Directory": str(Path.cwd()),
    "App Directory": str(Path(__file__).parent)
})
