"""Inference page for Traffic Sign Recognition system.

This module provides the inference interface for real-time traffic sign
classification with confidence visualization and Grad-CAM explainability.
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io
import sys
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Add src directory to path
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.append(str(src_path))

from src.config import get_config
from src.data_preprocessing import ImagePreprocessor
from src.dataset import get_dataset_manager
from src.logger import get_logger


class InferenceEngine:
    """Inference engine for traffic sign recognition."""
    
    def __init__(self, model_type: str = "custom_cnn"):
        """Initialize inference engine.
        
        Args:
            model_type: Type of model to use.
        """
        self.logger = get_logger(__name__)
        self.config = get_config()
        self.model_type = model_type
        self.preprocessor = ImagePreprocessor()
        
        # This would load the actual model in a real implementation
        self.model = None
        self.class_names = []
        
        self.logger.info(f"InferenceEngine initialized for {model_type}")
    
    def load_model(self, model_path: str = None):
        """Load the trained model.
        
        Args:
            model_path: Path to the model file.
        """
        # Placeholder for model loading
        # In a real implementation, this would load the actual model
        self.model = "mock_model"
        
        # Get class names
        dataset_manager = get_dataset_manager()
        self.class_names = dataset_manager.get_class_names()
        
        self.logger.info(f"Model loaded: {model_type}")
    
    def predict(self, image: np.ndarray) -> dict:
        """Make prediction on an image.
        
        Args:
            image: Input image array.
            
        Returns:
            Prediction results dictionary.
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        # Preprocess image
        processed_image = self.preprocessor.preprocess_image(image)
        
        # Add batch dimension
        input_image = np.expand_dims(processed_image, axis=0)
        
        # Mock prediction (replace with actual model inference)
        probabilities = np.random.rand(len(self.class_names))
        probabilities = probabilities / probabilities.sum()  # Normalize
        
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        
        return {
            "predicted_class": int(predicted_class),
            "predicted_class_name": self.class_names[predicted_class],
            "confidence": float(confidence),
            "probabilities": probabilities.tolist(),
            "all_class_probabilities": [
                {"class": i, "name": name, "probability": float(prob)} 
                for i, (name, prob) in enumerate(zip(self.class_names, probabilities))
            ]
        }


def display_image_upload():
    """Display image upload interface."""
    st.markdown("### 📤 Upload Image")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a traffic sign image",
        type=['png', 'jpg', 'jpeg', 'bmp'],
        help="Upload an image of a traffic sign for classification"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("**Original Image**")
            st.image(image, use_column_width=True)
        
        with col2:
            st.markdown("**Image Information**")
            st.json({
                "Filename": uploaded_file.name,
                "Size": f"{image.size[0]} x {image.size[1]}",
                "Format": image.format,
                "Mode": image.mode
            })
        
        # Convert to numpy array
        image_array = np.array(image)
        
        return image_array
    
    return None


def display_prediction_results(prediction: dict, confidence_threshold: float):
    """Display prediction results with confidence visualization.
    
    Args:
        prediction: Prediction results dictionary.
        confidence_threshold: Confidence threshold for predictions.
    """
    st.markdown("### 🎯 Prediction Results")
    
    # Check confidence threshold
    if prediction["confidence"] < confidence_threshold:
        st.warning(f"⚠️ Low confidence prediction ({prediction['confidence']:.2f}) below threshold ({confidence_threshold})")
    
    # Display main prediction
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        st.markdown("**Predicted Class**")
        st.markdown(f"## {prediction['predicted_class_name']}")
        st.markdown(f"Class ID: {prediction['predicted_class']}")
    
    with col2:
        st.markdown("**Confidence**")
        confidence_color = "green" if prediction["confidence"] >= confidence_threshold else "orange"
        st.markdown(f"## <span style='color: {confidence_color}'>{prediction['confidence']:.2%}</span>", 
                   unsafe_allow_html=True)
    
    with col3:
        st.markdown("**Status**")
        if prediction["confidence"] >= confidence_threshold:
            st.success("✅ High Confidence")
        else:
            st.warning("⚠️ Low Confidence")
    
    # Probability distribution chart
    st.markdown("#### 📊 Probability Distribution")
    
    # Get top 10 predictions
    all_probs = prediction["all_class_probabilities"]
    top_probs = sorted(all_probs, key=lambda x: x["probability"], reverse=True)[:10]
    
    # Create bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=[p["probability"] for p in top_probs],
            y=[f"{p['name'][:30]}..." if len(p['name']) > 30 else p['name'] for p in top_probs],
            orientation='h',
            marker_color=['#1f77b4' if p["class"] == prediction["predicted_class"] else '#94a3b8' 
                         for p in top_probs]
        )
    ])
    
    fig.update_layout(
        title="Top 10 Class Probabilities",
        xaxis_title="Probability",
        yaxis_title="Traffic Sign Class",
        height=400,
        margin=dict(l=200, r=50, t=50, b=50)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed probability table
    with st.expander("View All Class Probabilities"):
        prob_df = {
            "Class ID": [p["class"] for p in all_probs],
            "Class Name": [p["name"] for p in all_probs],
            "Probability": [f"{p['probability']:.4f}" for p in all_probs]
        }
        st.dataframe(prob_df, use_container_width=True)


def display_gradcam_explanation(image: np.ndarray, prediction: dict):
    """Display Grad-CAM explanation for the prediction.
    
    Args:
        image: Original image array.
        prediction: Prediction results.
    """
    st.markdown("### 🔍 Model Explainability (Grad-CAM)")
    
    # Mock Grad-CAM heatmap (replace with actual implementation)
    heatmap = np.random.rand(image.shape[0], image.shape[1])
    
    # Create overlay
    overlay = image.copy().astype(np.float32)
    heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(overlay, 0.6, heatmap_colored, 0.4, 0)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("**Original Image**")
        st.image(image, use_column_width=True, clamp=True)
    
    with col2:
        st.markdown("**Grad-CAM Heatmap**")
        st.image(overlay.astype(np.uint8), use_column_width=True, clamp=True)
    
    st.info("""
    **Grad-CAM Explanation**: The heatmap shows which regions of the image the model 
    focused on when making its prediction. Redder areas indicate higher importance 
    for the classification decision.
    """)


def display_inference_history():
    """Display inference history."""
    st.markdown("### 📜 Inference History")
    
    if not st.session_state.inference_history:
        st.info("No inference history yet. Upload an image to start!")
        return
    
    # Convert history to dataframe
    history_data = []
    for record in st.session_state.inference_history:
        history_data.append({
            "Time": record["timestamp"],
            "Predicted Class": record["prediction"]["predicted_class_name"],
            "Confidence": f"{record['prediction']['confidence']:.2%}",
            "Model": record["model_type"]
        })
    
    st.dataframe(history_data, use_container_width=True)
    
    # Clear history button
    if st.button("Clear History"):
        st.session_state.inference_history = []
        st.rerun()


def run(model_type: str, confidence_threshold: float):
    """Run the inference page.
    
    Args:
        model_type: Selected model type.
        confidence_threshold: Confidence threshold for predictions.
    """
    st.markdown("## 🔍 Traffic Sign Inference")
    
    # Initialize inference engine
    if 'inference_engine' not in st.session_state:
        st.session_state.inference_engine = InferenceEngine(model_type)
    
    inference_engine = st.session_state.inference_engine
    
    # Load model if not already loaded
    if not st.session_state.models_loaded:
        st.warning("⚠️ Please load a model from the sidebar to start inference.")
        return
    
    try:
        # Load model
        inference_engine.load_model()
        
        # Display image upload interface
        image = display_image_upload()
        
        if image is not None:
            st.markdown("---")
            
            # Make prediction
            with st.spinner("Analyzing image..."):
                prediction = inference_engine.predict(image)
            
            # Add to history
            st.session_state.inference_history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "model_type": model_type,
                "prediction": prediction
            })
            
            # Display results
            display_prediction_results(prediction, confidence_threshold)
            
            # Display Grad-CAM explanation
            display_gradcam_explanation(image, prediction)
        
        # Display inference history
        st.markdown("---")
        display_inference_history()
        
    except Exception as e:
        st.error(f"❌ Error during inference: {str(e)}")
        st.session_state.logger.error(f"Inference error: {str(e)}")


# Additional helper functions for the inference page

def display_sample_images():
    """Display sample traffic sign images for testing."""
    st.markdown("### 🖼️ Sample Images")
    
    # This would load actual sample images in a real implementation
    st.info("Sample images will be displayed here for quick testing.")


def display_model_info(model_type: str):
    """Display information about the selected model.
    
    Args:
        model_type: Type of model being used.
    """
    with st.expander("Model Information"):
        if model_type == "Custom CNN":
            st.markdown("""
            **Custom CNN Architecture:**
            - Configurable depth with residual connections
            - Batch normalization and dropout for regularization
            - Trained from scratch on GTSRB dataset
            - Optimized for traffic sign classification
            """)
        else:
            st.markdown("""
            **Transfer Learning (MobileNetV2):**
            - Pre-trained on ImageNet
            - Fine-tuned on traffic sign dataset
            - Efficient architecture for mobile deployment
            - Strong generalization capabilities
            """)


def display_settings_panel():
    """Display inference settings panel."""
    st.markdown("### ⚙️ Inference Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Image Processing**")
        resize_images = st.checkbox("Auto-resize images", value=True)
        normalize_images = st.checkbox("Normalize images", value=True)
    
    with col2:
        st.markdown("**Display Options**")
        show_probabilities = st.checkbox("Show probability chart", value=True)
        show_gradcam = st.checkbox("Show Grad-CAM", value=True)
    
    return {
        "resize_images": resize_images,
        "normalize_images": normalize_images,
        "show_probabilities": show_probabilities,
        "show_gradcam": show_gradcam
    }
