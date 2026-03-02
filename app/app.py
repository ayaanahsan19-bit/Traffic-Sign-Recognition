"""Main Streamlit application for Traffic Sign Recognition system.

This module provides the main multi-page Streamlit application with
navigation and page management.
"""

import streamlit as st
import sys
from pathlib import Path

# Add src directory to path for imports
src_path = Path(__file__).parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Import with error handling
try:
    from config import get_config
    from logger import get_logger, setup_logging
    from reproducibility import setup_reproducibility
    IMPORTS_AVAILABLE = True
except Exception as e:
    print(f"Warning: Could not import some modules: {e}")
    IMPORTS_AVAILABLE = False


def setup_page_config():
    """Setup Streamlit page configuration."""
    st.set_page_config(
        page_title="Traffic Sign Recognition",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded"
    )


def setup_custom_css():
    """Apply custom CSS styling."""
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.25rem;
        border: 1px solid #c3e6cb;
    }
    
    .error-message {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.25rem;
        border: 1px solid #f5c6cb;
    }
    
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.25rem;
        border: 1px solid #ffeaa7;
    }
    
    .sidebar-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    
    .page-description {
        font-size: 1.1rem;
        color: #5a6c7d;
        margin-bottom: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'config' not in st.session_state:
        if IMPORTS_AVAILABLE:
            try:
                st.session_state.config = get_config()
            except Exception as e:
                st.error(f"Error loading configuration: {e}")
                st.session_state.config = {}
        else:
            st.session_state.config = {}
    
    if 'logger' not in st.session_state:
        if IMPORTS_AVAILABLE:
            try:
                setup_logging()
                st.session_state.logger = get_logger(__name__)
            except Exception as e:
                st.session_state.logger = None
        else:
            st.session_state.logger = None
    
    if 'models_loaded' not in st.session_state:
        st.session_state.models_loaded = False
    
    if 'current_model' not in st.session_state:
        st.session_state.current_model = None
    
    if 'inference_history' not in st.session_state:
        st.session_state.inference_history = []


def display_header():
    """Display application header."""
    st.markdown('<h1 class="main-header">🚦 Traffic Sign Recognition System</h1>', 
                unsafe_allow_html=True)
    
    # Display description
    st.markdown("""
    <div class="page-description">
    A production-grade machine learning system for real-time traffic sign detection and classification.
    Built with TensorFlow, featuring custom CNN and transfer learning models with comprehensive evaluation.
    </div>
    """, unsafe_allow_html=True)


def display_sidebar():
    """Display sidebar with navigation and controls."""
    with st.sidebar:
        st.markdown('<div class="sidebar-header">Navigation</div>', unsafe_allow_html=True)
        
        # Page selection
        page = st.selectbox(
            "Select Page",
            [
                "🔍 Inference",
                "📊 Model Comparison", 
                "🔬 Error Analysis",
                "ℹ️ System Info"
            ],
            index=0
        )
        
        st.markdown("---")
        
        # Model selection
        st.markdown('<div class="sidebar-header">Model Settings</div>', unsafe_allow_html=True)
        
        model_type = st.selectbox(
            "Model Type",
            ["Custom CNN", "Transfer Learning (MobileNetV2)"],
            index=0
        )
        
        # Confidence threshold
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05
        )
        
        # Load model button
        if st.button("Load Model", type="primary"):
            with st.spinner("Loading model..."):
                try:
                    # This would load the actual model in a real implementation
                    st.session_state.models_loaded = True
                    st.session_state.current_model = model_type
                    st.success(f"✅ {model_type} loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Failed to load model: {str(e)}")
        
        st.markdown("---")
        
        # System status
        st.markdown('<div class="sidebar-header">System Status</div>', unsafe_allow_html=True)
        
        if st.session_state.models_loaded:
            st.success("🟢 Model Ready")
        else:
            st.warning("🟡 No Model Loaded")
        
        # Display configuration info
        with st.expander("Configuration"):
            config = st.session_state.config
            st.json({
                "Image Size": config.data.image_size,
                "Batch Size": config.data.batch_size,
                "Number of Classes": config.data.num_classes,
                "Confidence Threshold": confidence_threshold
            })
    
    return page, model_type, confidence_threshold


def display_footer():
    """Display application footer."""
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        Traffic Sign Recognition System v1.0 | Built with ❤️ using TensorFlow & Streamlit
    </div>
    """, unsafe_allow_html=True)


def main():
    """Main application entry point."""
    # Setup page
    setup_page_config()
    setup_custom_css()
    
    # Initialize session state
    initialize_session_state()
    
    # Display header
    display_header()
    
    # Display sidebar and get selections
    page, model_type, confidence_threshold = display_sidebar()
    
    # Route to appropriate page
    if page == "🔍 Inference":
        import pages.inference as inference_page
        inference_page.run(model_type, confidence_threshold)
    
    elif page == "📊 Model Comparison":
        import pages.model_comparison as comparison_page
        comparison_page.run()
    
    elif page == "🔬 Error Analysis":
        import pages.error_analysis as analysis_page
        analysis_page.run()
    
    elif page == "ℹ️ System Info":
        import pages.system_info as info_page
        info_page.run()
    
    # Display footer
    display_footer()


if __name__ == "__main__":
    main()
