"""System Info page for Traffic Sign Recognition system.

This module provides comprehensive system information including model metadata,
dataset statistics, environment details, and version information.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import sys
from pathlib import Path
from datetime import datetime
import platform
import psutil

# Add src directory to path
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.append(str(src_path))

from src.config import get_config
from src.dataset import get_dataset_manager
from src.experiment_tracking import get_experiment_tracker, ModelRegistry
from src.logger import get_logger
from src.reproducibility import get_reproducibility_manager


class SystemInfoProvider:
    """System information provider class."""
    
    def __init__(self):
        """Initialize system info provider."""
        self.logger = get_logger(__name__)
        self.config = get_config()
        
        # Initialize components
        self.dataset_manager = get_dataset_manager()
        self.experiment_tracker = get_experiment_tracker("system_info")
        self.model_registry = ModelRegistry()
        self.reproducibility_manager = get_reproducibility_manager()
    
    def get_system_info(self):
        """Get comprehensive system information."""
        return {
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "python_version": platform.python_version()
            },
            "hardware": {
                "cpu_count": psutil.cpu_count(),
                "cpu_count_logical": psutil.cpu_count(logical=True),
                "memory_total": f"{psutil.virtual_memory().total / (1024**3):.2f} GB",
                "memory_available": f"{psutil.virtual_memory().available / (1024**3):.2f} GB",
                "memory_percent": f"{psutil.virtual_memory().percent:.1f}%"
            },
            "disk": {
                "disk_total": f"{psutil.disk_usage('/').total / (1024**3):.2f} GB",
                "disk_used": f"{psutil.disk_usage('/').used / (1024**3):.2f} GB",
                "disk_free": f"{psutil.disk_usage('/').free / (1024**3):.2f} GB",
                "disk_percent": f"{psutil.disk_usage('/').percent:.1f}%"
            }
        }
    
    def get_environment_info(self):
        """Get environment and package information."""
        try:
            import tensorflow as tf
            import cv2
            import streamlit as st
            import mlflow
            import sklearn
            import matplotlib
            import seaborn
            
            return {
                "packages": {
                    "tensorflow": tf.__version__,
                    "opencv-python": cv2.__version__,
                    "streamlit": st.__version__,
                    "mlflow": mlflow.__version__,
                    "scikit-learn": sklearn.__version__,
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "matplotlib": matplotlib.__version__,
                    "seaborn": seaborn.__version__
                },
                "gpu_info": self._get_gpu_info(tf)
            }
        except ImportError as e:
            self.logger.warning(f"Could not import some packages: {e}")
            return {"error": str(e)}
    
    def _get_gpu_info(self, tf):
        """Get GPU information."""
        gpu_info = []
        
        try:
            gpus = tf.config.list_physical_devices('GPU')
            
            if gpus:
                for i, gpu in enumerate(gpus):
                    gpu_info.append({
                        "id": i,
                        "name": gpu.name,
                        "type": "GPU"
                    })
            else:
                gpu_info.append({"message": "No GPU devices available"})
                
        except Exception as e:
            gpu_info.append({"error": str(e)})
        
        return gpu_info
    
    def get_model_info(self):
        """Get model registry information."""
        try:
            registered_models = self.model_registry.get_model_versions()
            best_model = self.model_registry.get_best_model()
            
            return {
                "total_models": len(registered_models),
                "latest_model": registered_models[0] if registered_models else None,
                "best_model": best_model,
                "models": registered_models[:5]  # Show last 5 models
            }
        except Exception as e:
            return {"error": str(e)}
    
    def get_dataset_info(self):
        """Get dataset information."""
        try:
            dataset_info = self.dataset_manager.get_dataset_info()
            dataset_quality = self.dataset_manager.analyze_dataset_quality()
            
            return {
                "basic_info": dataset_info,
                "quality_analysis": dataset_quality
            }
        except Exception as e:
            return {"error": str(e)}
    
    def get_experiment_info(self):
        """Get experiment tracking information."""
        try:
            experiment_summary = self.experiment_tracker.create_experiment_summary()
            
            return experiment_summary
        except Exception as e:
            return {"error": str(e)}
    
    def get_reproducibility_info(self):
        """Get reproducibility configuration."""
        try:
            repro_info = self.reproducibility_manager.get_reproducibility_info()
            
            return repro_info
        except Exception as e:
            return {"error": str(e)}


def display_system_overview():
    """Display system overview information."""
    st.markdown("### 🖥️ System Overview")
    
    if 'system_info_provider' not in st.session_state:
        st.session_state.system_info_provider = SystemInfoProvider()
    
    provider = st.session_state.system_info_provider
    system_info = provider.get_system_info()
    
    # System information cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Platform Information**")
        st.json({
            "System": system_info["platform"]["system"],
            "Python Version": system_info["platform"]["python_version"],
            "Processor": system_info["platform"]["processor"]
        })
    
    with col2:
        st.markdown("**Hardware Information**")
        st.json({
            "CPU Cores": system_info["hardware"]["cpu_count"],
            "Memory Total": system_info["hardware"]["memory_total"],
            "Memory Available": system_info["hardware"]["memory_available"]
        })
    
    with col3:
        st.markdown("**Disk Information**")
        st.json({
            "Total Space": system_info["disk"]["disk_total"],
            "Free Space": system_info["disk"]["disk_free"],
            "Usage": system_info["disk"]["disk_percent"]
        })
    
    # Detailed system information
    with st.expander("📋 Detailed System Information"):
        st.json(system_info)


def display_environment_details():
    """Display environment and package details."""
    st.markdown("### 🐍 Environment Details")
    
    provider = st.session_state.system_info_provider
    env_info = provider.get_environment_info()
    
    if "error" in env_info:
        st.error(f"Error getting environment info: {env_info['error']}")
        return
    
    # Package versions
    st.markdown("#### Package Versions")
    
    packages_df = pd.DataFrame(list(env_info["packages"].items()), 
                             columns=["Package", "Version"])
    
    st.dataframe(packages_df, use_container_width=True)
    
    # GPU information
    st.markdown("#### GPU Information")
    
    gpu_info = env_info["gpu_info"]
    
    if gpu_info and gpu_info[0].get("message"):
        st.info("🟡 No GPU devices available - using CPU only")
    elif gpu_info and gpu_info[0].get("error"):
        st.error(f"❌ Error getting GPU info: {gpu_info[0]['error']}")
    else:
        for gpu in gpu_info:
            st.success(f"✅ GPU Available: {gpu['name']}")
    
    # Environment variables
    st.markdown("#### Environment Configuration")
    
    config = get_config()
    
    env_config = {
        "Random Seed": config.system.random_seed,
        "Deterministic Operations": config.system.deterministic_ops,
        "Data Path": config.data.raw_path,
        "Image Size": config.data.image_size,
        "Batch Size": config.data.batch_size,
        "Number of Classes": config.data.num_classes
    }
    
    st.json(env_config)


def display_model_metadata():
    """Display model metadata and registry information."""
    st.markdown("### 🤖 Model Metadata")
    
    provider = st.session_state.system_info_provider
    model_info = provider.get_model_info()
    
    if "error" in model_info:
        st.error(f"Error getting model info: {model_info['error']}")
        return
    
    # Model registry overview
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Models", model_info["total_models"])
    
    with col2:
        if model_info["best_model"]:
            best_accuracy = model_info["best_model"]["performance_metrics"].get("accuracy", "N/A")
            st.metric("Best Model Accuracy", f"{best_accuracy:.4f}" if isinstance(best_accuracy, float) else best_accuracy)
    
    with col3:
        if model_info["latest_model"]:
            latest_date = model_info["latest_model"]["registered_at"].split("T")[0]
            st.metric("Latest Model", latest_date)
    
    # Recent models
    if model_info["models"]:
        st.markdown("#### Recent Models")
        
        models_data = []
        for model in model_info["models"]:
            models_data.append({
                "Version": model["version"],
                "Name": model["model_name"],
                "Registered": model["registered_at"].split("T")[0],
                "Accuracy": f"{model['performance_metrics'].get('accuracy', 'N/A'):.4f}" if model['performance_metrics'].get('accuracy') else "N/A",
                "Parameters": f"{model['model_info'].get('total_parameters', 'N/A'):,}" if model['model_info'].get('total_parameters') else "N/A"
            })
        
        models_df = pd.DataFrame(models_data)
        st.dataframe(models_df, use_container_width=True)
    else:
        st.info("No models registered yet.")


def display_dataset_statistics():
    """Display dataset statistics and quality metrics."""
    st.markdown("### 📊 Dataset Statistics")
    
    provider = st.session_state.system_info_provider
    dataset_info = provider.get_dataset_info()
    
    if "error" in dataset_info:
        st.error(f"Error getting dataset info: {dataset_info['error']}")
        return
    
    # Basic dataset information
    basic_info = dataset_info["basic_info"]
    
    if "splits" in basic_info:
        st.markdown("#### Dataset Splits")
        
        splits_data = []
        for split_name, split_info in basic_info["splits"].items():
            splits_data.append({
                "Split": split_name.capitalize(),
                "Total Samples": split_info.get("total_samples", "N/A"),
                "Unique Classes": split_info.get("unique_classes", "N/A"),
                "Class Range": f"{split_info.get('class_range', ['N/A', 'N/A'])[0]}-{split_info.get('class_range', ['N/A', 'N/A'])[1]}"
            })
        
        splits_df = pd.DataFrame(splits_data)
        st.dataframe(splits_df, use_container_width=True)
    
    # Quality analysis
    quality_info = dataset_info["quality_analysis"]
    
    if quality_info:
        st.markdown("#### Data Quality Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if "image_quality" in quality_info:
                img_quality = quality_info["image_quality"]
                st.markdown("**Image Quality**")
                st.json({
                    "Sample Size": img_quality.get("sample_size", "N/A"),
                    "Corrupt Images": img_quality.get("corrupt_images", "N/A"),
                    "Corrupt Rate": f"{img_quality.get('corrupt_rate', 0):.4f}",
                    "Avg Height": f"{img_quality.get('avg_height', 'N/A'):.1f}",
                    "Avg Width": f"{img_quality.get('avg_width', 'N/A'):.1f}"
                })
        
        with col2:
            if "class_balance" in quality_info:
                class_balance = quality_info["class_balance"]
                st.markdown("**Class Balance**")
                st.json({
                    "Total Classes": class_balance.get("total_classes", "N/A"),
                    "Missing Classes": class_balance.get("missing_classes", []),
                    "Min Samples": class_balance.get("min_samples", "N/A"),
                    "Max Samples": class_balance.get("max_samples", "N/A"),
                    "Imbalance Ratio": f"{class_balance.get('imbalance_ratio', 0):.2f}"
                })
    
    # Data consistency
    if "data_consistency" in quality_info:
        st.markdown("#### Data Consistency")
        
        consistency = quality_info["data_consistency"]
        st.json({
            "CSV Entries": consistency.get("csv_entries", "N/A"),
            "Actual Files": consistency.get("actual_files", "N/A"),
            "Missing Files": consistency.get("missing_files", "N/A"),
            "Duplicate Filenames": consistency.get("duplicate_filenames", "N/A")
        })


def display_experiment_tracking():
    """Display experiment tracking information."""
    st.markdown("### 🧪 Experiment Tracking")
    
    provider = st.session_state.system_info_provider
    experiment_info = provider.get_experiment_info()
    
    if "error" in experiment_info:
        st.error(f"Error getting experiment info: {experiment_info['error']}")
        return
    
    # Experiment overview
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Runs", experiment_info["total_runs"])
    
    with col2:
        if experiment_info["creation_time"]:
            creation_date = experiment_info["creation_time"].split("T")[0]
            st.metric("Created", creation_date)
    
    with col3:
        if experiment_info["last_updated"]:
            updated_date = experiment_info["last_updated"].split("T")[0]
            st.metric("Last Updated", updated_date)
    
    # Recent runs
    if experiment_info["runs"]:
        st.markdown("#### Recent Experiment Runs")
        
        runs_data = []
        for run in experiment_info["runs"][:10]:  # Show last 10 runs
            runs_data.append({
                "Run ID": run["run_id"][:8] + "...",
                "Name": run["name"],
                "Status": run["status"],
                "Start Time": run["start_time"].split("T")[0] if run["start_time"] else "N/A",
                "Accuracy": f"{run['metrics'].get('accuracy', 'N/A'):.4f}" if run["metrics"].get("accuracy") else "N/A"
            })
        
        runs_df = pd.DataFrame(runs_data)
        st.dataframe(runs_df, use_container_width=True)
    else:
        st.info("No experiment runs found.")


def display_reproducibility_info():
    """Display reproducibility configuration."""
    st.markdown("### 🔄 Reproducibility Configuration")
    
    provider = st.session_state.system_info_provider
    repro_info = provider.get_reproducibility_info()
    
    if "error" in repro_info:
        st.error(f"Error getting reproducibility info: {repro_info['error']}")
        return
    
    # Reproducibility settings
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Random Seed Configuration**")
        st.json({
            "Seed": repro_info["seed"],
            "Deterministic Operations": repro_info["deterministic_ops"],
            "Python Hash Seed": repro_info["python_hash_seed"],
            "TF Deterministic Ops": repro_info["tf_deterministic_ops"]
        })
    
    with col2:
        st.markdown("**Environment Information**")
        st.json({
            "TensorFlow Version": repro_info["tf_version"],
            "NumPy Version": repro_info["numpy_version"],
            "GPU Available": repro_info["gpu_available"],
            "Platform": repro_info["environment_info"]["platform"]
        })
    
    # Validation status
    st.markdown("#### Reproducibility Validation")
    
    if st.button("Validate Reproducibility"):
        with st.spinner("Validating reproducibility settings..."):
            try:
                from src.reproducibility import validate_reproducibility
                is_valid = validate_reproducibility()
                
                if is_valid:
                    st.success("✅ Reproducibility settings are properly configured")
                else:
                    st.warning("⚠️ Some reproducibility settings may need attention")
                    
            except Exception as e:
                st.error(f"❌ Error validating reproducibility: {str(e)}")


def display_system_logs():
    """Display recent system logs."""
    st.markdown("### 📋 System Logs")
    
    # Log level filter
    log_level = st.selectbox("Filter by Log Level", ["ALL", "INFO", "WARNING", "ERROR"])
    
    # Number of lines to display
    num_lines = st.slider("Number of Lines", 10, 100, 50)
    
    # Mock log data (replace with actual log reading in real implementation)
    mock_logs = [
        {"timestamp": "2024-01-15 10:30:15", "level": "INFO", "message": "System initialized successfully"},
        {"timestamp": "2024-01-15 10:30:16", "level": "INFO", "message": "Configuration loaded from configs/config.yaml"},
        {"timestamp": "2024-01-15 10:30:17", "level": "INFO", "message": "Dataset manager initialized"},
        {"timestamp": "2024-01-15 10:30:18", "level": "WARNING", "message": "No GPU devices available, using CPU"},
        {"timestamp": "2024-01-15 10:30:19", "level": "INFO", "message": "Model registry initialized"},
        {"timestamp": "2024-01-15 10:30:20", "level": "INFO", "message": "Experiment tracking initialized"},
        {"timestamp": "2024-01-15 10:30:21", "level": "ERROR", "message": "Failed to load model: Model file not found"},
        {"timestamp": "2024-01-15 10:30:22", "level": "INFO", "message": "System ready for operation"},
    ]
    
    # Filter logs
    if log_level != "ALL":
        filtered_logs = [log for log in mock_logs if log["level"] == log_level]
    else:
        filtered_logs = mock_logs
    
    # Display logs
    logs_df = pd.DataFrame(filtered_logs[:num_lines])
    
    if not logs_df.empty:
        # Color code by level
        def color_logs(val):
            if val == "ERROR":
                return "background-color: #ffcccc"
            elif val == "WARNING":
                return "background-color: #fff3cd"
            elif val == "INFO":
                return "background-color: #d4edda"
            return ""
        
        styled_logs = logs_df.style.applymap(color_logs, subset=["level"])
        st.dataframe(styled_logs, use_container_width=True)
    else:
        st.info("No logs found for the selected filter.")


def display_export_options():
    """Display system information export options."""
    st.markdown("### 📤 Export System Information")
    
    provider = st.session_state.system_info_provider
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Export Full System Info"):
            full_info = {
                "timestamp": datetime.now().isoformat(),
                "system": provider.get_system_info(),
                "environment": provider.get_environment_info(),
                "models": provider.get_model_info(),
                "dataset": provider.get_dataset_info(),
                "experiments": provider.get_experiment_info(),
                "reproducibility": provider.get_reproducibility_info()
            }
            
            st.download_button(
                label="Download JSON",
                data=json.dumps(full_info, indent=2, default=str),
                file_name="system_info.json",
                mime="application/json"
            )
    
    with col2:
        if st.button("Export Configuration"):
            config = get_config()
            config_dict = {
                "system": config.system.__dict__,
                "data": config.data.__dict__,
                "training": config.training.__dict__,
                "logging": config.logging.__dict__
            }
            
            st.download_button(
                label="Download Config",
                data=json.dumps(config_dict, indent=2, default=str),
                file_name="system_config.json",
                mime="application/json"
            )
    
    with col3:
        if st.button("Generate Report"):
            # Generate a comprehensive report
            report = generate_system_report(provider)
            
            st.download_button(
                label="Download Report",
                data=report,
                file_name="system_report.txt",
                mime="text/plain"
            )


def generate_system_report(provider):
    """Generate a comprehensive system report.
    
    Args:
        provider: System info provider instance.
        
    Returns:
        Formatted report string.
    """
    report = []
    report.append("=" * 60)
    report.append("TRAFFIC SIGN RECOGNITION SYSTEM REPORT")
    report.append("=" * 60)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # System information
    system_info = provider.get_system_info()
    report.append("SYSTEM INFORMATION")
    report.append("-" * 20)
    report.append(f"Platform: {system_info['platform']['system']} {system_info['platform']['release']}")
    report.append(f"Python: {system_info['platform']['python_version']}")
    report.append(f"CPU Cores: {system_info['hardware']['cpu_count']}")
    report.append(f"Memory: {system_info['hardware']['memory_total']}")
    report.append("")
    
    # Model information
    model_info = provider.get_model_info()
    if "error" not in model_info:
        report.append("MODEL INFORMATION")
        report.append("-" * 20)
        report.append(f"Total Models: {model_info['total_models']}")
        if model_info['best_model']:
            report.append(f"Best Model: {model_info['best_model']['version']}")
            report.append(f"Best Accuracy: {model_info['best_model']['performance_metrics'].get('accuracy', 'N/A')}")
        report.append("")
    
    # Dataset information
    dataset_info = provider.get_dataset_info()
    if "error" not in dataset_info and "splits" in dataset_info["basic_info"]:
        report.append("DATASET INFORMATION")
        report.append("-" * 20)
        for split_name, split_info in dataset_info["basic_info"]["splits"].items():
            report.append(f"{split_name.capitalize()}: {split_info.get('total_samples', 'N/A')} samples")
        report.append("")
    
    report.append("=" * 60)
    report.append("END OF REPORT")
    report.append("=" * 60)
    
    return "\n".join(report)


def run():
    """Run the system info page."""
    st.markdown("## ℹ️ System Information")
    
    # Display all information sections
    display_system_overview()
    
    st.markdown("---")
    
    display_environment_details()
    
    st.markdown("---")
    
    display_model_metadata()
    
    st.markdown("---")
    
    display_dataset_statistics()
    
    st.markdown("---")
    
    display_experiment_tracking()
    
    st.markdown("---")
    
    display_reproducibility_info()
    
    st.markdown("---")
    
    display_system_logs()
    
    st.markdown("---")
    
    display_export_options()
