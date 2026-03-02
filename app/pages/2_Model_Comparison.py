"""Model Comparison page for Traffic Sign Recognition system.

This module provides comprehensive model comparison with performance metrics,
benchmarking results, and visual analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import sys
from pathlib import Path
import json

# Add src directory to path
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.append(str(src_path))

from src.config import get_config
from src.experiment_tracking import get_experiment_tracker, ModelRegistry
from src.logger import get_logger


class ModelComparator:
    """Model comparison utility class."""
    
    def __init__(self):
        """Initialize model comparator."""
        self.logger = get_logger(__name__)
        self.config = get_config()
        self.experiment_tracker = get_experiment_tracker("model_comparison")
        self.model_registry = ModelRegistry()
    
    def get_model_comparison_data(self) -> dict:
        """Get model comparison data from experiments and registry.
        
        Returns:
            Dictionary containing comparison data.
        """
        # Get experiment summary
        experiment_summary = self.experiment_tracker.create_experiment_summary()
        
        # Get model registry data
        registered_models = self.model_registry.get_model_versions()
        
        # Mock comparison data (replace with actual data in real implementation)
        comparison_data = {
            "models": {
                "Custom CNN": {
                    "accuracy": 0.9542,
                    "precision": 0.9512,
                    "recall": 0.9498,
                    "f1_score": 0.9505,
                    "inference_time_ms": 2.34,
                    "model_size_mb": 12.5,
                    "parameters": 1450000,
                    "training_time_hours": 2.5,
                    "epochs_to_convergence": 35
                },
                "Transfer Learning (MobileNetV2)": {
                    "accuracy": 0.9687,
                    "precision": 0.9665,
                    "recall": 0.9652,
                    "f1_score": 0.9658,
                    "inference_time_ms": 4.12,
                    "model_size_mb": 14.2,
                    "parameters": 2300000,
                    "training_time_hours": 1.8,
                    "epochs_to_convergence": 15
                },
                "Transfer Learning (EfficientNetB0)": {
                    "accuracy": 0.9723,
                    "precision": 0.9701,
                    "recall": 0.9689,
                    "f1_score": 0.9695,
                    "inference_time_ms": 5.67,
                    "model_size_mb": 20.1,
                    "parameters": 4100000,
                    "training_time_hours": 2.1,
                    "epochs_to_convergence": 18
                }
            }
        }
        
        return comparison_data
    
    def calculate_rankings(self, comparison_data: dict) -> dict:
        """Calculate model rankings based on different criteria.
        
        Args:
            comparison_data: Model comparison data.
            
        Returns:
            Dictionary containing rankings.
        """
        models = comparison_data["models"]
        
        rankings = {}
        
        # Ranking criteria (lower is better for time and size, higher is better for accuracy)
        criteria = {
            "accuracy": (True, "Accuracy"),
            "precision": (True, "Precision"),
            "recall": (True, "Recall"),
            "f1_score": (True, "F1 Score"),
            "inference_time_ms": (False, "Inference Time (ms)"),
            "model_size_mb": (False, "Model Size (MB)"),
            "parameters": (False, "Parameters"),
            "training_time_hours": (False, "Training Time (hours)"),
            "epochs_to_convergence": (False, "Epochs to Convergence")
        }
        
        for metric, (higher_better, label) in criteria.items():
            # Sort models by metric
            sorted_models = sorted(
                models.items(),
                key=lambda x: x[1][metric],
                reverse=higher_better
            )
            
            rankings[metric] = {
                "label": label,
                "ranking": [(model, i+1) for i, (model, _) in enumerate(sorted_models)]
            }
        
        return rankings


def display_performance_comparison(comparison_data: dict):
    """Display performance metrics comparison.
    
    Args:
        comparison_data: Model comparison data.
    """
    st.markdown("### 📊 Performance Metrics Comparison")
    
    models = comparison_data["models"]
    
    # Create metrics dataframe
    metrics_df = pd.DataFrame(models).T
    
    # Display metrics table
    st.markdown("#### Metrics Table")
    
    # Style the dataframe
    styled_df = metrics_df.style.format({
        'accuracy': '{:.4f}',
        'precision': '{:.4f}',
        'recall': '{:.4f}',
        'f1_score': '{:.4f}',
        'inference_time_ms': '{:.2f}',
        'model_size_mb': '{:.1f}',
        'parameters': '{:,}',
        'training_time_hours': '{:.1f}',
        'epochs_to_convergence': '{:.0f}'
    }).background_gradient(cmap='RdYlGn', subset=['accuracy', 'precision', 'recall', 'f1_score'])
    
    st.dataframe(styled_df, use_container_width=True)
    
    # Create comparison charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Accuracy comparison
        fig_accuracy = go.Figure(data=[
            go.Bar(
                x=list(models.keys()),
                y=[models[model]['accuracy'] for model in models],
                marker_color=['#1f77b4', '#ff7f0e', '#2ca02c']
            )
        ])
        
        fig_accuracy.update_layout(
            title="Model Accuracy Comparison",
            xaxis_title="Model",
            yaxis_title="Accuracy",
            yaxis=dict(tickformat='.1%')
        )
        
        st.plotly_chart(fig_accuracy, use_container_width=True)
    
    with col2:
        # Inference time comparison
        fig_speed = go.Figure(data=[
            go.Bar(
                x=list(models.keys()),
                y=[models[model]['inference_time_ms'] for model in models],
                marker_color=['#1f77b4', '#ff7f0e', '#2ca02c']
            )
        ])
        
        fig_speed.update_layout(
            title="Inference Speed Comparison",
            xaxis_title="Model",
            yaxis_title="Inference Time (ms)"
        )
        
        st.plotly_chart(fig_speed, use_container_width=True)
    
    # Radar chart for comprehensive comparison
    st.markdown("#### Comprehensive Performance Radar")
    
    # Normalize metrics for radar chart (0-1 scale)
    radar_metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    fig_radar = go.Figure()
    
    for model_name, model_data in models.items():
        values = [model_data[metric] for metric in radar_metrics]
        
        fig_radar.add_trace(go.Scatterpolar(
            r=values,
            theta=radar_metrics,
            fill='toself',
            name=model_name
        ))
    
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0.9, 1.0]  # Focus on high-performance range
            )
        ),
        title="Performance Radar Chart"
    )
    
    st.plotly_chart(fig_radar, use_container_width=True)


def display_efficiency_analysis(comparison_data: dict):
    """Display efficiency analysis and trade-offs.
    
    Args:
        comparison_data: Model comparison data.
    """
    st.markdown("### ⚡ Efficiency Analysis")
    
    models = comparison_data["models"]
    
    # Efficiency scatter plot
    fig_efficiency = go.Figure()
    
    for model_name, model_data in models.items():
        fig_efficiency.add_trace(go.Scatter(
            x=[model_data['model_size_mb']],
            y=[model_data['accuracy']],
            mode='markers+text',
            marker=dict(
                size=model_data['inference_time_ms'] / 2,  # Size represents inference time
                color=model_data['accuracy'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Accuracy"),
                sizemode='diameter',
                sizeref=2,
                sizemin=4
            ),
            text=[model_name],
            textposition="top center",
            name=model_name
        ))
    
    fig_efficiency.update_layout(
        title="Model Efficiency: Size vs Accuracy",
        xaxis_title="Model Size (MB)",
        yaxis_title="Accuracy",
        yaxis=dict(tickformat='.1%')
    )
    
    st.plotly_chart(fig_efficiency, use_container_width=True)
    
    # Efficiency metrics table
    st.markdown("#### Efficiency Metrics")
    
    efficiency_data = []
    for model_name, model_data in models.items():
        efficiency_data.append({
            "Model": model_name,
            "Accuracy per MB": model_data['accuracy'] / model_data['model_size_mb'],
            "Accuracy per Parameter": model_data['accuracy'] / model_data['parameters'] * 1000000,
            "Images per Second": 1000 / model_data['inference_time_ms'],
            "Training Efficiency": model_data['accuracy'] / model_data['training_time_hours']
        })
    
    efficiency_df = pd.DataFrame(efficiency_data)
    
    styled_efficiency = efficiency_df.style.format({
        "Accuracy per MB": '{:.4f}',
        "Accuracy per Parameter": '{:.6f}',
        "Images per Second": '{:.1f}',
        "Training Efficiency": '{:.4f}'
    }).background_gradient(cmap='RdYlGn')
    
    st.dataframe(styled_efficiency, use_container_width=True)
    
    st.info("""
    **Efficiency Metrics Explained:**
    - **Accuracy per MB**: How much accuracy you get per model size
    - **Accuracy per Parameter**: Parameter efficiency
    - **Images per Second**: Real-time processing capability
    - **Training Efficiency**: Accuracy gained per training hour
    """)


def display_rankings_analysis(rankings: dict):
    """Display model rankings analysis.
    
    Args:
        rankings: Model rankings data.
    """
    st.markdown("### 🏆 Model Rankings")
    
    # Create ranking summary
    ranking_summary = {}
    
    for model in ["Custom CNN", "Transfer Learning (MobileNetV2)", "Transfer Learning (EfficientNetB0)"]:
        total_score = 0
        metric_scores = {}
        
        for metric, data in rankings.items():
            for model_name, rank in data["ranking"]:
                if model_name == model:
                    metric_scores[metric] = rank
                    # Lower rank is better, so we invert for scoring
                    total_score += (4 - rank)  # 3 models, so ranks are 1, 2, 3
                    break
        
        ranking_summary[model] = {
            "total_score": total_score,
            "metric_scores": metric_scores
        }
    
    # Sort by total score
    sorted_models = sorted(ranking_summary.items(), key=lambda x: x[1]["total_score"], reverse=True)
    
    # Display overall ranking
    st.markdown("#### Overall Ranking")
    
    for i, (model, scores) in enumerate(sorted_models, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
        st.markdown(f"**{medal} {i}. {model}** - Score: {scores['total_score']}")
    
    # Detailed rankings by category
    col1, col2, col3 = st.columns(3)
    
    categories = {
        "Performance": ["accuracy", "precision", "recall", "f1_score"],
        "Efficiency": ["inference_time_ms", "model_size_mb", "parameters"],
        "Training": ["training_time_hours", "epochs_to_convergence"]
    }
    
    for i, (category, metrics) in enumerate(categories.items()):
        with [col1, col2, col3][i]:
            st.markdown(f"#### {category}")
            
            for metric in metrics:
                if metric in rankings:
                    data = rankings[metric]
                    best_model = data["ranking"][0][0]  # Top-ranked model
                    
                    st.markdown(f"**{data['label']}**: {best_model}")
    
    # Detailed ranking table
    st.markdown("#### Detailed Rankings Table")
    
    ranking_table = []
    for metric, data in rankings.items():
        row = {"Metric": data["label"]}
        for rank, (model, _) in enumerate(data["ranking"], 1):
            row[model] = f"#{rank}"
        ranking_table.append(row)
    
    ranking_df = pd.DataFrame(ranking_table)
    st.dataframe(ranking_df, use_container_width=True)


def display_recommendations(comparison_data: dict, rankings: dict):
    """Display model recommendations based on use cases.
    
    Args:
        comparison_data: Model comparison data.
        rankings: Model rankings data.
    """
    st.markdown("### 💡 Model Recommendations")
    
    # Define use cases and recommendations
    use_cases = {
        "Real-time Deployment": {
            "description": "Low-latency applications like autonomous vehicles",
            "best_model": "Custom CNN",
            "reasoning": "Fastest inference time with good accuracy",
            "key_metrics": ["inference_time_ms", "accuracy"]
        },
        "Highest Accuracy": {
            "description": "Applications where accuracy is paramount",
            "best_model": "Transfer Learning (EfficientNetB0)",
            "reasoning": "Best overall performance metrics",
            "key_metrics": ["accuracy", "precision", "recall"]
        },
        "Mobile Deployment": {
            "description": "Resource-constrained environments",
            "best_model": "Custom CNN",
            "reasoning": "Smallest model size with good performance",
            "key_metrics": ["model_size_mb", "parameters", "inference_time_ms"]
        },
        "Quick Training": {
            "description": "Rapid prototyping and development",
            "best_model": "Transfer Learning (MobileNetV2)",
            "reasoning": "Fastest convergence with good accuracy",
            "key_metrics": ["training_time_hours", "epochs_to_convergence"]
        }
    }
    
    for use_case, info in use_cases.items():
        with st.expander(f"🎯 {use_case}"):
            st.markdown(f"**Description**: {info['description']}")
            st.markdown(f"**Recommended Model**: **{info['best_model']}**")
            st.markdown(f"**Reasoning**: {info['reasoning']}")
            
            # Show supporting metrics
            model_data = comparison_data["models"][info['best_model']]
            metrics_text = ", ".join([
                f"{metric.replace('_', ' ').title()}: {model_data[metric]:.4f}" 
                if isinstance(model_data[metric], float) else f"{metric.replace('_', ' ').title()}: {model_data[metric]}"
                for metric in info['key_metrics']
            ])
            st.markdown(f"**Key Metrics**: {metrics_text}")
    
    # Trade-off analysis
    st.markdown("#### 📈 Trade-off Analysis")
    
    fig_tradeoff = go.Figure()
    
    models = comparison_data["models"]
    
    # Create trade-off curves
    for model_name, model_data in models.items():
        fig_tradeoff.add_trace(go.Scatter(
            x=[model_data['inference_time_ms']],
            y=[model_data['accuracy']],
            mode='markers+text',
            marker=dict(size=15),
            text=[model_name],
            textposition="top center",
            name=model_name
        ))
    
    # Add Pareto frontier annotation
    fig_tradeoff.add_annotation(
        x=3,
        y=0.97,
        text="Pareto Frontier",
        showarrow=True,
        arrowhead=2
    )
    
    fig_tradeoff.update_layout(
        title="Accuracy vs Speed Trade-off",
        xaxis_title="Inference Time (ms) - Lower is Better",
        yaxis_title="Accuracy - Higher is Better",
        yaxis=dict(tickformat='.1%')
    )
    
    st.plotly_chart(fig_tradeoff, use_container_width=True)
    
    st.info("""
    **Trade-off Analysis**: The Pareto frontier represents the optimal balance between 
    accuracy and speed. Models on this frontier offer the best accuracy for their 
    respective inference times.
    """)


def run():
    """Run the model comparison page."""
    st.markdown("## 📊 Model Comparison")
    
    # Initialize model comparator
    if 'model_comparator' not in st.session_state:
        st.session_state.model_comparator = ModelComparator()
    
    comparator = st.session_state.model_comparator
    
    # Get comparison data
    comparison_data = comparator.get_model_comparison_data()
    rankings = comparator.calculate_rankings(comparison_data)
    
    # Display different analysis sections
    display_performance_comparison(comparison_data)
    
    st.markdown("---")
    
    display_efficiency_analysis(comparison_data)
    
    st.markdown("---")
    
    display_rankings_analysis(rankings)
    
    st.markdown("---")
    
    display_recommendations(comparison_data, rankings)
    
    # Export functionality
    st.markdown("### 📤 Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Export Comparison as JSON"):
            export_data = {
                "comparison_data": comparison_data,
                "rankings": rankings,
                "export_timestamp": datetime.now().isoformat()
            }
            
            st.download_button(
                label="Download JSON",
                data=json.dumps(export_data, indent=2),
                file_name="model_comparison.json",
                mime="application/json"
            )
    
    with col2:
        if st.button("Export as CSV"):
            # Create CSV from comparison data
            models_df = pd.DataFrame(comparison_data["models"]).T
            
            csv = models_df.to_csv(index=True)
            
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name="model_comparison.csv",
                mime="text/csv"
            )
