"""Error Analysis page for Traffic Sign Recognition system.

This module provides comprehensive error analysis including confusion matrix,
misclassification patterns, and per-class performance analysis.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import plotly.figure_factory as ff
from datetime import datetime
import sys
from pathlib import Path
import cv2
from PIL import Image

# Add src directory to path
src_path = Path(__file__).parent.parent.parent / "src"
sys.path.append(str(src_path))

from src.config import get_config
from src.dataset import get_dataset_manager
from src.logger import get_logger


class ErrorAnalyzer:
    """Error analysis utility class."""
    
    def __init__(self):
        """Initialize error analyzer."""
        self.logger = get_logger(__name__)
        self.config = get_config()
        self.dataset_manager = get_dataset_manager()
        
        # Mock data (replace with actual analysis results in real implementation)
        self.generate_mock_data()
    
    def generate_mock_data(self):
        """Generate mock error analysis data."""
        # Mock confusion matrix
        self.confusion_matrix = np.random.randint(50, 200, size=(10, 10))
        np.fill_diagonal(self.confusion_matrix, np.random.randint(800, 1200, size=10))
        
        # Mock misclassification data
        self.misclassifications = []
        class_names = self.dataset_manager.get_class_names()[:10]
        
        for i in range(50):  # 50 misclassified samples
            true_class = np.random.randint(0, 10)
            pred_class = np.random.randint(0, 10)
            while pred_class == true_class:
                pred_class = np.random.randint(0, 10)
            
            self.misclassifications.append({
                "sample_id": i,
                "true_class": true_class,
                "pred_class": pred_class,
                "true_class_name": class_names[true_class],
                "pred_class_name": class_names[pred_class],
                "confidence": np.random.uniform(0.3, 0.9),
                "image_path": f"sample_{i}.png"
            })
        
        # Mock per-class metrics
        self.per_class_metrics = []
        for i, class_name in enumerate(class_names[:10]):
            self.per_class_metrics.append({
                "class_id": i,
                "class_name": class_name,
                "accuracy": np.random.uniform(0.85, 0.98),
                "precision": np.random.uniform(0.80, 0.95),
                "recall": np.random.uniform(0.82, 0.96),
                "f1_score": np.random.uniform(0.81, 0.94),
                "support": np.random.randint(800, 1200)
            })
    
    def get_confusion_matrix_data(self):
        """Get confusion matrix data for visualization."""
        return self.confusion_matrix
    
    def get_misclassification_analysis(self):
        """Get misclassification analysis data."""
        return self.misclassifications
    
    def get_per_class_metrics(self):
        """Get per-class performance metrics."""
        return self.per_class_metrics
    
    def analyze_error_patterns(self):
        """Analyze common error patterns."""
        # Find most common misclassifications
        error_counts = {}
        for misclass in self.misclassifications:
            pair = (misclass["true_class"], misclass["pred_class"])
            error_counts[pair] = error_counts.get(pair, 0) + 1
        
        # Sort by frequency
        common_errors = sorted(error_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        
        return common_errors
    
    def get_class_difficulty_analysis(self):
        """Analyze which classes are most difficult to classify."""
        class_errors = {}
        for misclass in self.misclassifications:
            true_class = misclass["true_class"]
            class_errors[true_class] = class_errors.get(true_class, 0) + 1
        
        # Sort by error count
        difficult_classes = sorted(class_errors.items(), key=lambda x: x[1], reverse=True)
        
        return difficult_classes


def display_confusion_matrix(analyzer: ErrorAnalyzer):
    """Display confusion matrix visualization.
    
    Args:
        analyzer: Error analyzer instance.
    """
    st.markdown("### 🔍 Confusion Matrix Analysis")
    
    cm = analyzer.get_confusion_matrix_data()
    class_names = [f"Class {i}" for i in range(cm.shape[0])]
    
    # Create heatmap
    fig = ff.create_annotated_heatmap(
        z=cm,
        x=class_names,
        y=class_names,
        colorscale='Blues',
        showscale=True,
        reversescale=True
    )
    
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Class",
        yaxis_title="True Class",
        width=800,
        height=800
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Confusion matrix statistics
    st.markdown("#### Confusion Matrix Statistics")
    
    # Calculate metrics
    diagonal_sum = np.trace(cm)
    total_sum = cm.sum()
    overall_accuracy = diagonal_sum / total_sum
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Overall Accuracy", f"{overall_accuracy:.4f}")
    
    with col2:
        st.metric("Correct Predictions", f"{diagonal_sum:,}")
    
    with col3:
        st.metric("Total Predictions", f"{total_sum:,}")
    
    with col4:
        st.metric("Error Rate", f"{1 - overall_accuracy:.4f}")
    
    # Most confused pairs
    st.markdown("#### Most Confused Class Pairs")
    
    # Find off-diagonal maximum values
    confused_pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    "true_class": f"Class {i}",
                    "pred_class": f"Class {j}",
                    "count": cm[i, j]
                })
    
    confused_pairs = sorted(confused_pairs, key=lambda x: x["count"], reverse=True)[:10]
    
    confused_df = pd.DataFrame(confused_pairs)
    st.dataframe(confused_df, use_container_width=True)


def display_misclassification_analysis(analyzer: ErrorAnalyzer):
    """Display misclassification analysis.
    
    Args:
        analyzer: Error analyzer instance.
    """
    st.markdown("### ❌ Misclassification Analysis")
    
    misclassifications = analyzer.get_misclassification_analysis()
    
    # Summary statistics
    st.markdown("#### Misclassification Summary")
    
    misclass_df = pd.DataFrame(misclassifications)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Misclassifications", len(misclassifications))
    
    with col2:
        avg_confidence = misclass_df["confidence"].mean()
        st.metric("Average Confidence", f"{avg_confidence:.3f}")
    
    with col3:
        high_conf_errors = len(misclass_df[misclass_df["confidence"] > 0.8])
        st.metric("High Confidence Errors", high_conf_errors)
    
    with col4:
        low_conf_errors = len(misclass_df[misclass_df["confidence"] < 0.5])
        st.metric("Low Confidence Errors", low_conf_errors)
    
    # Confidence distribution
    st.markdown("#### Confidence Distribution of Errors")
    
    fig_confidence = go.Figure(data=[
        go.Histogram(
            x=misclass_df["confidence"],
            nbinsx=20,
            marker_color='#ff7f0e'
        )
    ])
    
    fig_confidence.update_layout(
        title="Distribution of Confidence Scores for Misclassifications",
        xaxis_title="Confidence Score",
        yaxis_title="Count"
    )
    
    st.plotly_chart(fig_confidence, use_container_width=True)
    
    # Most common misclassifications
    st.markdown("#### Most Common Misclassifications")
    
    error_patterns = analyzer.analyze_error_patterns()
    
    pattern_data = []
    for (true_class, pred_class), count in error_patterns:
        pattern_data.append({
            "True Class": f"Class {true_class}",
            "Predicted Class": f"Class {pred_class}",
            "Count": count
        })
    
    pattern_df = pd.DataFrame(pattern_data)
    st.dataframe(pattern_df, use_container_width=True)
    
    # Visualize error patterns
    st.markdown("#### Error Pattern Visualization")
    
    fig_error_pattern = go.Figure(data=[
        go.Bar(
            x=[f"{row['True Class']} → {row['Predicted Class']}" for _, row in pattern_df.head(10).iterrows()],
            y=pattern_df.head(10)["Count"],
            marker_color='#d62728'
        )
    ])
    
    fig_error_pattern.update_layout(
        title="Top 10 Misclassification Patterns",
        xaxis_title="True → Predicted",
        yaxis_title="Frequency",
        xaxis_tickangle=-45
    )
    
    st.plotly_chart(fig_error_pattern, use_container_width=True)


def display_per_class_analysis(analyzer: ErrorAnalyzer):
    """Display per-class performance analysis.
    
    Args:
        analyzer: Error analyzer instance.
    """
    st.markdown("### 📊 Per-Class Performance Analysis")
    
    per_class_metrics = analyzer.get_per_class_metrics()
    
    # Create metrics dataframe
    metrics_df = pd.DataFrame(per_class_metrics)
    
    # Display metrics table
    st.markdown("#### Per-Class Metrics")
    
    styled_metrics = metrics_df.style.format({
        'accuracy': '{:.4f}',
        'precision': '{:.4f}',
        'recall': '{:.4f}',
        'f1_score': '{:.4f}',
        'support': '{:,}'
    }).background_gradient(cmap='RdYlGn', subset=['accuracy', 'precision', 'recall', 'f1_score'])
    
    st.dataframe(styled_metrics, use_container_width=True)
    
    # Visualize per-class performance
    st.markdown("#### Per-Class Performance Visualization")
    
    # Create subplots for different metrics
    col1, col2 = st.columns(2)
    
    with col1:
        # Accuracy by class
        fig_accuracy = go.Figure(data=[
            go.Bar(
                x=metrics_df["class_name"],
                y=metrics_df["accuracy"],
                marker_color='#1f77b4'
            )
        ])
        
        fig_accuracy.update_layout(
            title="Accuracy by Class",
            xaxis_title="Class",
            yaxis_title="Accuracy",
            yaxis=dict(tickformat='.1%')
        )
        
        st.plotly_chart(fig_accuracy, use_container_width=True)
    
    with col2:
        # F1 Score by class
        fig_f1 = go.Figure(data=[
            go.Bar(
                x=metrics_df["class_name"],
                y=metrics_df["f1_score"],
                marker_color='#2ca02c'
            )
        ])
        
        fig_f1.update_layout(
            title="F1 Score by Class",
            xaxis_title="Class",
            yaxis_title="F1 Score",
            yaxis=dict(tickformat='.1%')
        )
        
        st.plotly_chart(fig_f1, use_container_width=True)
    
    # Class difficulty analysis
    st.markdown("#### Class Difficulty Analysis")
    
    difficult_classes = analyzer.get_class_difficulty_analysis()
    
    difficulty_data = []
    for class_id, error_count in difficult_classes:
        class_metrics = next(m for m in per_class_metrics if m["class_id"] == class_id)
        difficulty_data.append({
            "Class": class_metrics["class_name"],
            "Error Count": error_count,
            "Accuracy": class_metrics["accuracy"],
            "Support": class_metrics["support"]
        })
    
    difficulty_df = pd.DataFrame(difficulty_data)
    
    # Sort by error count
    difficulty_df = difficulty_df.sort_values("Error Count", ascending=False)
    
    st.dataframe(difficulty_df, use_container_width=True)
    
    # Error rate vs support scatter plot
    fig_difficulty = go.Figure(data=[
        go.Scatter(
            x=difficulty_df["Support"],
            y=difficulty_df["Error Count"],
            mode='markers+text',
            marker=dict(
                size=difficulty_df["Accuracy"] * 100,  # Size represents accuracy
                color=difficulty_df["Accuracy"],
                colorscale='RdYlGn_r',
                showscale=True,
                colorbar=dict(title="Accuracy"),
                sizemode='diameter',
                sizeref=2,
                sizemin=4
            ),
            text=[f"Class {i}" for i in range(len(difficulty_df))],
            textposition="top center"
        )
    ])
    
    fig_difficulty.update_layout(
        title="Class Difficulty: Support vs Error Count",
        xaxis_title="Support (Number of Samples)",
        yaxis_title="Error Count"
    )
    
    st.plotly_chart(fig_difficulty, use_container_width=True)
    
    st.info("""
    **Class Difficulty Analysis**: 
    - Larger bubbles represent higher accuracy
    - Color indicates accuracy (green = high, red = low)
    - Position shows relationship between training data size and errors
    """)


def display_error_samples(analyzer: ErrorAnalyzer):
    """Display sample misclassified images.
    
    Args:
        analyzer: Error analyzer instance.
    """
    st.markdown("### 🖼️ Misclassified Sample Analysis")
    
    misclassifications = analyzer.get_misclassification_analysis()
    
    # Filter options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        min_confidence = st.slider("Minimum Confidence", 0.0, 1.0, 0.0, 0.05)
    
    with col2:
        max_confidence = st.slider("Maximum Confidence", 0.0, 1.0, 1.0, 0.05)
    
    with col3:
        true_class_filter = st.selectbox(
            "Filter by True Class",
            ["All"] + [f"Class {i}" for i in range(10)]
        )
    
    # Filter misclassifications
    filtered_misclass = misclassifications.copy()
    
    if true_class_filter != "All":
        class_id = int(true_class_filter.split()[-1])
        filtered_misclass = [m for m in filtered_misclass if m["true_class"] == class_id]
    
    filtered_misclass = [
        m for m in filtered_misclass 
        if min_confidence <= m["confidence"] <= max_confidence
    ]
    
    st.markdown(f"#### Found {len(filtered_misclass)} matching misclassifications")
    
    if filtered_misclass:
        # Display samples in a grid
        samples_per_row = 4
        num_samples = min(len(filtered_misclass), 20)  # Limit to 20 samples
        
        for i in range(0, num_samples, samples_per_row):
            cols = st.columns(samples_per_row)
            
            for j in range(samples_per_row):
                if i + j < num_samples:
                    sample = filtered_misclass[i + j]
                    
                    with cols[j]:
                        # Create mock image (replace with actual image in real implementation)
                        mock_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
                        
                        st.image(mock_image, use_container_width=True)
                        
                        st.markdown(f"""
                        **True**: {sample['true_class_name']}  
                        **Pred**: {sample['pred_class_name']}  
                        **Conf**: {sample['confidence']:.2f}
                        """)
                        
                        if st.button(f"Analyze {sample['sample_id']}", key=f"analyze_{sample['sample_id']}"):
                            st.session_state.selected_sample = sample
    
    # Detailed sample analysis
    if 'selected_sample' in st.session_state:
        st.markdown("#### Detailed Sample Analysis")
        
        sample = st.session_state.selected_sample
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Sample Information**")
            st.json({
                "Sample ID": sample["sample_id"],
                "True Class": sample["true_class_name"],
                "Predicted Class": sample["pred_class_name"],
                "Confidence": f"{sample['confidence']:.3f}",
                "Image Path": sample["image_path"]
            })
        
        with col2:
            st.markdown("**Error Analysis**")
            
            # Find similar misclassifications
            similar_errors = [
                m for m in misclassifications 
                if (m["true_class"] == sample["true_class"] and 
                    m["pred_class"] == sample["pred_class"])
            ]
            
            st.markdown(f"""
            - Similar errors: {len(similar_errors)}
            - Average confidence: {np.mean([m['confidence'] for m in similar_errors]):.3f}
            - Confidence range: {np.min([m['confidence'] for m in similar_errors]):.3f} - {np.max([m['confidence'] for m in similar_errors]):.3f}
            """)
        
        if st.button("Clear Selection"):
            del st.session_state.selected_sample
            st.rerun()


def display_recommendations(analyzer: ErrorAnalyzer):
    """Display improvement recommendations based on error analysis.
    
    Args:
        analyzer: Error analyzer instance.
    """
    st.markdown("### 💡 Improvement Recommendations")
    
    # Analyze common issues and provide recommendations
    difficult_classes = analyzer.get_class_difficulty_analysis()
    error_patterns = analyzer.analyze_error_patterns()
    
    recommendations = []
    
    # Check for systematically confused classes
    if error_patterns:
        top_error = error_patterns[0]
        if top_error[1] > 20:  # If more than 20 errors for same pair
            recommendations.append({
                "priority": "High",
                "issue": f"Systematic confusion between Class {top_error[0][0]} and Class {top_error[0][1]}",
                "recommendation": "Consider data augmentation to better distinguish these classes",
                "action": "Add more diverse training samples for these classes"
            })
    
    # Check for low-confidence errors
    misclassifications = analyzer.get_misclassification_analysis()
    low_conf_errors = [m for m in misclassifications if m["confidence"] < 0.6]
    
    if len(low_conf_errors) > len(misclassifications) * 0.3:
        recommendations.append({
            "priority": "Medium",
            "issue": "High number of low-confidence misclassifications",
            "recommendation": "Model may need better calibration or more training",
            "action": "Implement temperature scaling or gather more training data"
        })
    
    # Check for class imbalance issues
    per_class_metrics = analyzer.get_per_class_metrics()
    low_support_classes = [m for m in per_class_metrics if m["support"] < 900]
    
    if low_support_classes:
        recommendations.append({
            "priority": "Medium",
            "issue": f"Classes with low support: {[c['class_name'] for c in low_support_classes]}",
            "recommendation": "Class imbalance may be affecting performance",
            "action": "Use class weighting or oversampling techniques"
        })
    
    # General recommendations
    recommendations.extend([
        {
            "priority": "Low",
            "issue": "Model performance optimization",
            "recommendation": "Consider ensemble methods or more complex architectures",
            "action": "Experiment with model ensembling or attention mechanisms"
        },
        {
            "priority": "Low",
            "issue": "Data quality improvement",
            "recommendation": "Review and clean training data",
            "action": "Remove mislabeled samples and improve data annotation"
        }
    ])
    
    # Display recommendations
    for i, rec in enumerate(recommendations, 1):
        priority_color = {
            "High": "🔴",
            "Medium": "🟡", 
            "Low": "🟢"
        }
        
        with st.expander(f"{priority_color[rec['priority']]} Recommendation {i}: {rec['issue']}"):
            st.markdown(f"**Issue**: {rec['issue']}")
            st.markdown(f"**Recommendation**: {rec['recommendation']}")
            st.markdown(f"**Suggested Action**: {rec['action']}")
    
    # Export recommendations
    st.markdown("#### Export Analysis")
    
    if st.button("Export Error Analysis Report"):
        report_data = {
            "analysis_timestamp": datetime.now().isoformat(),
            "confusion_matrix": analyzer.get_confusion_matrix_data().tolist(),
            "misclassifications": analyzer.get_misclassification_analysis(),
            "per_class_metrics": analyzer.get_per_class_metrics(),
            "recommendations": recommendations
        }
        
        st.download_button(
            label="Download Analysis Report",
            data=str(report_data),
            file_name="error_analysis_report.txt",
            mime="text/plain"
        )


def run():
    """Run the error analysis page."""
    st.markdown("## 🔬 Error Analysis")
    
    # Initialize error analyzer
    if 'error_analyzer' not in st.session_state:
        st.session_state.error_analyzer = ErrorAnalyzer()
    
    analyzer = st.session_state.error_analyzer
    
    # Display different analysis sections
    display_confusion_matrix(analyzer)
    
    st.markdown("---")
    
    display_misclassification_analysis(analyzer)
    
    st.markdown("---")
    
    display_per_class_analysis(analyzer)
    
    st.markdown("---")
    
    display_error_samples(analyzer)
    
    st.markdown("---")
    
    display_recommendations(analyzer)
