"""
Streamlit Dashboard for Workplace Safety Compliance Monitoring
Interactive web interface for safety managers
"""

import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys
import time
from datetime import datetime
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.hybrid_model import HybridSafetyModel
from src.models.ppe_detector import PPEDetector
from src.utils.metrics import MetricsCalculator, PerformanceMonitor
from loguru import logger


# Page configuration
st.set_page_config(
    page_title="Workplace Safety Monitor",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .compliant-status {
        color: #28a745;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .non-compliant-status {
        color: #dc3545;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .alert-box {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .alert-critical {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
    }
    .alert-warning {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
    }
    .alert-success {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the hybrid safety model (cached)"""
    try:
        model = HybridSafetyModel()
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        st.error(f"Failed to load model: {str(e)}")
        return None


def initialize_session_state():
    """Initialize session state variables"""
    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []
    if 'performance_monitor' not in st.session_state:
        st.session_state.performance_monitor = PerformanceMonitor()
    if 'alert_threshold' not in st.session_state:
        st.session_state.alert_threshold = 0.7


def process_image(model, image):
    """Process uploaded image and return results"""
    # Convert PIL image to numpy array
    img_array = np.array(image)

    # Convert RGB to BGR for OpenCV if needed
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img_array

    # Run prediction
    result = model.predict(img_bgr, return_detailed=True)

    # Log to performance monitor
    st.session_state.performance_monitor.log_prediction(result)

    # Add to history
    prediction_entry = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'is_compliant': result['hybrid_prediction']['is_compliant'],
        'confidence': result['hybrid_prediction']['confidence'],
        'method': result['hybrid_prediction']['method'],
        'inference_time': result['inference_time']
    }
    st.session_state.predictions_history.append(prediction_entry)

    return result, img_array


def render_detection_visualization(image, detection_result):
    """Render detection visualization on image"""
    vis_image = image.copy()

    for detection in detection_result['detections']:
        bbox = detection['bbox']
        x1, y1, x2, y2 = map(int, bbox)
        class_name = detection['class_name']
        confidence = detection['confidence']

        # Color based on class
        if class_name.lower() in ['helmet', 'vest', 'goggles', 'gloves', 'boots']:
            color = (0, 255, 0)
        elif class_name.lower() == 'person':
            color = (255, 255, 0)
        else:
            color = (128, 128, 128)

        # Draw rectangle
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        cv2.putText(vis_image, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return vis_image


def main():
    """Main dashboard application"""

    # Initialize
    initialize_session_state()

    # Header
    st.markdown('<div class="main-header">🦺 Workplace Safety Compliance Monitor</div>',
               unsafe_allow_html=True)
    st.markdown("---")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        # Model selection
        st.subheader("Model Configuration")
        ensemble_method = st.selectbox(
            "Ensemble Method",
            ["weighted_average", "voting", "stacking"],
            help="Method for combining vision and ML predictions"
        )

        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
            help="Minimum confidence for compliance classification"
        )
        st.session_state.alert_threshold = confidence_threshold

        st.markdown("---")

        # Alert settings
        st.subheader("Alert Settings")
        enable_alerts = st.checkbox("Enable Alerts", value=True)
        alert_sound = st.checkbox("Alert Sound", value=False)

        st.markdown("---")

        # Performance stats
        st.subheader("📊 Session Statistics")
        stats = st.session_state.performance_monitor.get_statistics()
        if stats:
            st.metric("Total Predictions", stats['total_predictions'])
            st.metric("Avg. Inference Time", f"{stats['avg_inference_time']:.3f}s")
            st.metric("Avg. Confidence", f"{stats['avg_confidence']:.3f}")

        # Clear history button
        if st.button("Clear History"):
            st.session_state.predictions_history = []
            st.session_state.performance_monitor.reset()
            st.rerun()

    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Live Monitoring",
        "📈 Analytics",
        "📋 Compliance History",
        "ℹ️ System Info"
    ])

    # Load model
    model = load_model()
    if model is None:
        st.error("Failed to load model. Please check configuration.")
        return

    # TAB 1: Live Monitoring
    with tab1:
        st.header("Live Safety Compliance Monitoring")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Upload Image for Analysis")
            uploaded_file = st.file_uploader(
                "Choose an image...",
                type=['jpg', 'jpeg', 'png'],
                help="Upload a workplace image for safety compliance check"
            )

            if uploaded_file is not None:
                # Load and display image
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_container_width=True)

                # Process button
                if st.button("🔍 Analyze Safety Compliance", type="primary"):
                    with st.spinner("Analyzing image..."):
                        result, img_array = process_image(model, image)

                    # Display results
                    st.markdown("---")
                    st.subheader("Analysis Results")

                    # Compliance status
                    hybrid_pred = result['hybrid_prediction']
                    is_compliant = hybrid_pred['is_compliant']
                    confidence = hybrid_pred['confidence']

                    if is_compliant:
                        st.markdown(
                            f'<div class="alert-box alert-success">'
                            f'<span class="compliant-status">✅ COMPLIANT</span><br>'
                            f'Confidence: {confidence:.2%}'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f'<div class="alert-box alert-critical">'
                            f'<span class="non-compliant-status">⚠️ NON-COMPLIANT</span><br>'
                            f'Confidence: {confidence:.2%}'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                    # Detailed results in columns
                    col_a, col_b, col_c = st.columns(3)

                    with col_a:
                        st.metric(
                            "Inference Time",
                            f"{result['inference_time']:.3f}s"
                        )

                    with col_b:
                        st.metric(
                            "Detection Count",
                            result['vision_result']['num_detections']
                        )

                    with col_c:
                        st.metric(
                            "Ensemble Method",
                            hybrid_pred['method']
                        )

                    # Detection details
                    st.subheader("Detection Details")

                    # Visualize detections
                    vis_image = render_detection_visualization(
                        img_array,
                        result['vision_result']
                    )
                    st.image(vis_image, caption="Detection Visualization",
                            use_container_width=True)

                    # Missing PPE
                    missing_ppe = result['vision_result']['missing_ppe']
                    if missing_ppe:
                        st.warning(f"⚠️ Missing PPE: {', '.join(missing_ppe)}")

                    # Detection table
                    if result['vision_result']['detections']:
                        detections_df = pd.DataFrame([
                            {
                                'Class': d['class_name'],
                                'Confidence': f"{d['confidence']:.2%}"
                            }
                            for d in result['vision_result']['detections']
                        ])
                        st.dataframe(detections_df, use_container_width=True)

        with col2:
            st.subheader("Quick Stats")

            # Recent predictions summary
            if st.session_state.predictions_history:
                recent = st.session_state.predictions_history[-10:]
                compliant_count = sum(1 for p in recent if p['is_compliant'])
                non_compliant_count = len(recent) - compliant_count

                st.metric("Recent Compliant", compliant_count)
                st.metric("Recent Non-Compliant", non_compliant_count)

                # Compliance rate
                if recent:
                    compliance_rate = compliant_count / len(recent) * 100
                    st.metric("Compliance Rate", f"{compliance_rate:.1f}%")

            # Model info
            st.markdown("---")
            st.subheader("Model Info")
            model_info = model.get_model_info()
            st.json(model_info)

    # TAB 2: Analytics
    with tab2:
        st.header("Compliance Analytics")

        if st.session_state.predictions_history:
            df = pd.DataFrame(st.session_state.predictions_history)

            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                total = len(df)
                st.metric("Total Inspections", total)

            with col2:
                compliant = df['is_compliant'].sum()
                st.metric("Compliant", compliant)

            with col3:
                non_compliant = total - compliant
                st.metric("Non-Compliant", non_compliant)

            with col4:
                rate = (compliant / total * 100) if total > 0 else 0
                st.metric("Compliance Rate", f"{rate:.1f}%")

            st.markdown("---")

            # Visualizations
            col1, col2 = st.columns(2)

            with col1:
                # Pie chart
                fig_pie = go.Figure(data=[go.Pie(
                    labels=['Compliant', 'Non-Compliant'],
                    values=[compliant, non_compliant],
                    marker=dict(colors=['#28a745', '#dc3545'])
                )])
                fig_pie.update_layout(title="Compliance Distribution")
                st.plotly_chart(fig_pie, use_container_width=True)

            with col2:
                # Confidence distribution
                fig_conf = px.histogram(
                    df, x='confidence',
                    title="Confidence Score Distribution",
                    nbins=20
                )
                st.plotly_chart(fig_conf, use_container_width=True)

            # Time series if timestamps available
            if 'timestamp' in df.columns:
                st.subheader("Compliance Over Time")
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df['compliant_numeric'] = df['is_compliant'].astype(int)

                fig_time = px.scatter(
                    df, x='timestamp', y='compliant_numeric',
                    color='is_compliant',
                    title="Compliance Timeline",
                    labels={'compliant_numeric': 'Compliance Status'}
                )
                st.plotly_chart(fig_time, use_container_width=True)

        else:
            st.info("No prediction history available. Upload and analyze images to see analytics.")

    # TAB 3: Compliance History
    with tab3:
        st.header("Compliance History")

        if st.session_state.predictions_history:
            df = pd.DataFrame(st.session_state.predictions_history)

            # Filters
            col1, col2 = st.columns(2)
            with col1:
                filter_compliance = st.selectbox(
                    "Filter by Compliance",
                    ["All", "Compliant", "Non-Compliant"]
                )
            with col2:
                sort_by = st.selectbox(
                    "Sort by",
                    ["Timestamp", "Confidence"]
                )

            # Apply filters
            filtered_df = df.copy()
            if filter_compliance == "Compliant":
                filtered_df = filtered_df[filtered_df['is_compliant'] == True]
            elif filter_compliance == "Non-Compliant":
                filtered_df = filtered_df[filtered_df['is_compliant'] == False]

            # Display table
            st.dataframe(
                filtered_df.style.apply(
                    lambda x: ['background-color: #d4edda' if v else 'background-color: #f8d7da'
                              for v in x],
                    subset=['is_compliant']
                ),
                use_container_width=True
            )

            # Export button
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=f"compliance_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

        else:
            st.info("No history available yet.")

    # TAB 4: System Info
    with tab4:
        st.header("System Information")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Model Configuration")
            model_info = model.get_model_info()
            for key, value in model_info.items():
                st.write(f"**{key}:** {value}")

        with col2:
            st.subheader("Performance Metrics")
            stats = st.session_state.performance_monitor.get_statistics()
            if stats:
                for key, value in stats.items():
                    st.write(f"**{key}:** {value}")

        st.markdown("---")
        st.subheader("About")
        st.write("""
        **Workplace Safety Compliance Monitor**

        This AI-based hybrid classification system monitors workplace environments
        to ensure safety compliance by detecting Personal Protective Equipment (PPE)
        and identifying unsafe behaviors.

        **Features:**
        - Real-time PPE detection (helmets, vests, goggles, etc.)
        - Hybrid AI model combining computer vision and machine learning
        - Interactive dashboard for safety managers
        - Comprehensive analytics and reporting
        - Compliance history tracking

        **Developed for:** Queen Mary University of London Final Year Project

        **Technologies:** Python, PyTorch, YOLOv8, Streamlit, OpenCV
        """)


if __name__ == "__main__":
    main()
