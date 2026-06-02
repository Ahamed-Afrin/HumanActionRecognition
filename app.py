import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
from collections import deque
import time
from PIL import Image
import plotly.graph_objects as go
from datetime import datetime
import tempfile
import os

# ===== Page Configuration =====
st.set_page_config(
    page_title="AI Pose Action Recognition",
    page_icon="🤸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== Custom CSS =====
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        background-color: #00cc88;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #00aa70;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 10px 0;
    }
    .action-label {
        font-size: 28px;
        font-weight: bold;
        color: #00cc88;
        text-align: center;
        padding: 15px;
        background-color: #1e1e1e;
        border-radius: 10px;
        margin: 10px 0;
    }
    .confidence-bar {
        background-color: #2d2d2d;
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
    }
    .upload-section {
        background-color: #1e1e1e;
        padding: 20px;
        border-radius: 10px;
        border: 2px dashed #00cc88;
        text-align: center;
        margin: 20px 0;
    }
    </style>
""", unsafe_allow_html=True)

# ===== Initialize Session State =====
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'action_history' not in st.session_state:
    st.session_state.action_history = []
if 'confidence_history' not in st.session_state:
    st.session_state.confidence_history = []
if 'timestamps' not in st.session_state:
    st.session_state.timestamps = []
if 'uploaded_video_path' not in st.session_state:
    st.session_state.uploaded_video_path = None
if 'processing' not in st.session_state:
    st.session_state.processing = False

# ===== Sidebar =====
with st.sidebar:
    st.title("🎯 Control Panel")
    st.markdown("---")
    

    # Or use file paths
    with st.expander("Configuration"):
        model_path = st.text_input("Model Path", value="posedetect1.h5")
        labels_path = st.text_input("Labels Path", value="action_dict.json")
    
    if st.button("🔄 Load Model"):
        try:
            with st.spinner("Loading model..."):
                # Load from uploaded files if available, otherwise from paths
                
                model = tf.keras.models.load_model(model_path)
                with open(labels_path, "r") as f:
                        action_dict = json.load(f)
                
                reverse_dict = {v: k for k, v in action_dict.items()}
                
                st.session_state.model = model
                st.session_state.reverse_dict = reverse_dict
                st.session_state.action_dict = action_dict
                st.session_state.model_loaded = True
                st.success("✅ Model loaded successfully!")
                st.info(f"📋 Detected {len(action_dict)} action classes")
        except Exception as e:
            st.error(f"❌ Error loading model: {str(e)}")
    
    st.markdown("---")
    
    # Video source selection
    st.subheader("📹 Video Source")
    source_type = st.radio("Select Source", ["Upload Video File"])
    

    st.markdown("---")
    
    # Detection settings
    st.subheader("⚙️ Detection Settings")
    time_steps = st.slider("Time Steps", min_value=10, max_value=60, value=30)
    detection_confidence = st.slider("Detection Confidence", 0.0, 1.0, 0.5)
    tracking_confidence = st.slider("Tracking Confidence", 0.0, 1.0, 0.5)
    
    st.markdown("---")
    
    # Display options
    st.subheader("🎨 Display Options")
    show_skeleton = st.checkbox("Show Skeleton", value=True)
    show_confidence_chart = st.checkbox("Show Confidence Chart", value=True)
    show_landmarks = st.checkbox("Show Landmark Points", value=False)
    flip_video = st.checkbox("Flip Video", value=True)
    
    st.markdown("---")
    
    # Processing speed
    st.subheader("⚡ Processing Speed")
    fps_limit = st.slider("Max FPS", min_value=1, max_value=60, value=30)

# ===== Main Content =====
st.title("🤸 AI-Powered Pose Action Recognition")
st.markdown("Real-time human action detection using deep learning and pose estimation")

if not st.session_state.model_loaded:
    st.warning("⚠️ Please load the model from the sidebar to start detection")
    st.info("👈 Use the control panel on the left to configure and load your model")
    
    # Show sample actions if available
    st.markdown("---")
    st.subheader("💡 Getting Started")
    col_help1, col_help2, col_help3 = st.columns(3)
    with col_help1:
        st.markdown("**1️⃣ Load Model**")
        st.write("Upload or specify path to your .h5 model and action_dict.json")
    with col_help2:
        st.markdown("**2️⃣ Upload Video**")
        st.write("Upload a video file or select webcam as source")
    with col_help3:
        st.markdown("**3️⃣ Start Detection**")
        st.write("Click 'Start Detection' to analyze actions in real-time")
else:
    # Show detected action classes
    with st.expander("📋 Detected Action Classes"):
        cols = st.columns(4)
        for idx, action in enumerate(st.session_state.action_dict.keys()):
            with cols[idx % 4]:
                st.write(f"• {action}")
    
    # ===== Video Upload Section =====
    if source_type == "Upload Video File":
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.subheader("📤 Upload Video File")
        uploaded_video = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv', 'webm'],
            help="Upload a video file to analyze actions"
        )
        
        if uploaded_video is not None:
            # Save uploaded video to temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_video.read())
            st.session_state.uploaded_video_path = tfile.name
            
            st.success(f"✅ Video uploaded: {uploaded_video.name}")
            
            # Show video preview
            st.video(uploaded_video)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Create columns for layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📸 Live Feed")
        video_placeholder = st.empty()
    
    with col2:
        st.subheader("📊 Detection Results")
        action_placeholder = st.empty()
        confidence_placeholder = st.empty()
        metrics_placeholder = st.empty()
    
    # Chart placeholder
    if show_confidence_chart:
        chart_placeholder = st.empty()
    
    # Progress bar
    progress_placeholder = st.empty()
    
    # Start/Stop buttons
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    with col_btn1:
        start_btn = st.button("▶️ Start Detection", type="primary", disabled=st.session_state.processing)
    with col_btn2:
        stop_btn = st.button("⏹️ Stop Detection", disabled=not st.session_state.processing)
    with col_btn3:
        clear_btn = st.button("🗑️ Clear History")
    
    if clear_btn:
        st.session_state.action_history = []
        st.session_state.confidence_history = []
        st.session_state.timestamps = []
        st.rerun()
    
    if start_btn:
        st.session_state.processing = True
        
        # Determine video source
        if source_type == "Upload Video File":
            if st.session_state.uploaded_video_path is None:
                st.error("❌ Please upload a video file first!")
                st.session_state.processing = False
                st.stop()
            video_source = st.session_state.uploaded_video_path
        elif source_type == "Webcam":
            video_source = camera_index
        else:
            video_source = video_path
        
        # ===== Initialize MediaPipe =====
        mp_pose = mp.solutions.pose
        mp_draw = mp.solutions.drawing_utils
        pose = mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        
        # ===== Initialize buffer =====
        landmark_buffer = deque(maxlen=time_steps)
        predicted_action = "Waiting..."
        confidence = 0.0
        
        # ===== Open video source =====
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            st.error("❌ Failed to open video source!")
            st.session_state.processing = False
            st.stop()
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        action_counts = {}
        frame_count = 0
        frame_delay = 1.0 / fps_limit
        
        st.info(f"🎬 Processing video: {total_frames} frames @ {fps} FPS")
        
        while cap.isOpened() and st.session_state.processing:
            ret, frame = cap.read()
            if not ret:
                st.info("✅ Video processing completed!")
                break
            
            frame_count += 1
            
            # Update progress bar
            if total_frames > 0:
                progress = frame_count / total_frames
                progress_placeholder.progress(progress, text=f"Processing: {frame_count}/{total_frames} frames")
            
            if flip_video and source_type == "Webcam":
                frame = cv2.flip(frame, 1)
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            
            if results.pose_landmarks:
                if show_skeleton:
                    # Draw connections
                    mp_draw.draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        mp_pose.POSE_CONNECTIONS,
                        mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2)
                    )
                
                if show_landmarks:
                    # Draw individual landmarks
                    for lm in results.pose_landmarks.landmark:
                        h, w, _ = frame.shape
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 3, (255, 0, 0), -1)
                
                landmarks = []
                for lm in results.pose_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
                
                landmark_buffer.append(landmarks)
                
                # ===== Predict when buffer full =====
                if len(landmark_buffer) == time_steps:
                    clip = np.array(landmark_buffer).reshape(1, time_steps, 132)
                    pred = st.session_state.model.predict(clip, verbose=0)
                    class_id = np.argmax(pred)
                    predicted_action = st.session_state.reverse_dict[class_id]
                    confidence = float(pred[0][class_id])
                    
                    # Update history
                    st.session_state.action_history.append(predicted_action)
                    st.session_state.confidence_history.append(confidence)
                    st.session_state.timestamps.append(frame_count)
                    
                    # Keep only last 100 entries
                    if len(st.session_state.action_history) > 100:
                        st.session_state.action_history.pop(0)
                        st.session_state.confidence_history.pop(0)
                        st.session_state.timestamps.pop(0)
                    
                    # Count actions
                    action_counts[predicted_action] = action_counts.get(predicted_action, 0) + 1
                
                # Draw prediction on frame
                cv2.rectangle(frame, (10, 10), (400, 80), (0, 0, 0), -1)
                cv2.putText(frame, f"Action: {predicted_action}", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame, f"Confidence: {confidence:.2%}", (20, 65),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # ===== Display frame =====
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            DISPLAY_WIDTH = 640

            h, w, _ = frame.shape
            scale = DISPLAY_WIDTH / w
            new_w = int(w * scale)
            new_h = int(h * scale)

            frame_small = cv2.resize(frame, (new_w, new_h))
            frame_rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)

            video_placeholder.image(frame_rgb, channels="RGB")
         
            # ===== Display action =====
            action_placeholder.markdown(
                f'<div class="action-label">🎬 {predicted_action}</div>',
                unsafe_allow_html=True
            )
            
            # ===== Display confidence =====
            confidence_color = "#00cc88" if confidence > 0.7 else "#ffaa00" if confidence > 0.4 else "#ff4444"
            confidence_placeholder.markdown(f"""
                <div class="confidence-bar">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                        <span style="color: white;">Confidence</span>
                        <span style="color: {confidence_color}; font-weight: bold;">{confidence:.1%}</span>
                    </div>
                    <div style="background-color: #1e1e1e; border-radius: 5px; height: 25px; overflow: hidden;">
                        <div style="background-color: {confidence_color}; height: 100%; width: {confidence*100}%; transition: width 0.3s;"></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            # ===== Display metrics =====
            col_m1, col_m2, col_m3 = metrics_placeholder.columns(3)
            with col_m1:
                st.metric("Frame", f"{frame_count}/{total_frames if total_frames > 0 else '∞'}")
            with col_m2:
                st.metric("Actions", len(action_counts))
            with col_m3:
                st.metric("Buffer", f"{len(landmark_buffer)}/{time_steps}")
            
            # ===== Display confidence chart =====
            if show_confidence_chart and len(st.session_state.confidence_history) > 1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=st.session_state.timestamps,
                    y=st.session_state.confidence_history,
                    mode='lines+markers',
                    name='Confidence',
                    line=dict(color='#00cc88', width=2),
                    fill='tozeroy',
                    fillcolor='rgba(0, 204, 136, 0.2)'
                ))
                fig.update_layout(
                    title="Confidence Over Time",
                    xaxis_title="Frame",
                    yaxis_title="Confidence",
                    height=250,
                    template="plotly_dark",
                    showlegend=False,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                fig.update_yaxes(range=[0, 1])
                chart_placeholder.plotly_chart(fig, use_container_width=True)
            
            time.sleep(frame_delay)
            
            if stop_btn:
                break
        
        cap.release()
        st.session_state.processing = False
        progress_placeholder.empty()
        
        # ===== Show action summary =====
        if action_counts:
            st.markdown("---")
            st.subheader("📈 Session Summary")
            
            col_sum1, col_sum2, col_sum3 = st.columns(3)
            
            with col_sum1:
                st.metric("Total Frames Processed", frame_count)
            with col_sum2:
                st.metric("Unique Actions Detected", len(action_counts))
            with col_sum3:
                most_common = max(action_counts.items(), key=lambda x: x[1])
                st.metric("Most Common Action", most_common[0], f"{most_common[1]} times")
            
            summary_col1, summary_col2 = st.columns(2)
            
            with summary_col1:
                st.write("**Action Distribution:**")
                for action, count in sorted(action_counts.items(), key=lambda x: x[1], reverse=True):
                    percentage = (count / sum(action_counts.values())) * 100
                    st.write(f"• {action}: {count} times ({percentage:.1f}%)")
            
            with summary_col2:
                # Pie chart of actions
                fig_pie = go.Figure(data=[go.Pie(
                    labels=list(action_counts.keys()),
                    values=list(action_counts.values()),
                    hole=0.3,
                    marker=dict(colors=['#00cc88', '#667eea', '#764ba2', '#f093fb', '#4facfe'])
                )])
                fig_pie.update_layout(
                    title="Action Distribution",
                    height=300,
                    template="plotly_dark"
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            # Download results
            st.markdown("---")
            st.subheader("💾 Export Results")
            
            results_data = {
                "total_frames": frame_count,
                "action_counts": action_counts,
                "action_history": st.session_state.action_history,
                "confidence_history": st.session_state.confidence_history,
                "timestamps": st.session_state.timestamps
            }
            
            results_json = json.dumps(results_data, indent=2)
            st.download_button(
                label="📥 Download Results (JSON)",
                data=results_json,
                file_name=f"action_detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )

# ===== Footer =====
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>Built with Streamlit | Powered by MediaPipe & TensorFlow</div>",
    unsafe_allow_html=True
)