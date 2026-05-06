# ==============================
# Violence & Weapon Detection App (Streamlit + YOLOv8)
# ==============================

import streamlit as st

# -----------------------------
# 1️⃣ Must be the first Streamlit command
# -----------------------------
st.set_page_config(page_title="Violence Detection", layout="wide")

# -----------------------------
# 2️⃣ Imports
# -----------------------------
from ultralytics import YOLO
import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import tempfile
import numpy as np
from PIL import Image, ImageSequence
import time
from concurrent.futures import ThreadPoolExecutor
import threading

# -----------------------------
# 3️⃣ Load YOLO models (cached)
# -----------------------------
@st.cache_resource
def load_fight_model():
    model_path = "models/Yolo_nano_weights.pt"  # Path to your YOLO Nano weights
    model = YOLO(model_path)
    return model

@st.cache_resource
def load_weapon_model():
    model_path = r"weapon_model\best.pt"  # Path to your weapon detection weights
    model = YOLO(model_path)
    # Configure weapon model class names
    model.model.names = {
        0: "human",
        1: "person", 
        2: "weapon"
    }
    return model

# Load both models
fight_model = load_fight_model()
weapon_model = load_weapon_model()

# -----------------------------
# 4️⃣ Helper functions for dual detection
# -----------------------------
def run_fight_detection(frame, conf=0.5):
    """Run fight detection on a frame"""
    if frame.shape[2] == 4:  # RGBA -> BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    results = fight_model.predict(frame, imgsz=640, conf=conf, verbose=False)
    annotated = results[0].plot()
    return annotated, results[0].boxes

def run_weapon_detection(frame, conf=0.4):
    """Run weapon detection on a frame"""
    if frame.shape[2] == 4:  # RGBA -> BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    results = weapon_model.predict(frame, imgsz=640, conf=conf, verbose=False)
    annotated = results[0].plot()
    return annotated, results[0].boxes

def run_dual_detection_parallel(frame, fight_conf=0.5, weapon_conf=0.4):
    """Run both models in parallel and return results"""
    with ThreadPoolExecutor(max_workers=2) as executor:
        fight_future = executor.submit(run_fight_detection, frame, fight_conf)
        weapon_future = executor.submit(run_weapon_detection, frame, weapon_conf)
        
        fight_annotated, fight_boxes = fight_future.result()
        weapon_annotated, weapon_boxes = weapon_future.result()
        
        return fight_annotated, weapon_annotated, fight_boxes, weapon_boxes

# Legacy function for backward compatibility
def run_yolo_on_frame(frame):
    """Legacy function - now runs both models"""
    fight_annotated, weapon_annotated, _, _ = run_dual_detection_parallel(frame)
    return fight_annotated  # Return fight detection for backward compatibility

# -----------------------------
# 5️⃣ Streamlit UI
# -----------------------------
st.markdown("<h1 style='text-align: center; color: red;'>Violence & Weapon Detection</h1>", unsafe_allow_html=True)

# Add confidence threshold controls
st.sidebar.markdown("### Detection Settings")
fight_conf = st.sidebar.slider("Fight Detection Confidence", 0.1, 1.0, 0.5, 0.05)
weapon_conf = st.sidebar.slider("Weapon Detection Confidence", 0.1, 1.0, 0.4, 0.05)

# Performance metrics placeholder
metrics_placeholder = st.sidebar.empty()

# Select Mode
mode = st.radio("Select Mode:", ["Image", "Video", "Live"], horizontal=True)
st.write("---")

# ==============================
# IMAGE MODE
# ==============================
if mode == "Image":
    st.subheader("Upload an Image or GIF")
    uploaded_image = st.file_uploader(
        "Click below to upload an image",
        type=["jpg", "jpeg", "png", "gif"]
    )

    if uploaded_image:
        img = Image.open(uploaded_image).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        if st.button("Analyse"):
            start_time = time.time()
            fight_annotated, weapon_annotated, fight_boxes, weapon_boxes = run_dual_detection_parallel(
                np.array(img), fight_conf, weapon_conf
            )
            end_time = time.time()
            
            # Update metrics
            fight_count = len(fight_boxes) if fight_boxes else 0
            weapon_count = len(weapon_boxes) if weapon_boxes else 0
            processing_time = f"{(end_time - start_time):.2f}s"
            
            metrics_placeholder.markdown(f"""
            ### Detection Metrics
            - **Fights Detected**: {fight_count}
            - **Weapons Detected**: {weapon_count}
            - **Processing Time**: {processing_time}
            """)
            
            st.subheader("Detection Results:")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("##### Fight Detection")
                fight_rgb = cv2.cvtColor(fight_annotated, cv2.COLOR_BGR2RGB)
                st.image(fight_rgb, use_column_width=True)
                
            with col2:
                st.markdown("##### Weapon Detection")
                weapon_rgb = cv2.cvtColor(weapon_annotated, cv2.COLOR_BGR2RGB)
                st.image(weapon_rgb, use_column_width=True)

# ==============================
# VIDEO MODE
# ==============================
elif mode == "Video":
    st.subheader("Upload a Video or GIF")
    uploaded_video = st.file_uploader(
        "Click below to upload a video",
        type=["mp4", "avi", "mov", "mkv", "gif"]
    )

    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        if st.button("Analyse"):
            st.subheader("Processing Video...")
            
            # Create two columns for side-by-side display
            col1, col2 = st.columns(2)
            fight_window = col1.empty()
            weapon_window = col2.empty()
            
            # Add FPS counter
            fps_counter = st.sidebar.empty()
            frame_count = 0
            start_time = time.time()
            total_fights = 0
            total_weapons = 0

            # Handle GIF separately
            if uploaded_video.name.lower().endswith(".gif"):
                gif = Image.open(tfile.name)
                for frame in ImageSequence.Iterator(gif):
                    frame = frame.convert("RGB")
                    frame_np = np.array(frame)
                    
                    fight_annotated, weapon_annotated, fight_boxes, weapon_boxes = run_dual_detection_parallel(
                        frame_np, fight_conf, weapon_conf
                    )
                    
                    fight_rgb = cv2.cvtColor(fight_annotated, cv2.COLOR_BGR2RGB)
                    weapon_rgb = cv2.cvtColor(weapon_annotated, cv2.COLOR_BGR2RGB)
                    
                    fight_window.image(fight_rgb, channels="RGB")
                    weapon_window.image(weapon_rgb, channels="RGB")
                    
                    # Update metrics
                    if fight_boxes:
                        total_fights += len(fight_boxes)
                    if weapon_boxes:
                        total_weapons += len(weapon_boxes)
                    frame_count += 1
                    
                    current_fps = frame_count / (time.time() - start_time)
                    fps_counter.markdown(f"**FPS**: {current_fps:.1f}")
                    
                    time.sleep(0.1)  # GIF speed
            else:
                cap = cv2.VideoCapture(tfile.name)
                fps = int(cap.get(cv2.CAP_PROP_FPS)) or 10
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    fight_annotated, weapon_annotated, fight_boxes, weapon_boxes = run_dual_detection_parallel(
                        frame, fight_conf, weapon_conf
                    )
                    
                    fight_rgb = cv2.cvtColor(fight_annotated, cv2.COLOR_BGR2RGB)
                    weapon_rgb = cv2.cvtColor(weapon_annotated, cv2.COLOR_BGR2RGB)
                    
                    fight_window.image(fight_rgb, channels="RGB")
                    weapon_window.image(weapon_rgb, channels="RGB")
                    
                    # Update metrics
                    if fight_boxes:
                        total_fights += len(fight_boxes)
                    if weapon_boxes:
                        total_weapons += len(weapon_boxes)
                    frame_count += 1
                    
                    current_fps = frame_count / (time.time() - start_time)
                    fps_counter.markdown(f"**FPS**: {current_fps:.1f}")
                    
                    time.sleep(1 / fps)
                cap.release()

            # Final metrics update
            metrics_placeholder.markdown(f"""
            ### Video Analysis Complete
            - **Total Frames**: {frame_count}
            - **Total Fights**: {total_fights}
            - **Total Weapons**: {total_weapons}
            - **Average FPS**: {frame_count / (time.time() - start_time):.1f}
            """)
            
            st.success("Video Analysis Complete!")

# ==============================
# LIVE MODE
# ==============================
elif mode == "Live":
    st.subheader("Live Camera Feed")

    # Create a row with 3 columns for controls
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        start_button = st.button("Start Camera", use_container_width=True)
    with col2:
        stop_button = st.button("Stop Camera", use_container_width=True)
    with col3:
        camera_index = st.number_input("Camera index", min_value=0, max_value=10, value=0, step=1, label_visibility="collapsed")

    if "run_live" not in st.session_state:
        st.session_state.run_live = False

    if start_button:
        st.session_state.run_live = True
    if stop_button:
        if st.session_state.run_live:  # Only release if camera is running
            if 'cap' in st.session_state and st.session_state.cap is not None:
                st.session_state.cap.release()
                st.session_state.cap = None
        st.session_state.run_live = False

    # Add CSS to center the video preview
    st.markdown("""
        <style>
        .stImage > img {
            margin: 0 auto;
            display: block;
            max-width: 100%;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Create two columns for side-by-side display
    col1, col2 = st.columns(2)
    fight_window = col1.empty()
    weapon_window = col2.empty()
    
    # Add FPS counter
    fps_counter = st.sidebar.empty()
    frame_count = 0
    start_time = time.time()
    total_fights = 0
    total_weapons = 0

    # Initialize or update the camera capture in session state
    if 'cap' not in st.session_state:
        st.session_state.cap = None

    if st.session_state.run_live:
        if st.session_state.cap is None or not st.session_state.cap.isOpened():
            st.session_state.cap = cv2.VideoCapture(int(camera_index))
            if not st.session_state.cap.isOpened():
                st.session_state.run_live = False
                st.error(f"Unable to open camera at index {int(camera_index)}. Try a different index or use Video mode.")
                st.session_state.cap = None

        cap = st.session_state.cap
        try:
            while st.session_state.run_live:
                ret, frame = cap.read()
                if not ret:
                    st.session_state.run_live = False
                    st.error("Failed to read frame from camera. Stopping live feed.")
                    break

                # Run both models in parallel
                fight_annotated, weapon_annotated, fight_boxes, weapon_boxes = run_dual_detection_parallel(
                    frame, fight_conf, weapon_conf
                )
                
                fight_rgb = cv2.cvtColor(fight_annotated, cv2.COLOR_BGR2RGB)
                weapon_rgb = cv2.cvtColor(weapon_annotated, cv2.COLOR_BGR2RGB)
                
                # Display side-by-side
                fight_window.image(fight_rgb, channels="RGB", caption="Fight Detection")
                weapon_window.image(weapon_rgb, channels="RGB", caption="Weapon Detection")
                
                # Update metrics
                if fight_boxes:
                    total_fights += len(fight_boxes)
                if weapon_boxes:
                    total_weapons += len(weapon_boxes)
                frame_count += 1
                
                current_fps = frame_count / (time.time() - start_time)
                fps_counter.markdown(f"**Live FPS**: {current_fps:.1f}")
                
                # Update metrics every 30 frames
                if frame_count % 30 == 0:
                    metrics_placeholder.markdown(f"""
                    ### Live Detection Metrics
                    - **Total Fights**: {total_fights}
                    - **Total Weapons**: {total_weapons}
                    - **Frames Processed**: {frame_count}
                    - **Current FPS**: {current_fps:.1f}
                    """)
                    
        finally:
            if not st.session_state.run_live:
                if st.session_state.cap is not None:
                    st.session_state.cap.release()
                    st.session_state.cap = None
