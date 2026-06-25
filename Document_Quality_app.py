# -*- coding: utf-8 -*-
"""
Created on Wed Jun 24 19:41:53 2026

@author: ADMIN
"""

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# import your existing function from your file
from detecting_document import detect_and_predict_document

# -------------------------
# Page config
# -------------------------
st.set_page_config(page_title="Live Document Detection", layout="wide")

# Highlight button styling
st.markdown("""
    <style>
    div.stButton > button {
        width: 100%;
        height: 3.2em;
        font-size: 18px;
        font-weight: bold;
        border-radius: 12px;
        border: none;
        color: white;
        background: linear-gradient(90deg, #1E90FF, #00BFFF);
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
        transition: 0.3s;
    }

    div.stButton > button:hover {
        transform: scale(1.03);
        background: linear-gradient(90deg, #007BFF, #00A2FF);
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------
# Force initial state only once per fresh session
# -------------------------
if "app_initialized" not in st.session_state:
    st.session_state.app_initialized = True
    st.session_state.start_camera = False
    st.session_state.webrtc_key = 0   # important: unique key version
# -------------------------
# Custom styled title + subtitle
# -------------------------
st.markdown(
    """
    <h1 style='text-align: center; color: #1E90FF; font-size: 48px;'>
        Welcome To Digital Verification
    </h1>
    <h1 style='text-align: center; color: #1E90FF; font-size: 48px;'>
        AI - Powered Document Quality Intelligence
    </h1>
    <p style='text-align: center; font-size: 30px; color: #444444;'>
        Click the button below to start live webcam capture for Digital Verification.
    </p>
    """,
    unsafe_allow_html=True
)



# -------------------------
# Model paths
# Change these paths to your model locations
# -------------------------
YOLO_MODEL_PATH = r"E:\AI Course\Week - 11 - Deep Learning\Document Quality Assessment System - Project\runs\detect\train-2\weights\best.pt"
QUALITY_MODEL_PATH = r"E:\AI Course\Week - 11 - Deep Learning\Document Quality Assessment System - Project\document_quality_detector.model"


@st.cache_resource
def load_models():
    yolo = YOLO(YOLO_MODEL_PATH)
    documentQualityNet = load_model(QUALITY_MODEL_PATH)
    return yolo, documentQualityNet

yolo, documentQualityNet = load_models()

#confidence = st.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)

class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.yolo = yolo
        self.documentQualityNet = documentQualityNet
#        self.conf_threshold = confidence
        self.clear_count = 0
        self.REQUIRED_CLEAR_FRAMES = 5

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        locs, preds, blur_scores, blur_flags = detect_and_predict_document(
            img,
            self.yolo,
            self.documentQualityNet,
            self.conf_threshold
        )

        if len(locs) == 0:
            self.clear_count = 0

        for (box, pred, blur_score, blurry) in zip(locs, preds, blur_scores, blur_flags):
            (startX, startY, endX, endY) = box
            (clear, notClear) = pred

            if clear > notClear and blur_score > 35:
                self.clear_count += 1
            else:
                self.clear_count = 0

            if self.clear_count >= self.REQUIRED_CLEAR_FRAMES:
                label = "Clear: Valid Document"
                color = (0, 255, 0)
            else:
                label = "Hold Steady / Not Clear"
                color = (0, 0, 255)

            cv2.putText(
                img,
                f"{label} | Blur: {blur_score:.1f}",
                (startX, max(30, startY - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
            
            cv2.rectangle(img, (startX, startY), (endX, endY), color, 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# -------------------------
# Session state for camera
# -------------------------
if "start_camera" not in st.session_state:
    st.session_state.start_camera = False

# -------------------------
# Buttons row
# -------------------------
col1, col2 = st.columns(2)

with col1:
    if st.button("📷 Click for Live verification"):
        st.session_state.start_camera = True

with col2:
    if st.button("⛔ Stop Camera"):
        st.session_state.start_camera = False

# -------------------------
# Webcam section
# -------------------------
if st.session_state.start_camera:
    st.success("Webcam started. Show your document to the camera.")

    webrtc_streamer(
        key="document-detection",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    # Submit button appears only after camera starts
    if st.button("✅ Submit"):
        st.success("Document submitted successfully!")

else:
    st.info("Click the button above to start live webcam capture.")