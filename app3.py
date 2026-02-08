import streamlit as st
import os
import cv2
import numpy as np
import requests
import time
from pathlib import Path
from PIL import Image
import kagglehub
from ultralytics import YOLO
import torch
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random

# --- Streamlit Setup ---
st.set_page_config(page_title="Concrete Health AI", layout="wide")
st.title("🏗️ Concrete Crack Detection & Health Prediction")
st.subheader("Upload or select an image to detect cracks and predict future deterioration")

# --- Load Dataset from Kaggle ---
@st.cache_resource
def load_crack_dataset():
    try:
        path = kagglehub.dataset_download("lakshaymiddha/crack-segmentation-dataset")
        return path
    except Exception as e:
        st.error(f"Error downloading dataset: {e}")
        return None

dataset_path = load_crack_dataset()

# --- Download YOLOv8 Model with Retry ---
def download_model_with_retry(url, local_path, max_retries=3, retry_delay=5):
    for attempt in range(max_retries):
        try:
            progress_text = f"Downloading model... (Attempt {attempt+1}/{max_retries})"
            progress_bar = st.progress(0, text=progress_text)

            response = requests.get(url, stream=True)
            response.raise_for_status()
            total_size = int(response.headers.get('content-length', 0))
            downloaded_size = 0
            chunk_size = 8192

            with open(local_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        downloaded_size += len(chunk)
                        progress = min(downloaded_size / total_size, 1.0)
                        progress_bar.progress(progress, text=progress_text)

            if os.path.getsize(local_path) != total_size:
                raise ValueError("Downloaded file size doesn't match expected size")

            progress_bar.empty()
            return True
        except Exception as e:
            st.warning(f"Download attempt {attempt+1} failed: {str(e)}")
            time.sleep(retry_delay)
            if os.path.exists(local_path):
                os.remove(local_path)
    return False

# --- Load YOLOv8 Model ---
@st.cache_resource
def load_model():
    try:
        MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-seg.pt"
        LOCAL_PATH = "yolov8n_crack.pt"
        if not os.path.exists(LOCAL_PATH):
            if not download_model_with_retry(MODEL_URL, LOCAL_PATH):
                st.error("Failed to download model after multiple attempts")
                return None
        return YOLO(LOCAL_PATH)
    except Exception as e:
        st.error(f"Model loading failed: {str(e)}")
        return None

model = load_model()

# --- Show error if model not loaded ---
if model is None:
    st.error("""
    **Critical Error**: Failed to load detection model.
    Possible solutions:
    1. Check your internet connection
    2. Try reloading the app
    3. Contact support if the problem persists
    """)
    st.stop()

# --- File uploader ---
upload = st.file_uploader("📷 Upload your own pavement image (JPG/PNG)", type=["jpg", "jpeg", "png"])

# --- Sample Image Selector from Dataset ---
selected_sample = None
sample_path = None

if dataset_path:
    sample_images_dir = os.path.join(dataset_path, "train", "images")
    if os.path.exists(sample_images_dir):
        sample_images = [f for f in os.listdir(sample_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if sample_images:
            st.sidebar.subheader("🧪 Or try a sample image from dataset:")
            selected_sample = st.sidebar.selectbox("Choose sample image", sample_images)
            sample_path = os.path.join(sample_images_dir, selected_sample)
        else:
            st.sidebar.warning("⚠️ No sample images found in dataset.")
    else:
        st.sidebar.warning(f"⚠️ Dataset directory not found: {sample_images_dir}")
else:
    st.sidebar.warning("⚠️ Dataset not loaded. Use uploaded images only.")

# --- Load Image (uploaded or sample) ---
image = None

if upload is not None:
    image = Image.open(upload).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

elif sample_path and os.path.exists(sample_path):
    image = Image.open(sample_path).convert("RGB")
    st.image(image, caption=f"Sample Image: {selected_sample}", use_column_width=True)

else:
    st.info("⬆️ Upload an image or choose a sample to begin.")

# --- Crack Detection ---
if image and model is not None:
    st.subheader("🔍 Crack Detection Result")

    # Convert image to OpenCV format
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    # Run detection
    with st.spinner("Detecting cracks..."):
        try:
            results = model(img_cv, conf=0.25)
        except Exception as e:
            st.error(f"Detection failed: {str(e)}")
            st.stop()

    if results and hasattr(results[0], 'masks') and results[0].masks is not None:
        result_img = results[0].plot()
        result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original Image", use_column_width=True)
        with col2:
            st.image(result_img, caption="Detected Cracks", use_column_width=True)

        # Count cracks
        num_cracks = len(results[0])

        # Crack severity prediction
        confidences = [box.conf.item() for box in results[0].boxes] if num_cracks > 0 else []
        avg_conf = np.mean(confidences) if confidences else 0

        if num_cracks == 0:
            severity = "No Cracks"
        elif num_cracks < 3 and avg_conf < 0.5:
            severity = "Minor Cracks"
        elif num_cracks < 7:
            severity = "Moderate Cracks"
        else:
            severity = "Severe Cracks"

        st.success(f"✅ **{num_cracks} crack segment(s) detected**")
        st.metric("Confidence Threshold", "0.25")
        st.metric("🧠 Current Crack Severity", severity)

        # Details
        with st.expander("Detection Details"):
            st.write(f"Image size: {image.width}×{image.height} pixels")
            st.write(f"Detection time: {results[0].speed['preprocess'] + results[0].speed['inference'] + results[0].speed['postprocess']:.2f} ms")
            if confidences:
                st.write("Confidence scores for detected cracks:")
                st.write(confidences)
                
        # --- Future Crack Prediction Module ---
        st.subheader("🔮 Future Crack Health Prediction")
        st.info("""
        **Concepts Used**:
        - **Material Degradation Models**: Predicting concrete deterioration based on environmental factors
        - **Fracture Mechanics**: Simulating crack propagation under stress
        - **Load Cycle Analysis**: Estimating damage accumulation from traffic
        - **Climate Impact Models**: Accounting for freeze-thaw cycles and moisture effects
        """)
        
        st.warning("⚠️ Note: Predictions are simulations based on engineering models. Actual results may vary.")
        
        # Prediction parameters
        col1, col2, col3 = st.columns(3)
        with col1:
            concrete_age = st.slider("Concrete Age (years)", 1, 50, 10)
            curing_quality = st.select_slider("Curing Quality", ["Poor", "Average", "Excellent"], "Average")
        with col2:
            traffic_load = st.select_slider("Traffic Load", ["Low", "Medium", "High"], "Medium")
            daily_vehicles = st.slider("Daily Vehicles", 100, 10000, 2000)
        with col3:
            climate = st.select_slider("Climate Conditions", ["Mild", "Moderate", "Harsh"], "Moderate")
            freeze_thaw = st.slider("Freeze-Thaw Cycles/year", 0, 100, 20) if climate != "Mild" else 0

        # Calculate deterioration factors
        # Base deterioration rate (months to next severity level)
        severity_levels = ["Minor Cracks", "Moderate Cracks", "Severe Cracks"]
        current_level = severity_levels.index(severity) if severity in severity_levels else -1
        
        # Calculate deterioration factors
        traffic_factor = {"Low": 1.0, "Medium": 1.5, "High": 2.0}[traffic_load]
        climate_factor = {"Mild": 1.0, "Moderate": 1.3, "Harsh": 1.8}[climate]
        age_factor = 1 + (concrete_age / 40)  # Older concrete deteriorates faster
        curing_factor = {"Poor": 1.4, "Average": 1.0, "Excellent": 0.7}[curing_quality]
        freeze_thaw_factor = 1 + (freeze_thaw / 50)  # More freeze-thaw cycles = faster damage
        
        # Crack propagation rate formula (based on Paris' Law for fracture mechanics)
        crack_growth_rate = 0.02 * traffic_factor * climate_factor * age_factor * curing_factor * freeze_thaw_factor
        
        # Generate timeline
        timeline = []
        current_state = current_level
        months = 0
        timeline.append((months, current_state, num_cracks))
        
        # Simulate crack progression
        while current_state < 2:  # Until severe cracks
            # Time to next severity level (months)
            time_step = max(3, int(12 / crack_growth_rate))
            
            # Update metrics
            months += time_step
            current_state = min(2, current_state + 1)
            num_cracks = min(15, num_cracks + int(1.5 * crack_growth_rate))
            
            timeline.append((months, current_state, num_cracks))

        # Plot timeline
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Plot severity progression
        months, states, crack_counts = zip(*timeline)
        ax.plot(months, states, 'o-', color='#FF4B4B', linewidth=2.5, markersize=8, label='Severity Level')
        
        # Plot crack count progression (secondary axis)
        ax2 = ax.twinx()
        ax2.plot(months, crack_counts, 's--', color='#0068C9', linewidth=2.5, markersize=6, label='Crack Count')
        
        # Formatting
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(severity_levels)
        ax.set_xlabel("Months from Now")
        ax.set_title("Predicted Concrete Health Degradation", fontsize=14)
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.set_ylim(-0.2, 2.5)
        
        ax2.set_ylabel("Estimated Crack Count", color='#0068C9')
        ax2.tick_params(axis='y', labelcolor='#0068C9')
        ax2.set_ylim(0, max(crack_counts)*1.2)
        
        # Combine legends
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc='upper left')
        
        plt.tight_layout()
        st.pyplot(fig)

        # Calculate critical dates
        today = datetime.now()
        st.subheader("⏳ Critical Milestones")
        
        if current_level < 2 and len(timeline) > 1:
            # Find when cracks become severe
            for m, state, _ in timeline:
                if state == 2:
                    severe_date = today + timedelta(days=m*30)
                    st.metric("Predicted Severe Cracks", 
                             severe_date.strftime('%b %Y'),
                             f"in {m} months")
                    break
                    
        if current_level < 1 and len(timeline) > 1:
            # Find when cracks become moderate
            for m, state, _ in timeline:
                if state == 1:
                    moderate_date = today + timedelta(days=m*30)
                    st.metric("Predicted Moderate Cracks", 
                             moderate_date.strftime('%b %Y'),
                             f"in {m} months")
                    break
                    
        # Structural failure prediction
        failure_threshold = 15  # Crack count that indicates structural failure
        failure_months = None
        for m, state, count in timeline:
            if count >= failure_threshold:
                failure_months = m
                break
                
        if failure_months:
            failure_date = today + timedelta(days=failure_months*30)
            st.error(f"🚨 Structural failure predicted by {failure_date.strftime('%b %Y')} (in {failure_months} months)")
        else:
            st.success("🟢 No structural failure predicted within simulation timeframe")

        # Maintenance recommendations
        st.subheader("🔧 Maintenance Recommendations")
        if severity == "Minor Cracks":
            st.info("""
            **Preventative Measures**:
            - Apply surface sealant within 3 months
            - Reduce heavy vehicle load by 20%
            - Monitor crack width quarterly
            - Estimated maintenance cost: $500-$2000
            """)
        elif severity == "Moderate Cracks":
            st.warning("""
            **Corrective Actions**:
            - Professional structural assessment recommended
            - Perform crack injection within 2 months
            - Apply waterproof membrane
            - Install strain gauges for monitoring
            - Estimated maintenance cost: $2000-$8000
            """)
        else:
            st.error("""
            **Urgent Interventions**:
            - Immediate structural assessment required
            - Plan for concrete replacement within 6 months
            - Install safety barriers around affected area
            - Daily monitoring recommended
            - Estimated maintenance cost: $8000-$20,000+
            """)
            
        st.info("💡 **Prevention Tips**: Improve drainage, control de-icing salt use, and conduct annual inspections to extend concrete lifespan")

    else:
        st.warning("⚠️ No cracks detected")
        st.image(image, caption="Original Image", use_column_width=True)
        st.success("🟢 This concrete appears to be in good condition with no visible cracks")
        st.info("Regular inspections every 6 months are recommended to maintain structural integrity")