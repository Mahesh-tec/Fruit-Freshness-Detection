"""
Streamlit Web Application
Fresh vs. Rotten Fruit Multi-Task Classifier with Explainable AI (Grad-CAM)
"""

import base64
import os
import sys
import numpy as np
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt

# Add current directory to path
APP_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path.append(APP_DIR)
with open(os.path.join(APP_DIR, "assets", "fruit_type_icon.svg"), "rb") as icon_file:
    PRODUCE_ICON = base64.b64encode(icon_file.read()).decode("ascii")

from src import FRUIT_CLASSES, FRESHNESS_CLASSES

# Page Configuration
st.set_page_config(
    page_title="Fruit Type & Freshness Classifier",
    page_icon="🍌",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom Styling to match professional conference deployment
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E293B;
        margin-bottom: 0.5rem;
    }
    .result-card-green {
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        margin-top: 10px;
    }
    .result-card-red {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        margin-top: 10px;
    }
    .metric-value-green {
        font-size: 1.5rem;
        font-weight: 700;
        color: #065F46;
    }
    .metric-value-red {
        font-size: 1.5rem;
        font-weight: 700;
        color: #991B1B;
    }
    .metric-sub {
        font-size: 0.95rem;
        color: #475569;
        margin-top: 4px;
    }
    .badge-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_predictor(model_dir):
    """Loads and caches the improved multi-task model (calibrated, explicit P(rotten)).
    Model folder: $FRUIT_MODEL_DIR, default ./models (best.weights.h5, inference_meta.json, results.json)."""
    from src.inference import Predictor
    p = Predictor(os.path.join(model_dir, "best.weights.h5"), os.path.join(model_dir, "inference_meta.json"))
    return p if p.trained else None


# Header Section
st.markdown("<h1 class='main-title'>Fruit Type & Freshness Classifier</h1>", unsafe_allow_html=True)
st.caption("Improved multi-task ResNet152V2 • calibrated confidence • dual-head Grad-CAM ")

MODEL_DIR = os.environ.get("FRUIT_MODEL_DIR", os.path.join(APP_DIR, "models"))
SAMPLE_DIR = os.environ.get("FRUIT_SAMPLE_DIR", os.path.join(APP_DIR, "samples"))
samples = sorted(f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))) \
    if os.path.isdir(SAMPLE_DIR) else []

# Mode Selection
modes = ["📁 Upload Image", "📷 Live Camera Feed"] + (["🧪 Sample Image"] if samples else [])
mode = st.radio("Choose classification mode:", options=modes, horizontal=True)

uploaded_file = None
if mode == "📁 Upload Image":
    uploaded_file = st.file_uploader("Upload an image to classify the fruit type and freshness",
                                     type=["jpg", "jpeg", "png"])
elif mode == "📷 Live Camera Feed":
    uploaded_file = st.camera_input("Take a photo of the fruit to classify")
else:
    choice = st.selectbox("Pick a sample image", samples)
    uploaded_file = os.path.join(SAMPLE_DIR, choice)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Input Image", width=360)

    classify_btn = st.button("Classify", type="primary")

    if classify_btn or mode == "📷 Live Camera Feed":
        with st.spinner("Analyzing fruit features and surface freshness..."):
            predictor = get_predictor(MODEL_DIR)
            if predictor is None:
                st.error("⚠️ Trained weights `models/best.weights.h5` not found. Copy `best.weights.h5` and "
                         "`inference_meta.json` from the Kaggle run output into `models/`.")
            else:
                r = predictor.predict(img)
                is_rotten = r["freshness"] == "Rotten"

                st.write("")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(
                        f"""<h3 style="display:flex;align-items:center;gap:0.5rem;">
                        <img src="data:image/svg+xml;base64,{PRODUCE_ICON}"
                             alt="Nine fruit and vegetable types" width="40" height="40">
                        <span>Fruit Type</span>
                        </h3>""",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"""
                    <div class='result-card-green'>
                        <div class='metric-value-green' id='fruit-label'>{r['fruit']}</div>
                        <div class='metric-sub'>Confidence: {r['fruit_conf'] * 100:.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown("### ✨ Freshness")
                    card_class = "result-card-red" if is_rotten else "result-card-green"
                    text_class = "metric-value-red" if is_rotten else "metric-value-green"
                    st.markdown(f"""
                    <div class='{card_class}'>
                        <div class='{text_class}' id='freshness-label'>{r['freshness']}</div>
                        <div class='metric-sub'>Rotten probability: {r['p_rotten'] * 100:.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                if r["unsure"]:
                    st.warning("Low confidence: this image may be unusual or not one of the 9 supported "
                               "types. Please check it manually.")
                st.caption(f"Inference time: {r['latency_ms']:.0f} ms (with flip test-time augmentation)")

                st.write("")
                with st.expander("🔥 Explainable AI (Grad-CAM Visualizations)", expanded=True):
                    st.markdown("Which image regions each task head relied on:")
                    gcol1, gcol2 = st.columns(2)
                    with gcol1:
                        st.image(predictor.overlay(img, predictor.gradcam(img, "fruit")),
                                 caption=f"Fruit head: {r['fruit']}", width="stretch")
                    with gcol2:
                        st.image(predictor.overlay(img, predictor.gradcam(img, "rotten")),
                                 caption=f"Freshness head: {r['freshness']}", width="stretch")

# Instructions and metadata accordion
with st.expander("ℹ️ How to use & Paper Details", expanded=False):
    st.markdown("""
    **How to use:**
    1. Upload an image of any supported fruit/vegetable or take a picture using your camera.
    2. Supported fruits: Apple, Banana, Bittergourd, Capsicum, Cucumber, Okra, Orange, Potato, Tomato.
    3. Click **Classify** to evaluate both fruit type and freshness simultaneously.
    4. View the **Grad-CAM Attention Maps** to understand the visual explanation behind each prediction.
    
    **Research Paper:**
    - *Title:* A Multi Task Deep Learning Model for Fruit Detection and Freshness Classification with GradCAM Explainability
    """)
