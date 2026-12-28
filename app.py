import io
import os
import sys
import tempfile
import streamlit as st

st.set_page_config(
    page_title="Neuro_AI v1.0 — Surgical Trajectory Planner",
    page_icon="🧠",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model import load_neuro_model
from planner import run_surgical_pipeline

WEIGHTS_PATH = os.path.join(BASE_DIR, "neuro_ai_unet2d.pt")
SAMPLE_PATH = os.path.join(BASE_DIR, "samples", "sample_patient_mri.nii.gz")


@st.cache_resource(show_spinner="Loading NeuroUNet2D weights...")
def get_model():
    return load_neuro_model(WEIGHTS_PATH)


MODEL, DEVICE = get_model()


def run_on_uploaded_file(uploaded_file, min_vent_clearance, prob_thresh):
    filename = uploaded_file.name.lower()
    suffix = ".nii.gz" if filename.endswith(".nii.gz") else ".nii"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name
        return run_surgical_pipeline(
            mri_path=tmp_path,
            model=MODEL,
            device=DEVICE,
            min_vent_clearance=float(min_vent_clearance),
            prob_thresh=float(prob_thresh),
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


st.title("🧠 Neuro_AI v1.0 — AI Brain Tumor Segmentation & Surgical Trajectory Planner")
st.caption("Engineered by Eng. Nour Tahhan")
st.markdown(
    "Upload a **4D Multi-Modal Brain MRI** (`FLAIR, T1w, T1gd, T2w` in `.nii` or `.nii.gz`) "
    "— or test immediately on the built-in unseen patient scan. "
    "The system runs **NeuroUNet2D** to segment the tumor automatically, extracts the ventricles, "
    "and computes the safest 3D cortical entry trajectory."
)

col_controls, col_results = st.columns([1, 2], gap="large")

with col_controls:
    st.subheader("Controls & Input")
    uploaded_mri = st.file_uploader(
        "Upload 4D Patient MRI (.nii / .nii.gz)",
        type=["nii", "gz"],
    )
    min_vent_clearance = st.slider(
        "Minimum Ventricle Safety Margin (mm)",
        min_value=1.0,
        max_value=12.0,
        value=3.0,
        step=0.5,
    )
    prob_thresh = st.slider(
        "AI Segmentation Confidence Threshold",
        min_value=0.2,
        max_value=0.8,
        value=0.5,
        step=0.05,
    )

    run_btn = st.button("🚀 Generate Surgical Plan", type="primary", use_container_width=True)
    sample_btn = st.button("🧪 Run Built-in Sample Patient (Unseen MRI)", use_container_width=True)

if run_btn:
    if uploaded_mri is None:
        st.error("Please upload a 4D Brain MRI (.nii or .nii.gz) or click 'Run Built-in Sample Patient'.")
    else:
        with st.spinner("Running NeuroUNet2D segmentation & computing 3D trajectory..."):
            try:
                img, report = run_on_uploaded_file(uploaded_mri, min_vent_clearance, prob_thresh)
                st.session_state["result_img"] = img
                st.session_state["result_report"] = report
            except Exception as e:
                st.error(f"Error analyzing MRI: {e}")

if sample_btn:
    if not os.path.exists(SAMPLE_PATH):
        st.error("Built-in sample patient file was not found.")
    else:
        with st.spinner("Analyzing built-in unseen patient MRI..."):
            try:
                img, report = run_surgical_pipeline(
                    mri_path=SAMPLE_PATH,
                    model=MODEL,
                    device=DEVICE,
                    min_vent_clearance=float(min_vent_clearance),
                    prob_thresh=float(prob_thresh),
                )
                st.session_state["result_img"] = img
                st.session_state["result_report"] = report
            except Exception as e:
                st.error(f"Error analyzing sample MRI: {e}")

with col_results:
    st.subheader("3-Panel AI Segmentation & Surgical Plan")
    if "result_img" in st.session_state:
        result_img = st.session_state["result_img"]
        st.image(result_img, caption="3-Panel AI Segmentation & Surgical Plan", use_container_width=True)

        if hasattr(result_img, "save"):
            buf = io.BytesIO()
            result_img.save(buf, format="PNG")
            st.download_button(
                label="⬇️ Download Surgical Plan (PNG)",
                data=buf.getvalue(),
                file_name="neuro_ai_surgical_plan.png",
                mime="image/png",
            )

        st.markdown("---")
        st.subheader("Quantitative Surgical Report")
        st.markdown(st.session_state["result_report"])
    else:
        st.info("Upload a 4D Brain MRI on the left or click **🧪 Run Built-in Sample Patient** to generate the surgical plan.")
