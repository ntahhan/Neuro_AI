# Neuro_AI v1.0 — Brain Tumor Segmentation & 3D Surgical Trajectory Planner

> **Live Web App:** *(Paste your Hugging Face Spaces link here once deployed)*

**Neuro_AI v1.0** is an end-to-end medical AI prototype that takes a raw **4D multi-modal Brain MRI** (`FLAIR`, `T1w`, `T1gd`, `T2w`), automatically segments the tumor using a custom **2D PyTorch U-Net**, extracts the patient's ventricular anatomy, and computes a safe **3D cortical surgical entry trajectory** using Euclidean Distance Transforms (`EDT`).

---

## Pipeline Overview
1. **Multi-Modal Preprocessing:** Canonical `RAS` alignment and per-modality brain-masked **Z-score normalization**.
2. **AI Tumor Segmentation (`NeuroUNet2D`):** 4-channel PyTorch 2D U-Net trained with combined **Dice + BCE Loss** on real patient MRIs from **MSD Task01_BrainTumour** using a strict **patient-level split** (no data leakage). Predicts Whole Tumor (`WT`), Tumor Core (`TC`), and Enhancing Tumor (`ET`).
3. **Anatomical Risk Extraction:** Dual-contrast (`T1w` dark + `T2w` bright) ventricular segmentation and 3D cortical surface extraction.
4. **3D Surgical Trajectory Optimization:** Evaluates up to `1,500` cortical entry candidates along 80 sample points each, maximizing clearance from the ventricles while minimizing surgical depth.

---

## Quantitative Results (Unseen Test Patient — v1.0 Baseline)

| Metric | Result |
| :--- | :--- |
| **Tumor Core (`TC`) 3D Dice Score** | `0.73` |
| **Target Centroid Error (AI vs. Doctor)** | `4.6 mm` |
| **Optimal Trajectory Depth** | `43.0 mm` |
| **Exact 3D Ventricle Clearance** | `20.21 mm` |

---

## Visual Results

### 1. Training Curve & Validation Segmentation
![Training Results](assets/neuro_ai_training_results.png)

### 2. End-to-End Surgical Plan on Unseen Patient MRI
![End-to-End Surgical Plan](assets/neuro_ai_end_to_end_plan.png)

---

## Project Files
* `app.py` — Interactive Gradio web application
* `model.py` — `NeuroUNet2D` architecture and pre-trained weight loader
* `planner.py` — Z-score preprocessing, 3D inference, ventricle extraction, and `EDT` trajectory optimizer
* `neuro_ai_unet2d.pt` — Pre-trained PyTorch model weights (~7.4 MB)
* `samples/sample_patient_mri.nii.gz` — Built-in unseen 4D MRI scan for instant testing
* `requirements.txt` — Python dependencies

**Run locally:** install dependencies with `pip install -r requirements.txt` and launch with `python app.py`.

---

## Limitations & Roadmap (`v2.0`)
* **Research & Educational Prototype Only:** Not validated for clinical or intraoperative surgical use.
* Currently relies on slice-by-slice `2D U-Net` inference and automated ventricular masking without white-matter tractography (`DTI`) or vascular (`MRA`) constraints.
* **Planned for `v2.0`:** Upgrade to full **3D U-Net / SegResNet**, add boundary accuracy metrics (`HD95`), and incorporate additional anatomical safety constraints.
