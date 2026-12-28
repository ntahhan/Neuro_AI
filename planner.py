import io
import os
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image
from scipy.ndimage import (
    distance_transform_edt,
    binary_fill_holes,
    binary_closing,
    binary_erosion,
    label,
)


def zscore_brain_4d(vol_4d):
    """Per-modality Z-score normalization inside brain voxels (> 0)."""
    norm = np.zeros_like(vol_4d, dtype=np.float32)
    for c in range(4):
        ch = vol_4d[..., c]
        mask = ch > 0
        if np.any(mask):
            norm[..., c] = np.where(
                mask, (ch - ch[mask].mean()) / (ch[mask].std() + 1e-8), 0.0
            )
    return norm


def largest_cc(mask):
    lbl, n = label(mask)
    if n == 0:
        return mask
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    return lbl == int(np.argmax(counts))


def run_surgical_pipeline(mri_path, model, device, min_vent_clearance=3.0, prob_thresh=0.5):
    """
    Takes a raw 4D Brain MRI (.nii or .nii.gz), runs NeuroUNet2D segmentation,
    extracts ventricles & cortex, and computes the optimal 3D surgical trajectory.
    Returns: (PIL.Image figure, markdown_report_str)
    """
    mri_img = nib.as_closest_canonical(nib.load(mri_path))
    vol_4d = mri_img.get_fdata(dtype=np.float32)

    if vol_4d.ndim != 4 or vol_4d.shape[3] != 4:
        raise ValueError(
            f"Expected a 4D MRI volume with 4 channels (FLAIR, T1w, T1gd, T2w), "
            f"but got shape {vol_4d.shape}."
        )

    affine = mri_img.affine
    inv_affine = np.linalg.inv(affine)
    voxel_mm = np.array(mri_img.header.get_zooms()[:3], dtype=float)
    vox_cm3 = float(np.prod(voxel_mm)) / 1000.0
    H, W, D, _ = vol_4d.shape

    # 1. Normalize & Run Slice-by-Slice 3D U-Net Inference
    vol_norm = zscore_brain_4d(vol_4d)
    slices_d4hw = np.transpose(vol_norm, (2, 3, 0, 1))
    preds_list = []

    model.eval()
    with torch.no_grad():
        for i in range(0, D, 16):
            xb = torch.from_numpy(slices_d4hw[i : i + 16]).to(device)
            xb_128 = F.interpolate(xb, size=(128, 128), mode="bilinear", align_corners=False)
            probs_128 = torch.sigmoid(model(xb_128))
            probs_hw = F.interpolate(probs_128, size=(H, W), mode="bilinear", align_corners=False)
            preds_list.append((probs_hw > prob_thresh).cpu().numpy())

    preds_d3hw = np.concatenate(preds_list, axis=0)
    ai_wt = np.transpose(preds_d3hw[:, 0], (1, 2, 0))
    ai_tc = np.transpose(preds_d3hw[:, 1], (1, 2, 0))
    ai_et = np.transpose(preds_d3hw[:, 2], (1, 2, 0))

    if np.any(ai_tc):
        ai_tc_clean = largest_cc(ai_tc)
        target_label = "Tumor Core (TC)"
    elif np.any(ai_wt):
        ai_tc_clean = largest_cc(ai_wt)
        target_label = "Whole Tumor (WT)"
    else:
        raise RuntimeError(
            "No tumor region detected above the selected confidence threshold. "
            "Try lowering the threshold slightly."
        )

    # 2. Extract Brain Surface & Ventricles (Dark on T1w + Bright on T2w)
    t1w, t1gd, t2w = vol_4d[..., 1], vol_4d[..., 2], vol_4d[..., 3]
    brain_raw = (vol_4d[..., 0] > 0) | (t1w > 0)
    brain_sealed = binary_fill_holes(binary_closing(brain_raw, iterations=3))
    depth_mm = distance_transform_edt(brain_sealed, sampling=voxel_mm).astype(np.float32)

    cx, cy, cz = np.argwhere(brain_sealed).mean(axis=0)
    brain_center_mm = nib.affines.apply_affine(affine, np.array([cx, cy, cz]))
    ii, jj, kk = np.indices((H, W, D), dtype=np.float32)
    roi = (
        (np.abs((ii - cx) * voxel_mm[0]) <= 45.0)
        & ((jj - cy) * voxel_mm[1] >= -70.0) & ((jj - cy) * voxel_mm[1] <= 50.0)
        & ((kk - cz) * voxel_mm[2] >= -20.0) & ((kk - cz) * voxel_mm[2] <= 40.0)
    )

    p95_t1 = float(np.percentile(t1w[t1w > 0], 95)) if np.any(t1w > 0) else 1.0
    p95_t2 = float(np.percentile(t2w[t2w > 0], 95)) if np.any(t2w > 0) else 1.0
    raw_vent = (t1w > 0) & (t1w < 0.42 * p95_t1) & (t2w > 0.35 * p95_t2) & (depth_mm >= 12.0) & roi & (~ai_wt)
    lbl_v, _ = label(raw_vent)
    cnt_v = np.bincount(lbl_v.ravel())
    cnt_v[0] = 0
    vent_mask = np.isin(lbl_v, np.where(cnt_v >= 200)[0])
    if vent_mask.sum() < 100:
        raw_vent = (t1w > 0) & (t1w < 0.42 * p95_t1) & (depth_mm >= 14.0) & roi & (~ai_wt)
        lbl_v, _ = label(raw_vent)
        cnt_v = np.bincount(lbl_v.ravel())
        cnt_v[0] = 0
        vent_mask = np.isin(lbl_v, np.where(cnt_v >= 200)[0])

    # 3. Optimize 3D Surgical Trajectory (1,500 Cortical Candidates)
    ai_target_mm = nib.affines.apply_affine(affine, np.argwhere(ai_tc_clean).mean(axis=0))
    vent_edt = distance_transform_edt(~vent_mask, sampling=voxel_mm).astype(np.float32)
    surface_mask = brain_sealed & (~binary_erosion(brain_sealed))
    surf_mm = nib.affines.apply_affine(affine, np.argwhere(surface_mask))

    same_hemi = np.sign(surf_mm[:, 0] - brain_center_mm[0]) == np.sign(ai_target_mm[0] - brain_center_mm[0])
    away_mid = np.abs(surf_mm[:, 0] - brain_center_mm[0]) >= 5.0
    keep = same_hemi & away_mid & (surf_mm[:, 2] >= ai_target_mm[2])
    if keep.sum() < 50:
        keep = same_hemi & away_mid & (surf_mm[:, 2] >= (ai_target_mm[2] - 15.0))
    if keep.sum() < 10:
        keep = away_mid

    cand_mm = surf_mm[keep]
    cand_mm = cand_mm[
        np.random.default_rng(42).choice(len(cand_mm), size=min(1500, len(cand_mm)), replace=False)
    ]

    t = np.linspace(0.0, 1.0, 80, dtype=np.float32)
    traj_mm = ai_target_mm[None, None, :] + t[None, :, None] * (cand_mm - ai_target_mm)[:, None, :]
    idx = np.clip(
        np.round(nib.affines.apply_affine(inv_affine, traj_mm.reshape(-1, 3))).astype(np.int32),
        0,
        np.array([H, W, D]) - 1,
    )

    v_clears = vent_edt[idx[:, 0], idx[:, 1], idx[:, 2]].reshape(len(cand_mm), 80).min(axis=1)
    lens = np.linalg.norm(cand_mm - ai_target_mm, axis=1)

    safe_v = v_clears >= float(min_vent_clearance)
    pool = np.where(safe_v)[0] if np.any(safe_v) else np.arange(len(cand_mm))
    scores = 1.5 * np.minimum(v_clears[pool], 10.0) - 0.5 * lens[pool]
    best_i = int(pool[int(np.argmax(scores))])
    best_entry, best_len = cand_mm[best_i], float(lens[best_i])

    # Exact 3D point-to-segment distance to ventricles
    if np.any(vent_mask):
        v_pts = nib.affines.apply_affine(affine, np.argwhere(vent_mask))
        seg_vec = best_entry - ai_target_mm
        denom = float(np.dot(seg_vec, seg_vec))
        if denom > 1e-8:
            t_ex = np.clip(((v_pts - ai_target_mm) @ seg_vec) / denom, 0.0, 1.0)
            exact_vent_clear = float(np.linalg.norm(v_pts - (ai_target_mm + t_ex[:, None] * seg_vec), axis=1).min())
        else:
            exact_vent_clear = 0.0
    else:
        exact_vent_clear = float("nan")

    # 4. Render Clean 3-Panel Visualization to PIL Image
    pv = nib.affines.apply_affine(inv_affine, ai_target_mm)
    ev = nib.affines.apply_affine(inv_affine, best_entry)
    py, pz = int(np.clip(round(pv[1]), 0, W - 1)), int(np.clip(round(pv[2]), 0, D - 1))
    vmin1, vmax1 = np.percentile(t1w[t1w > 0], [1, 99]) if np.any(t1w > 0) else (0, 1)
    vming, vmaxg = np.percentile(t1gd[t1gd > 0], [1, 99]) if np.any(t1gd > 0) else (0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    # Panel 1: Multi-Region AI Segmentation on T1gd
    axes[0].imshow(np.rot90(t1gd[:, :, pz]), cmap="gray", vmin=vming, vmax=vmaxg)
    axes[0].imshow(np.ma.masked_where(~np.rot90(ai_wt[:, :, pz]), np.rot90(ai_wt[:, :, pz])),
                   cmap=ListedColormap(["#ffd600"]), alpha=0.40)
    axes[0].imshow(np.ma.masked_where(~np.rot90(ai_tc_clean[:, :, pz]), np.rot90(ai_tc_clean[:, :, pz])),
                   cmap=ListedColormap(["#ff1744"]), alpha=0.65)
    axes[0].imshow(np.ma.masked_where(~np.rot90(ai_et[:, :, pz]), np.rot90(ai_et[:, :, pz])),
                   cmap=ListedColormap(["#00e5ff"]), alpha=0.75)
    axes[0].set_title(f"1. AI Tumor Segmentation (Z={pz})", fontweight="bold")
    axes[0].axis("off")

    # Panel 2: Axial Surgical Plan
    axes[1].imshow(np.rot90(t1w[:, :, pz]), cmap="gray", vmin=vmin1, vmax=vmax1)
    axes[1].imshow(np.ma.masked_where(~np.rot90(vent_mask[:, :, pz]), np.rot90(vent_mask[:, :, pz])),
                   cmap=ListedColormap(["#2979ff"]), alpha=0.65)
    axes[1].imshow(np.ma.masked_where(~np.rot90(ai_tc_clean[:, :, pz]), np.rot90(ai_tc_clean[:, :, pz])),
                   cmap=ListedColormap(["#a832ff"]), alpha=0.55)
    axes[1].plot([pv[0], ev[0]], [W - 1 - pv[1], W - 1 - ev[1]], color="lime", lw=2.5)
    axes[1].scatter([pv[0]], [W - 1 - pv[1]], color="magenta", s=60, edgecolor="black", zorder=5)
    axes[1].scatter([ev[0]], [W - 1 - ev[1]], color="white", marker="^", s=70, edgecolor="black", zorder=5)
    axes[1].set_xlim(0, H - 1)
    axes[1].set_ylim(W - 1, 0)
    axes[1].set_title(f"2. Axial Plan | Depth={best_len:.1f}mm", fontweight="bold")
    axes[1].axis("off")

    # Panel 3: Coronal Surgical Plan
    axes[2].imshow(np.rot90(t1w[:, py, :]), cmap="gray", vmin=vmin1, vmax=vmax1)
    axes[2].imshow(np.ma.masked_where(~np.rot90(vent_mask[:, py, :]), np.rot90(vent_mask[:, py, :])),
                   cmap=ListedColormap(["#2979ff"]), alpha=0.65)
    axes[2].imshow(np.ma.masked_where(~np.rot90(ai_tc_clean[:, py, :]), np.rot90(ai_tc_clean[:, py, :])),
                   cmap=ListedColormap(["#a832ff"]), alpha=0.55)
    axes[2].plot([pv[0], ev[0]], [D - 1 - pv[2], D - 1 - ev[2]], color="lime", lw=2.5)
    axes[2].scatter([pv[0]], [D - 1 - pv[2]], color="magenta", s=60, edgecolor="black", zorder=5)
    axes[2].scatter([ev[0]], [D - 1 - ev[2]], color="white", marker="^", s=70, edgecolor="black", zorder=5)
    axes[2].set_xlim(0, H - 1)
    axes[2].set_ylim(D - 1, 0)
    axes[2].set_title(f"3. Coronal Plan (Y={py}) | Vent={exact_vent_clear:.1f}mm", fontweight="bold")
    axes[2].axis("off")

    patches = [
        Patch(facecolor="#ffd600", alpha=0.7, label="Whole Tumor (WT)"),
        Patch(facecolor="#ff1744", alpha=0.8, label="Tumor Core (TC)"),
        Patch(facecolor="#00e5ff", alpha=0.8, label="Active Ring (ET)"),
        Patch(facecolor="#2979ff", alpha=0.7, label="Ventricles"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    plt.suptitle(f"Neuro_AI v1.0 Surgical Plan — {os.path.basename(mri_path)}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.07, 1, 0.94])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    result_img = Image.open(buf).copy()

    # 5. Build Structured Quantitative Report
    wt_v = float(ai_wt.sum()) * vox_cm3
    tc_v = float(ai_tc_clean.sum()) * vox_cm3
    et_v = float(ai_et.sum()) * vox_cm3
    status = "SAFE" if (not np.isnan(exact_vent_clear) and exact_vent_clear >= min_vent_clearance) else "WARNING (Below Margin)"

    report = f"""### Neuro_AI v1.0 — Quantitative Surgical Report

**Patient Scan:** `{os.path.basename(mri_path)}` | **Grid:** `{vol_4d.shape[:3]}` | **Voxel Size:** `{np.round(voxel_mm, 2).tolist()} mm`

| Metric | Value |
| :--- | :--- |
| **Whole Tumor (WT) Volume** | `{wt_v:.2f} cm³` |
| **Tumor Core (TC) Volume** | `{tc_v:.2f} cm³` |
| **Active Ring (ET) Volume** | `{et_v:.2f} cm³` |
| **Target Region** | `{target_label}` |
| **Target Center (RAS mm)** | `{np.round(ai_target_mm, 2).tolist()}` |
| **Optimal Cortical Entry (RAS mm)** | `{np.round(best_entry, 2).tolist()}` |
| **Trajectory Depth** | `{best_len:.2f} mm` |
| **Exact Ventricle Clearance** | `{exact_vent_clear:.2f} mm` *(Required ≥ {min_vent_clearance:.1f} mm)* |
| **Safe Candidate Paths** | `{int(safe_v.sum())} / {len(cand_mm)}` |
| **Trajectory Safety Status** | **{status}** |

> *Research & educational proof-of-concept only — not validated for clinical surgical use.*
"""
    return result_img, report
