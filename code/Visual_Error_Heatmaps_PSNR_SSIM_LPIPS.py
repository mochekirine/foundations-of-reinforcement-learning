"""
Theme 1 Demo: Visual Error Heatmaps (PSNR vs SSIM vs LPIPS)
Students: Chekirine Mohamed Cherif / Chouireb Akram Abdelkrim
Extracted automatically from the .ipynb notebook (same code, cell by cell).

Uses the sample astronaut image from skimage.data by default (or a user-uploaded photo in Colab).

Run as a script end-to-end (installs nothing by itself; run the commented pip line once). Downloads LPIPS AlexNet weights on first run.
"""


# ====================================================================
# Notebook code cell 2
# ====================================================================
# Install lpips (supports spatial=True heatmaps!) and standard vision libraries
# pip install (run once; in the notebook this is the '!pip install' line)
# !pip install -q lpips opencv-python scikit-image matplotlib pandas


# ====================================================================
# Notebook code cell 4
# ====================================================================
import cv2
import lpips
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage import data
from skimage.metrics import (
    mean_squared_error as compute_mse,
    peak_signal_noise_ratio as compute_psnr,
    structural_similarity as compute_ssim,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# spatial=True tells LPIPS to return a full 2D perceptual error heatmap (H x W)
lpips_spatial = lpips.LPIPS(net="alex", spatial=True).to(device)
lpips_spatial.eval()
print("Spatial LPIPS (AlexNet) model loaded successfully.")


# ====================================================================
# Notebook code cell 6
# ====================================================================
USE_CUSTOM_UPLOAD = False  # Set to True in Colab to upload your own image

if USE_CUSTOM_UPLOAD:
    from google.colab import files
    uploaded = files.upload()
    img_path = next(iter(uploaded.keys()))
    bgr = cv2.imread(img_path)
    original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = original.shape[:2]
    if w > 512:
        new_h = int(h * (512 / w))
        original = cv2.resize(original, (512, new_h), interpolation=cv2.INTER_AREA)
else:
    original = data.astronaut()  # 512x512 RGB uint8

print(f"Reference image shape: {original.shape}, dtype: {original.dtype}")

plt.figure(figsize=(4.5, 4.5))
plt.imshow(original)
plt.title("Original Reference Image", fontsize=12, fontweight="bold")
plt.axis("off")
plt.show()


# ====================================================================
# Notebook code cell 8
# ====================================================================
def apply_1px_shift(img):
    return np.roll(img, shift=1, axis=1)

def apply_mild_blur(img, sigma=2.0):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)

def apply_heavy_jpeg(img, quality=8):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), encode_param)
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

def to_lpips_tensor(img_rgb):
    """Convert uint8 RGB (H, W, 3) to float32 tensor (1, 3, H, W) scaled to [-1, 1]."""
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    return t * 2.0 - 1.0

@torch.no_grad()
def analyze_distortion(ref_img, dist_img):
    # 1. Pixel-level error (MSE & PSNR)
    mse_val = compute_mse(ref_img, dist_img)
    psnr_val = compute_psnr(ref_img, dist_img, data_range=255)
    pixel_err_map = np.abs(ref_img.astype(np.float32) - dist_img.astype(np.float32)).mean(axis=-1)

    # 2. Structural error (SSIM)
    ssim_val, ssim_map = compute_ssim(ref_img, dist_img, data_range=255, channel_axis=-1, full=True)
    ssim_err_map = np.clip(1.0 - ssim_map.mean(axis=-1), 0.0, 1.0)

    # 3. Deep perceptual error (Spatial LPIPS)
    lpips_map_t = lpips_spatial(to_lpips_tensor(ref_img), to_lpips_tensor(dist_img))
    lpips_map = lpips_map_t.squeeze().cpu().numpy()
    lpips_val = float(lpips_map.mean())

    return {
        "mse": mse_val,
        "psnr": psnr_val,
        "ssim": ssim_val,
        "lpips": lpips_val,
        "pixel_map": pixel_err_map,
        "ssim_map": ssim_err_map,
        "lpips_map": lpips_map,
    }

# Create the 3 distorted versions
distorted_items = [
    ("1-Pixel Shift", apply_1px_shift(original)),
    ("Mild Blur (σ=2.0)", apply_mild_blur(original, sigma=2.0)),
    ("Heavy JPEG (Q=8)", apply_heavy_jpeg(original, quality=8)),
]

results = []
for name, img in distorted_items:
    res = analyze_distortion(original, img)
    res["name"] = name
    res["img"] = img
    results.append(res)

# Build summary table
summary_df = pd.DataFrame([
    {
        "Distortion": r["name"],
        "MSE (↓)": round(r["mse"], 2),
        "PSNR dB (↑)": round(r["psnr"], 2),
        "SSIM (↑)": round(r["ssim"], 4),
        "LPIPS (↓)": round(r["lpips"], 4),
    }
    for r in results
])
display(summary_df)


# ====================================================================
# Notebook code cell 10
# ====================================================================
# Compute shared color limits (99th percentile) so heatmaps are directly comparable across columns
vmax_pixel = max(np.percentile(r["pixel_map"], 99) for r in results)
vmax_ssim  = max(np.percentile(r["ssim_map"], 99) for r in results)
vmax_lpips = max(np.percentile(r["lpips_map"], 99) for r in results)

fig, axes = plt.subplots(4, 3, figsize=(15, 18.5))

row_labels = [
    "Row 1: Distorted Image",
    "Row 2: Pixel Error Map\n(What MSE / PSNR Sees)",
    "Row 3: SSIM Error Map\n(1 - SSIM, Structural Loss)",
    "Row 4: Spatial LPIPS Map\n(Deep Perceptual Error)",
]

for col, r in enumerate(results):
    # Row 0: Distorted image
    axes[0, col].imshow(r["img"])
    axes[0, col].set_title(
        f"{r['name']}\nPSNR: {r['psnr']:.2f} dB | SSIM: {r['ssim']:.3f} | LPIPS: {r['lpips']:.3f}",
        fontsize=11.5, fontweight="bold", pad=8
    )

    # Row 1: Pixel error heatmap
    im_px = axes[1, col].imshow(r["pixel_map"], cmap="inferno", vmin=0, vmax=vmax_pixel)
    axes[1, col].set_title(f"MSE: {r['mse']:.1f}  |  PSNR: {r['psnr']:.2f} dB", fontsize=10.5)

    # Row 2: SSIM error heatmap
    im_ss = axes[2, col].imshow(r["ssim_map"], cmap="magma", vmin=0, vmax=vmax_ssim)
    axes[2, col].set_title(f"SSIM Score: {r['ssim']:.4f} (higher = better)", fontsize=10.5)

    # Row 3: LPIPS spatial heatmap
    im_lp = axes[3, col].imshow(r["lpips_map"], cmap="viridis", vmin=0, vmax=vmax_lpips)
    axes[3, col].set_title(f"LPIPS Distance: {r['lpips']:.4f} (lower = better)", fontsize=10.5)

# Clean axes and add row labels on the left
for row_idx in range(4):
    axes[row_idx, 0].set_ylabel(row_labels[row_idx], fontsize=11.5, fontweight="bold", labelpad=12)
    for col_idx in range(3):
        axes[row_idx, col_idx].set_xticks([])
        axes[row_idx, col_idx].set_yticks([])

# Add one shared colorbar per heatmap row
fig.colorbar(im_px, ax=axes[1, :], fraction=0.015, pad=0.02, label="Absolute Pixel Error (0–255)")
fig.colorbar(im_ss, ax=axes[2, :], fraction=0.015, pad=0.02, label="Structural Dissimilarity (1 - SSIM)")
fig.colorbar(im_lp, ax=axes[3, :], fraction=0.015, pad=0.02, label="Perceptual Feature Distance (LPIPS)")

plt.suptitle("Where Each Quality Metric Looks: Pixel Math vs. Structure vs. Deep Perception",
             fontsize=15, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 0.94, 0.985])
plt.show()


# ====================================================================
# Notebook code cell 12
# ====================================================================
h, w = original.shape[:2]
if not USE_CUSTOM_UPLOAD:
    # Crop centered on the astronaut's face (sharp features & skin texture)
    y0, y1 = 20, 180
    x0, x1 = 150, 310
else:
    # Center crop for custom uploaded photos
    crop_size = min(h, w, 160)
    y0 = (h - crop_size) // 2
    x0 = (w - crop_size) // 2
    y1, x1 = y0 + crop_size, x0 + crop_size

fig, axes = plt.subplots(4, 4, figsize=(15, 14.5))

# Column 0: Original crop (top row) + blank explanation panels below
axes[0, 0].imshow(original[y0:y1, x0:x1])
axes[0, 0].set_title("Original Crop\n(Reference)", fontsize=11, fontweight="bold")
for r_idx, note in enumerate([
    "Reference Image\n(Zero Error)",
    "Pixel Error\n(MSE / PSNR)\n\nPenalizes every\nshifted edge",
    "SSIM Error\n(1 - SSIM)\n\nTracks local\ncontrast & structure",
    "Spatial LPIPS\n(Deep Features)\n\nIgnores 1-px shift,\ncatches blur & blocks",
]):
    if r_idx > 0:
        axes[r_idx, 0].text(0.5, 0.5, note, ha="center", va="center", fontsize=11,
                            bbox=dict(boxstyle="round,pad=0.6", facecolor="#F1F5F9", edgecolor="#CBD5E1"))
        axes[r_idx, 0].set_facecolor("white")
        for spine in axes[r_idx, 0].spines.values():
            spine.set_visible(False)

for col_idx, r in enumerate(results, start=1):
    axes[0, col_idx].imshow(r["img"][y0:y1, x0:x1])
    axes[0, col_idx].set_title(r["name"], fontsize=11, fontweight="bold")

    axes[1, col_idx].imshow(r["pixel_map"][y0:y1, x0:x1], cmap="inferno", vmin=0, vmax=vmax_pixel)
    axes[2, col_idx].imshow(r["ssim_map"][y0:y1, x0:x1], cmap="magma", vmin=0, vmax=vmax_ssim)
    axes[3, col_idx].imshow(r["lpips_map"][y0:y1, x0:x1], cmap="viridis", vmin=0, vmax=vmax_lpips)

for r_idx in range(4):
    for c_idx in range(4):
        axes[r_idx, c_idx].set_xticks([])
        axes[r_idx, c_idx].set_yticks([])

plt.suptitle("Zoomed-In Error Heatmaps: Inspecting Fine Details, Edges & JPEG Blocks",
             fontsize=14.5, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.show()
