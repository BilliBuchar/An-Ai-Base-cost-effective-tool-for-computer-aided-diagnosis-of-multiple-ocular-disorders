import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import random
from skimage.feature import hog
from skimage import exposure

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
dataset_path    = r"C:\Users\MANGALAM TRIPATHI\Downloads\archive3_extracted\dataset"
ALLOWED_CLASSES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
OUTPUT_DIR      = r"C:\Users\MANGALAM TRIPATHI\Downloads\report_outputs"
IMG_H, IMG_W    = 224, 224

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# THEME — White / Light
# ─────────────────────────────────────────────────────────────
BG_FIGURE   = "#FFFFFF"   # overall figure background
BG_PANEL    = "#F0F4F8"   # image panel background
SPINE_COLOR = "#CBD5E1"   # border around each panel
TITLE_COLOR = "#1E293B"   # main figure title
LABEL_IN    = "#1D4ED8"   # "Input Image" label color  (blue)
LABEL_SEG   = "#DC2626"   # "Segmented Output" label   (red)
LABEL_HOG   = "#7C3AED"   # "HOG Feature Map" label    (purple)

# ─────────────────────────────────────────────────────────────
# LOAD 1 SAMPLE PER CLASS
# ─────────────────────────────────────────────────────────────
def load_one_sample(dataset_path, classes):
    samples = {}
    for cls in classes:
        cls_path = os.path.join(dataset_path, cls)
        if not os.path.exists(cls_path):
            print(f"⚠  Folder not found: {cls_path}")
            continue
        all_imgs = [f for f in os.listdir(cls_path)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        if not all_imgs:
            print(f"⚠  No images in: {cls_path}")
            continue
        fname = random.choice(all_imgs)
        img   = cv2.imread(os.path.join(cls_path, fname))
        img   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img   = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        samples[cls] = (fname, img)
        print(f"✅ {cls}: {fname}")
    return samples

print("Loading samples...\n")
samples = load_one_sample(dataset_path, ALLOWED_CLASSES)

# ─────────────────────────────────────────────────────────────
# SEGMENTATION
# ─────────────────────────────────────────────────────────────
def segment_fundus(img_rgb):
    green    = img_rgb[:, :, 1]
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    blurred  = cv2.GaussianBlur(enhanced, (5, 5), 0)
    _, otsu_mask = cv2.threshold(blurred, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_clean = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN,  kernel)
    mask_3ch   = cv2.merge([mask_clean, mask_clean, mask_clean])
    segmented  = cv2.bitwise_and(img_rgb, mask_3ch)
    return segmented

# ─────────────────────────────────────────────────────────────
# FEATURE EXTRACTION — HOG
# ─────────────────────────────────────────────────────────────
def extract_hog(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, hog_image = hog(
        gray, orientations=9,
        pixels_per_cell=(16, 16), cells_per_block=(2, 2),
        visualize=True, feature_vector=True
    )
    hog_image = exposure.rescale_intensity(hog_image, in_range=(0, 10))
    return hog_image

# ─────────────────────────────────────────────────────────────
# HELPER — styled axes
# ─────────────────────────────────────────────────────────────
def style_ax(ax, image, title, label_color, cmap=None):
    ax.set_facecolor(BG_PANEL)
    ax.imshow(image, cmap=cmap)
    ax.set_title(title, color=label_color, fontsize=11,
                 fontweight='bold', pad=8, fontfamily='DejaVu Sans')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(SPINE_COLOR)
        spine.set_linewidth(1.5)

# ─────────────────────────────────────────────────────────────
# GENERATE & SAVE FIGURES
# ─────────────────────────────────────────────────────────────
for cls_name in ALLOWED_CLASSES:
    if cls_name not in samples:
        continue

    fname, img = samples[cls_name]
    cls_title  = cls_name.replace('_', ' ').title()

    segmented = segment_fundus(img)
    hog_img   = extract_hog(img)

    # ── Figure A: Segmentation ─────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2),
                             facecolor=BG_FIGURE)
    fig.suptitle(f"Segmentation  —  {cls_title}",
                 color=TITLE_COLOR, fontsize=14, fontweight='bold',
                 y=1.02, fontfamily='DejaVu Sans')

    style_ax(axes[0], img,       "Input Image  (224×224)",      LABEL_IN)
    style_ax(axes[1], segmented, "Segmented Output  (224×224)", LABEL_SEG)

    # subtle divider line between panels
    fig.subplots_adjust(wspace=0.06, left=0.02, right=0.98,
                        top=0.92, bottom=0.04)

    path_a = os.path.join(OUTPUT_DIR, f"segmentation_{cls_name}.png")
    plt.savefig(path_a, dpi=150, bbox_inches='tight', facecolor=BG_FIGURE)
    plt.close()
    print(f"✅ Saved: segmentation_{cls_name}.png")

    # ── Figure B: Feature Extraction ──────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2),
                             facecolor=BG_FIGURE)
    fig.suptitle(f"Feature Extraction (HOG)  —  {cls_title}",
                 color=TITLE_COLOR, fontsize=14, fontweight='bold',
                 y=1.02, fontfamily='DejaVu Sans')

    style_ax(axes[0], img,     "Input Image  (224×224)",    LABEL_IN)
    style_ax(axes[1], hog_img, "HOG Feature Map  (224×224)", LABEL_HOG,
             cmap='inferno')

    fig.subplots_adjust(wspace=0.06, left=0.02, right=0.98,
                        top=0.92, bottom=0.04)

    path_b = os.path.join(OUTPUT_DIR, f"features_{cls_name}.png")
    plt.savefig(path_b, dpi=150, bbox_inches='tight', facecolor=BG_FIGURE)
    plt.close()
    print(f"✅ Saved: features_{cls_name}.png")

# ─────────────────────────────────────────────────────────────
print("\n✅ ALL DONE!")
print(f"Output folder: {OUTPUT_DIR}")
print("\nFiles saved:")
for cls in ALLOWED_CLASSES:
    print(f"  segmentation_{cls}.png  |  features_{cls}.png")