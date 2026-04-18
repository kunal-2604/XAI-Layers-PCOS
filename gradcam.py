# ═══════════════════════════════════════════════════════════════
# predict.py  —  XAI Layer 1 : GradCAM / EigenCAM
#
# Runs all 5 models on a single image and produces:
#   • Side-by-side GradCAM / EigenCAM heatmaps
#   • Ensemble vote
#   • prediction_result.png
#
# CAM strategy:
#   CNN models  (EfficientNet, DenseNet, ResNet) → GradCAM
#   Swin-T      → EigenCAM  on attn.proj  (B,49,C) → reshape (B,C,7,7)
#   ConvNeXt    → EigenCAM  on conv_dw    (B,C,H,W) — no reshape needed
#
# Run : python predict.py
# ═══════════════════════════════════════════════════════════════
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import tkinter as tk
from tkinter import filedialog
import timm
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
from pathlib import Path

# ── Config ────────────────────────────────────────────────────
MODELS_DIR  = "models"
CLASS_NAMES = ["Normal", "PCOS"]
NUM_CLASSES = len(CLASS_NAMES)
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Path to image in test folder — change this manually for each image
TEST_IMAGE_PATH = "test/test1.webp"
MODEL_REGISTRY = [
    ("EfficientNet-B3", "efficientnet", "torchvision", None),
    ("DenseNet121",     "densenet121",  "torchvision", None),
    ("ResNet50",        "resnet50",     "torchvision", None),
    ("Swin-T",          "swin_t",       "timm",        "swin_tiny_patch4_window7_224"),
    ("ConvNeXt-Tiny",   "convnext",     "timm",        "convnext_tiny"),
]

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ── Reshape transforms ────────────────────────────────────────
def swin_reshape_transform(tensor):
    B, N, C = tensor.shape
    H = W = int(N ** 0.5)
    return tensor.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

# ConvNeXt conv_dw → already (B,C,H,W), no reshape needed


# ── Model loader ──────────────────────────────────────────────
def load_model(display_name, pth_stem, source, timm_name):
    pth = Path(MODELS_DIR) / f"{pth_stem}_best.pth"
    if not pth.exists():
        print(f"  ⚠  Skipping {display_name} — {pth} not found")
        return None, None, None, None

    reshape_transform = None
    cam_class         = GradCAM

    if source == "timm":
        m         = timm.create_model(timm_name, pretrained=False, num_classes=NUM_CLASSES)
        cam_class = EigenCAM
        if "swin" in timm_name:
            target_layer      = [m.layers[-1].blocks[-1].attn.proj]
            reshape_transform = swin_reshape_transform
        else:
            target_layer      = [m.stages[-1].blocks[-1].conv_dw]
            reshape_transform = None

    elif pth_stem == "efficientnet":
        m = models.efficientnet_b3(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
        target_layer = [m.features[-1]]

    elif pth_stem == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, NUM_CLASSES)
        target_layer = [m.features.denseblock4]

    elif pth_stem == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
        target_layer = [m.layer4[-1]]

    m.load_state_dict(torch.load(pth, map_location=DEVICE))
    m = m.to(DEVICE).eval()
    print(f"  ✅ {display_name} loaded  ({pth.stat().st_size / 1e6:.1f} MB)")
    return m, target_layer, cam_class, reshape_transform


# ── File picker ───────────────────────────────────────────────
def pick_image():
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select an ultrasound image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp")]
    )
    root.destroy()
    return path


# ── Inference + CAM ───────────────────────────────────────────
def run_model(model, target_layer, input_t, img_np,
              cam_class=GradCAM, reshape_transform=None):
    with torch.no_grad():
        out   = model(input_t)
        probs = torch.softmax(out, dim=1)[0].cpu().numpy()
        pred  = CLASS_NAMES[int(out.argmax(1).item())]
        conf  = float(probs.max())

    cam = cam_class(model=model, target_layers=target_layer,
                    reshape_transform=reshape_transform)
    grayscale_cam = cam(input_tensor=input_t)[0]
    visualization = show_cam_on_image(img_np.astype(np.float32),
                                      grayscale_cam, use_rgb=True)
    return pred, conf, probs, visualization


# ── Plot ──────────────────────────────────────────────────────
def plot_results(img_path, img_np, results, majority, vote_counts):
    n = len(results)
    fig = plt.figure(figsize=((n + 1) * 3.8, 11), facecolor="#0f1117")
    gs  = gridspec.GridSpec(3, n + 1, height_ratios=[3, 2.2, 1.4],
                            hspace=0.45, wspace=0.28,
                            left=0.04, right=0.97, top=0.92, bottom=0.04)

    label_color  = {"Normal": "#4ade80", "PCOS": "#f87171"}
    accent       = "#38bdf8"
    bg_card      = "#1e2130"
    text_primary = "#e2e8f0"
    text_muted   = "#94a3b8"

    def style_ax(ax, bg=bg_card):
        ax.set_facecolor(bg)
        for spine in ax.spines.values(): spine.set_edgecolor("#2d3348")
        ax.tick_params(colors=text_muted, labelsize=8)

    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(img_np); ax_orig.axis("off")
    ax_orig.set_title("Original\nUltrasound", color=text_primary, fontsize=10, fontweight="bold", pad=6)
    ax_orig.add_patch(plt.Rectangle((0,0),1,1,fill=False,edgecolor=accent,linewidth=2,transform=ax_orig.transAxes))

    for col, (disp, _, pred, conf, probs, viz) in enumerate(results, start=1):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(viz); ax.axis("off")
        c = label_color.get(pred, accent)
        ax.set_title(f"{disp}\n{pred}  {conf:.1%}", color=c, fontsize=9, fontweight="bold", pad=6)
        ax.add_patch(plt.Rectangle((0,0),1,1,fill=False,edgecolor=c,linewidth=2,transform=ax.transAxes))

    ax_ens = fig.add_subplot(gs[1, 0]); style_ax(ax_ens); ax_ens.axis("off")
    ens_color = label_color.get(majority, accent)
    ax_ens.text(0.5, 0.78, "ENSEMBLE VOTE", ha="center", va="center", color=text_muted, fontsize=8, fontweight="bold", transform=ax_ens.transAxes)
    ax_ens.text(0.5, 0.48, majority, ha="center", va="center", color=ens_color, fontsize=20, fontweight="bold", transform=ax_ens.transAxes)
    ax_ens.text(0.5, 0.20, f"PCOS {vote_counts.get('PCOS',0)} — Normal {vote_counts.get('Normal',0)}  ({n} models)",
                ha="center", va="center", color=text_muted, fontsize=8, transform=ax_ens.transAxes)
    ax_ens.add_patch(plt.Rectangle((0.05,0.05),0.9,0.9,fill=False,edgecolor=ens_color,linewidth=2.5,transform=ax_ens.transAxes,linestyle="--"))

    bar_colors = {"Normal": "#4ade80", "PCOS": "#f87171"}
    for col, (disp, _, pred, conf, probs, _) in enumerate(results, start=1):
        ax = fig.add_subplot(gs[1, col]); style_ax(ax)
        bars = ax.bar(CLASS_NAMES, probs,
                      color=[bar_colors.get(c, accent) for c in CLASS_NAMES], width=0.5, zorder=2)
        ax.set_ylim(0, 1.15); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.grid(True, color="#2d3348", zorder=0); ax.set_axisbelow(True)
        ax.tick_params(axis="x", colors=text_primary, labelsize=8)
        ax.tick_params(axis="y", colors=text_muted,   labelsize=7)
        for bar, p in zip(bars, probs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.03,
                    f"{p:.1%}", ha="center", va="bottom", color=text_primary, fontsize=8, fontweight="bold")
        ax.set_title("Class Probability", color=text_muted, fontsize=8, pad=4)

    ax_tbl = fig.add_subplot(gs[2, :]); style_ax(ax_tbl, bg="#161926"); ax_tbl.axis("off")
    col_labels = ["Model", "Prediction", "Confidence"] + CLASS_NAMES
    col_x      = [0.02, 0.22, 0.38] + [0.55 + i*0.14 for i in range(NUM_CLASSES)]
    for cx, lbl in zip(col_x, col_labels):
        ax_tbl.text(cx, 0.88, lbl.upper(), color=accent, fontsize=8, fontweight="bold",
                    transform=ax_tbl.transAxes, va="top")
    ax_tbl.plot([0.01, 0.99], [0.72, 0.72], color="#2d3348", linewidth=1,
                transform=ax_tbl.transAxes, clip_on=False)
    row_ys = np.linspace(0.60, 0.05, len(results))
    for ry, (disp, _, pred, conf, probs, _) in zip(row_ys, results):
        c = label_color.get(pred, accent)
        vals    = [disp, pred, f"{conf:.1%}"] + [f"{p:.1%}" for p in probs]
        colors_ = [text_primary, c, text_primary] + [text_primary] * NUM_CLASSES
        for cx, val, vc in zip(col_x, vals, colors_):
            ax_tbl.text(cx, ry, val, color=vc, fontsize=8.5,
                        transform=ax_tbl.transAxes, va="center")

    fig.suptitle(f"PCOS Ultrasound Analysis  ·  {Path(img_path).name}",
                 color=text_primary, fontsize=13, fontweight="bold", y=0.97)
    out_path = "prediction_result.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\n📊 Layer 1 plot saved → {out_path}")
    plt.show()


# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  XAI LAYER 1 — GradCAM / EigenCAM")
    print(f"  PCOS Ultrasound Predictor — 5 Model Ensemble")
    print(f"{'='*60}")
    print(f"  Device  : {DEVICE}")
    print(f"  CAM     : GradCAM (CNNs) | EigenCAM (Transformers)")
    print(f"{'='*60}\n")

    print(f"📂 Using image path from TEST_IMAGE_PATH: {TEST_IMAGE_PATH}")
    img_path = TEST_IMAGE_PATH
    if not img_path:
        print("No image path set. Exiting."); exit()
    if not Path(img_path).exists():
        print(f"No image found at {img_path}. Exiting."); exit()
    print(f"Selected : {img_path}\n")

    img_pil = Image.open(img_path).convert("RGB")
    img_np  = np.array(img_pil.resize((224, 224))) / 255.0
    input_t = tf(img_pil).unsqueeze(0).to(DEVICE)

    print("Loading models...\n")
    results = []

    for display_name, pth_stem, source, timm_name in MODEL_REGISTRY:
        model, target_layer, cam_class, reshape_transform = load_model(
            display_name, pth_stem, source, timm_name)
        if model is None: continue

        pred, conf, probs, viz = run_model(
            model, target_layer, input_t, img_np,
            cam_class=cam_class, reshape_transform=reshape_transform)
        results.append((display_name, pth_stem, pred, conf, probs, viz))
        cam_tag = "EigenCAM" if cam_class is EigenCAM else "GradCAM "
        print(f"  [{cam_tag}] {display_name:<18} →  {pred:<8}  ({conf:.1%})")
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    if not results:
        print("\n❌ No model .pth files found in models/"); exit()

    votes       = [r[2] for r in results]
    vote_counts = {cls: votes.count(cls) for cls in CLASS_NAMES}
    majority    = max(vote_counts, key=vote_counts.get)

    print(f"\n{'─'*60}")
    print(f"  {'MODEL':<18} {'PRED':<10} {'CONF':<10}", end="")
    for cls in CLASS_NAMES: print(f"  {cls:<9}", end="")
    print(f"\n{'─'*60}")
    for display_name, _, pred, conf, probs, _ in results:
        print(f"  {display_name:<18} {pred:<10} {conf:<10.1%}  {'  '.join(f'{p:.1%}' for p in probs)}")
    print(f"{'─'*60}")
    print(f"\n  🗳  Ensemble → {majority}  "
          f"(PCOS: {vote_counts.get('PCOS',0)}, Normal: {vote_counts.get('Normal',0)})\n")

    plot_results(img_path, img_np, results, majority, vote_counts)
    print("\n✅ Layer 1 complete. Next → python lime_explain.py")
    