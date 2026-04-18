# XAI Layers — PCOS Ultrasound Explanations

Small project demonstrating explainable AI (XAI) for PCOS ultrasound images using
three explanation layers:

- Layer 1 — GradCAM / EigenCAM (gradcam.py)
- Layer 2 — LIME superpixel explanations (lime_explain.ipynb)
- Layer 3 — SHAP GradientExplainer overlays (shap_colab.ipynb)

This repo runs an ensemble of 5 models (EfficientNet-B3, DenseNet121, ResNet50,
Swin-T, ConvNeXt) and produces visual explanations that highlight image regions
that support or contradict model predictions.

**Quick summary**
- Models are in `models/` (pretrained weights expected as *_best.pth).
- Example test images are in `test/` (e.g. `test/test1.webp`).
- Outputs are saved to `gradcam_output/`, `lime_output/`, and `shap_output/`.

**Main files**
- `gradcam.py` — Local script that runs all 5 models on a chosen image and
  generates side-by-side GradCAM / EigenCAM visualizations and an ensemble vote.
- `lime_explain.ipynb` — Notebook (Colab-friendly) that generates LIME
  superpixel explanations per model.
- `shap_colab.ipynb` — Notebook (Colab-friendly) that generates SHAP
  GradientExplainer overlays and saves grids and per‑model outputs.

Directory structure (important items)

```
models/             # model weights (convnext_best.pth, densenet121_best.pth, ...)
test/               # sample ultrasound images
gradcam.py
lime_explain.ipynb
shap_colab.ipynb
gradcam_output/
lime_output/
shap_output/
```

Requirements

- Python 3.8+
- PyTorch + torchvision (install according to your CUDA/CPU): https://pytorch.org
- timm
- pytorch-grad-cam (pytorch-grad-cam)
- pillow, numpy, matplotlib
- scikit-image
- lime
- shap, scipy

Suggested install (CPU example):

```bash
python -m venv .venv
source .venv/bin/activate    # macOS / Linux
\.venv\Scripts\Activate.ps1  # Windows PowerShell
pip install -U pip
pip install torch torchvision timm pytorch-grad-cam pillow numpy matplotlib scikit-image lime shap scipy
```

Note: install `torch` using the instructions on https://pytorch.org if you need
CUDA-enabled builds.

Running the code

- GradCAM / EigenCAM (local):
  - Edit `TEST_IMAGE_PATH` at the top of `gradcam.py` to point at an image in
    `test/` (or use the GUI file picker that opens when you run the script).
  - Run:
    ```bash
    python gradcam.py
    ```
  - Output: `prediction_result.png` is written and shown; also saved in
    `gradcam_output/` if you choose to move it.

- LIME (Colab or local Jupyter):
  - Open [lime_explain.ipynb](lime_explain.ipynb) in Google Colab or Jupyter.
  - On Colab, mount Google Drive and set `MODELS_DIR` to the model path on
    Drive (the notebook includes mount instructions).
  - Run cells; LIME saves `lime_result.png` (and per‑model images) to disk.
  - Tip: `NUM_SAMPLES` controls LIME perturbations — reduce for speed.

- SHAP (Colab):
  - Open [shap_colab.ipynb](shap_colab.ipynb) in Colab, mount Drive, and set
    paths. Run top-to-bottom. The notebook uses `GradientExplainer` and
    includes improvements (percentile clipping, Gaussian smoothing).

Model files

Place pretrained weights in `models/` named as follows:

- `efficientnet_best.pth`
- `densenet121_best.pth`
- `resnet50_best.pth`
- `swin_t_best.pth`
- `convnext_best.pth`

Code analysis (short)

- gradcam.py:
  - Loads each model, patches final classifier layer sizes, and loads state
    dicts from `models/`.
  - Uses `GradCAM` for CNNs (EfficientNet, DenseNet, ResNet) and `EigenCAM`
    for transformer-like models (Swin-T, ConvNeXt where appropriate).
  - Swin transformer outputs are reshaped with `swin_reshape_transform` before
    CAM computation.

- lime_explain.ipynb:
  - Colab-oriented; uses `lime_image.LimeImageExplainer` and `skimage` to
    visualize superpixels that support/contradict predictions. Expects models
    in `MODELS_DIR` (Colab Drive path by default).

- shap_colab.ipynb:
  - Uses `shap.GradientExplainer` (chosen to avoid in-place backward-hook
    issues with ResNet/DenseNet implementations) and post-processes maps with
    percentile clipping + Gaussian smoothing for better overlays.

Known notes & tips

- The notebooks are written for Google Colab (they mount Google Drive and use
  `files.upload()` or Drive paths). For local runs, set `MODELS_DIR` to the
  local `models/` path and adapt the file-picker code (they already include
  local/picker variants).
- `NUM_SAMPLES` (LIME) default value may be large; reduce to speed up
  interactive runs (e.g. 100–300).
- SHAP `BACKGROUND_SIZE` default is 50 (more stable but slower); reduce for
  quicker iterations.

Suggestions / next steps

- Add a `requirements.txt` or `environment.yml` capturing tested package
  versions and a small CLI wrapper for the notebooks (to run LIME/SHAP as
  scripts).  
- Add parameterized CLI arguments to `gradcam.py` (image path, model subset,
  output directory) to avoid editing the source for quick runs.

If you want, I can:

- generate a `requirements.txt` from the imports I found,
- add simple CLI flags to `gradcam.py`, or
- convert the notebooks into runnable Python scripts for local use.

---

README generated by an automated repo analysis.
