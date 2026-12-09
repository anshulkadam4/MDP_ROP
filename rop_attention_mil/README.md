# Attention-Based Multiple Instance Learning for ROP Screening

A local university research prototype for fundus-image preprocessing, patch
quality measurements, and an attention-based multiple instance learning (MIL)
architecture demonstration.

## Current implementation

- Local JPEG/JPG/PNG upload validation and RGB conversion.
- Preliminary retinal field-of-view heuristic, fitted 768 × 768 canvas, and a
  4 × 4 grid of 192 × 192 patches with source coordinates and eligibility.
- Heuristic per-patch sharpness, glare, coverage, and combined quality metrics.
- TorchVision MobileNetV2 patch encoder, gated quality-aware attention pooling,
  and placeholder stage, plus-disease, and zone heads.
- Streamlit research demo for inspecting image preprocessing and patch metrics,
  plus a separate forward pass using synthetic tensors and untrained weights.

The retinal field and quality calculations are preliminary engineering methods,
not clinically validated segmentation or quality grading. The MIL model is
untrained; its attention and task logits are demonstrations, not ROP predictions.
No dataset or sample image is bundled, and the app processes uploaded image
content locally without calling external services.

## Requirements

Python 3.11 or newer. PyTorch and TorchVision are installed from `requirements.txt`.
ImageNet weights are disabled by default. If explicitly enabled, the encoder only
uses a supplied local checkpoint or an existing TorchVision cache; it does not
download weights.

## Create an environment and install dependencies

Run these commands from the `rop_attention_mil` project directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run the Streamlit demonstration

From the same project directory, with the virtual environment activated:

```bash
python -m streamlit run app.py
```

Streamlit prints a local address in the terminal. Open that address in a browser,
upload a JPG/JPEG/PNG fundus image, and use **Run dummy forward pass** under the
MIL architecture section to see illustrative attention weights. The dummy pass
is separate from the uploaded image and uses randomly initialized parameters.

## Run tests

```bash
python -m pytest
```

The tests cover image loading and preprocessing, quality metrics, the MIL model,
and local upload/demo helpers.

## Project layout

- `app.py`: Streamlit layout and presentation.
- `src/research_demo.py`: upload decoding, analysis orchestration, visualizations,
  and deterministic dummy model pass.
- `src/preprocessing/`: image loading, retinal field estimation, and patch
  generation.
- `src/quality/quality_metrics.py`: configurable, non-clinical patch metrics.
- `src/models/`: MobileNetV2 encoder, quality-aware gated MIL, and task heads.
- `tests/`: unit tests for implemented modules.
- `data/sample_images/`, `outputs/`: local storage locations; currently empty.
