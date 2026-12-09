# Attention-Based Multiple Instance Learning for ROP Screening

A local university research prototype for fundus-image preprocessing, patch
quality measurements, and an attention-based multiple instance learning (MIL)
architecture demonstration. The implementation lives in [`rop_attention_mil/`](rop_attention_mil/).

## Current status

The project includes local JPG/JPEG/PNG upload validation, preliminary retinal
field estimation, aspect-preserving patch generation, heuristic per-patch
quality measurements, a TorchVision MobileNetV2 encoder, gated quality-aware
attention, task-specific output heads, and a Streamlit demonstration.

The retinal field and quality methods are preliminary engineering heuristics,
not clinically validated models. The MIL architecture is untrained. Its
attention weights and raw task logits are illustrative outputs, not ROP
predictions or diagnostic results. No datasets or sample images are included.
The demo processes images locally and does not send them to external services.

## Run the app

Requires Python 3.11 or newer. From the repository root:

```bash
cd rop_attention_mil
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.
Upload a JPG, JPEG, or PNG image to inspect preprocessing and patch metrics.
The separate MIL section can run a dummy forward pass with random, untrained
weights; this does not process the uploaded image.

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run tests

From the repository root:

```bash
cd rop_attention_mil
python -m pytest
```

See [`rop_attention_mil/README.md`](rop_attention_mil/README.md) for module
details and setup notes.
