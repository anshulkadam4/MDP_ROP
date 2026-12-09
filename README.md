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



## Screenshots
<img width="1508" height="849" alt="Screenshot 2026-12-09 at 1 27 44 PM" src="https://github.com/user-attachments/assets/b3147512-1293-4b96-a113-f0e2366485a9" />
<img width="1505" height="770" alt="Screenshot 2026-12-09 at 1 28 09 PM" src="https://github.com/user-attachments/assets/67d8c5fe-c2ca-4725-b588-ff2df6e09d03" />
<img width="1466" height="608" alt="Screenshot 2026-12-09 at 1 28 42 PM" src="https://github.com/user-attachments/assets/209e86eb-4626-499d-8fd8-91dbf69319fb" />
<img width="1509" height="502" alt="Screenshot 2026-12-09 at 1 29 09 PM" src="https://github.com/user-attachments/assets/dfacd2e0-9129-40e4-97a5-0eb7832776d8" />
<img width="1477" height="464" alt="Screenshot 2026-12-09 at 1 29 41 PM" src="https://github.com/user-attachments/assets/734a705f-58c4-4259-887f-ec91dd5753e5" />
<img width="1493" height="442" alt="Screenshot 2026-12-09 at 1 30 01 PM" src="https://github.com/user-attachments/assets/5eda1e66-c663-46e1-8add-556b693a9b47" />
<img width="1482" height="456" alt="Screenshot 2026-12-09 at 1 30 26 PM" src="https://github.com/user-attachments/assets/bc5b5e1f-ccaa-4c07-a6c6-a3e75f72a59b" />
<img width="1494" height="350" alt="Screenshot 2026-12-09 at 1 30 47 PM" src="https://github.com/user-attachments/assets/33d719aa-46e3-4793-902c-9d098350d1a6" />

