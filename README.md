# Real-Time Closed-Set Speaker Identification (SpeechBrain ECAPA-TDNN)

A modular end-to-end closed-set speaker identification pipeline using [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (192-d L2-normalized ECAPA-TDNN embeddings), Silero VAD gating, anti-leakage session splitting, and real-time 1.5-second circular ring-buffer microphone inference.

## Repository Structure

```text
speaker-id-ecapa/
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── audio_utils.py      # 16 kHz mono WAV / float32 tensor I/O & Silero VAD wrapper
    ├── prepare_data.py     # Audio standardization, VAD trimming, session split & CSV manifests
    ├── dataset.py          # PyTorch Dataset: VAD-stripped speech + random 1.5s crops & aug
    ├── model.py            # ECAPA-TDNN extractor, centroid / AAM-Softmax / linear heads, predict_window()
    ├── evaluate.py         # 1.5s sliding-window (0.5s hop) evaluation: Acc, Macro-F1, CM, EER, minDCF
    ├── export_production.py# Stage 2 full-data export merging train.csv + test.csv -> production_model.pt
    └── stream.py           # Real-time 1.5s circular ring buffer + VAD + 3-hop smoothed mic inference
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Linux audio note:** `sounddevice` requires PortAudio (`sudo apt-get install -y libportaudio2` on Ubuntu/Debian).

## Step-by-Step Pipeline

### 1. Prepare Dataset & Split Manifests (Anti-Leakage)

Place three 20+ second recordings per speaker under `data/raw/<speaker_id>/`:

- `session1.wav` and `session2.wav` → assigned to `train.csv`
- `session3.wav` → assigned to `test.csv`

Run preparation (standardizes to 16 kHz, mono, 16-bit PCM WAV and trims silence via Silero VAD):

```bash
python -m src.prepare_data
```

Or generate synthetic 22-second demo recordings for 4 speakers to smoke-test immediately:

```bash
python -m src.prepare_data --generate-synthetic-demo
```

This creates `data/manifests/train.csv` and `data/manifests/test.csv` with columns `utt_id,speaker_id,wav_path,duration`.

### 2. Enroll Speakers / Train Short-Window Head

**Option A — Fast frozen-embedding centroid baseline** (averaged L2-normalized 1.5s crop embeddings + cosine similarity):

```bash
python -m src.model --mode centroid --crops-per-utt 20 --output checkpoints/speaker_id.pt
```

**Option B — Discriminative AAM-Softmax (or Linear) head on 1.5s crops** with optional noise & reverb augmentation:

```bash
python -m src.model --mode aam_softmax --epochs 15 --crops-per-utt 20 --augment --output checkpoints/speaker_id.pt
```

### 3. Offline Sliding-Window Evaluation & Threshold Calibration (Stage 1)

Evaluates `data/manifests/test.csv` using a 1.5-second window and 0.5-second hop, skipping windows with `<60%` active speech via Silero VAD. Computes Top-1 Accuracy, Macro-F1, Confusion Matrix, EER, and minDCF across target vs. non-target trials:

```bash
python -m src.evaluate --checkpoint checkpoints/speaker_id.pt --update-threshold mindcf
```

(`--update-threshold eer` or `--update-threshold mindcf` writes the calibrated `"Unknown"` rejection threshold back into the checkpoint.)

### 4. Export Full-Data Production Model (Stage 2)

After offline evaluation and threshold calibration are complete, build the final deployment checkpoint using **all** available recordings per speaker (`train.csv` + `test.csv` merged in memory, i.e., `session1`, `session2`, and `session3`) without overwriting `checkpoints/speaker_id.pt` or modifying the CSV split files:

```bash
python -m src.export_production \
  --mode centroid \
  --eval-checkpoint checkpoints/speaker_id.pt \
  --output checkpoints/production_model.pt
```

*(For AAM-Softmax with augmentation, pass `--mode aam_softmax --epochs 15 --crops-per-utt 20 --augment`.)*

### 5. Real-Time Microphone Inference

List available audio devices:

```bash
python -m src.stream --list-devices
```

Run live 16 kHz mono microphone inference (1.5s circular ring buffer, 0.5s hop, zero disk I/O, Silero VAD `<60%` speech gating, 3-hop EMA or majority-vote smoothing):

```bash
python -m src.stream --checkpoint checkpoints/production_model.pt --smoothing ema
```

You can also test the exact ring-buffer streaming loop on a test WAV file without a microphone:

```bash
python -m src.stream --checkpoint checkpoints/production_model.pt --simulate-wav data/processed/spk_01/session3.wav
```

## Programmatic Window Inference API

```python
from src.audio_utils import load_wav_16k
from src.model import SpeakerIdentifier

identifier = SpeakerIdentifier.load("checkpoints/speaker_id.pt")
window = load_wav_16k("data/processed/spk_01/session3.wav")[:24000]
result = identifier.predict_window(window)
# {"speaker_id": "spk_01" | "Unknown" | "Silence", "confidence": float, "scores": {...}}
```
