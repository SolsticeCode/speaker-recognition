## Jika ingin kontribusi di kode
1. Tolong baca/simpan tautan ini
- Notes of Pattern Recognition Project
  
## Spesifikasi
Your project is a **real-time closed-set speaker recognition system** built with **SpeechBrain** and a pretrained **ECAPA-TDNN** model (`speechbrain/spkrec-ecapa-voxceleb`).

---

### Core Project Specifications
  
* **Task & Goal:** Closed-set speaker identification—recognizing **new live or unseen voice recordings** coming from the **exact same known group of speakers**.
* **Model & Toolkit:** Using **SpeechBrain**'s speaker embedding pipeline with **`speechbrain/spkrec-ecapa-voxceleb`**, keeping the backbone frozen or fine-tuning an **$N$-speaker classification head** (such as AAM-Softmax / AM-Softmax) rather than training from scratch or using an ASR recipe.
* **Dataset & Splitting:** A newly recorded clean dataset in **mono 16 kHz PCM WAV** format, structured around **three 20+ second recordings per speaker**, split **by whole recording/session** (never by randomly slicing a single file) so every speaker appears in train and test without room or mic leakage.
* **Training Strategy for Short Windows:** Sampling **random 1.0–1.5 second crops on the fly** (after stripping silence with VAD) from the 20+ second training files—with acoustic augmentation (noise/reverb)—so the model's pooling matches short real-time windows.
* **Real-Time Inference Pipeline:** Processing live microphone audio via a **1.0–1.5 s sliding ring buffer** (0.25–0.5 s hop), gated by **VAD** to skip silence, smoothed over consecutive windows, and guarded by a confidence threshold for unknown/non-speech rejection.
* **Evaluation Metrics:** Primarily **Top-1 Accuracy**, **Macro-F1**, and a **confusion matrix** across held-out sliding windows, optionally supplemented with **minDCF** (and EER) when evaluating pairwise/thresholded verification scores.
  
## Pipeline
In this project, **`speechbrain/spkrec-ecapa-voxceleb` acts as the core acoustic feature-to-identity engine**—converting short 1.0–1.5 second speech windows into **192-dimensional speaker embeddings** that either train a lightweight classifier head (or cosine prototype gallery) or run live predictions on streaming microphone buffers.
  
Rather than treating ECAPA-TDNN as an end-to-end black box trained from scratch, your pipeline uses it in **three distinct stages**:
  
---
  
### 1. Enrollment / Training Stage: Short-Window Feature Extractor (or Partially Fine-Tuned Backbone)
  
* **Input:** Random **1.0–1.5 second crops** (16,000–24,000 samples at 16 kHz mono) sampled on the fly from your two VAD-trimmed 20+ second training recordings per speaker, augmented with noise and room impulse responses (RIR).
* **Inside ECAPA-TDNN:**
1. SpeechBrain's feature pipeline converts each 1.0–1.5 s waveform into **80-dimensional log Mel-filterbanks** and applies per-segment mean/variance normalization.
2. The pretrained `SE-Res2Block` layers and Attentive Statistics Pooling (`ASP`) collapse the time frames into a single **192-dimensional L2-normalized vector** per crop.
  
  
* **Role of the Weights:**
* ~~**Frozen setup (For backup in case speaker count N < 5):** ECAPA-TDNN weights remain locked; the 192-d vectors are used either to compute an **averaged speaker centroid** per enrolled speaker or to train a lightweight **Linear / AAM-Softmax classification head** over your $N$ known speakers.~~
* **Partial fine-tuning setup (Selected for scope):** The lower convolutional blocks stay frozen while only the upper `SE-Res2Block`, `ASP` pooling, and $N$-class head adapt to your 1.0–1.5 s windows and recording environment.
  
  
  
### 2. Offline Evaluation Stage: Sliding-Window Benchmark
  
* **Input:** Your held-out third 20+ second recording per speaker, stepped through with a **1.0–1.5 s sliding window** (0.25–0.5 s hop) to mirror live audio.
* **ECAPA-TDNN's Role:** Generates a 192-d embedding (and class logits or cosine similarity scores against each speaker's centroid) for every active-speech window.
* **Output Verification:** You score those window-level outputs using **Top-1 Accuracy**, **Macro-F1**, and a **confusion matrix**—and optionally compute **minDCF / EER** across target vs. non-target window similarity scores to calibrate your unknown-speaker rejection threshold.
  
### 3. Real-Time Inference Stage: Low-Latency Stream Encoder
  
During live deployment, ECAPA-TDNN sits inside your audio callback loop behind a Voice Activity Detector (VAD):
  
```
[Mic Stream (16 kHz mono)]
│
▼
[1.0–1.5 s Ring Buffer] ──► [VAD Check: ≥ 60–70% speech?] ──(No)──► Skip / "Silence"
│ (Yes, every 0.25–0.5 s hop)
▼
[ECAPA-TDNN (eval / inference_mode)] ──► 192-d Embedding
│
▼
[Classifier Head / Cosine Similarity] ──► Smooth over 2–3 hops ──► Threshold Check ──► Speaker ID or "Unknown"
  
```
  
* **Zero disk I/O:** Raw `float32` PCM frames from your ring buffer go directly into `encode_batch()` (or an exported ONNX graph) without saving `.wav` files.
* **Temporal stability:** Because ECAPA-TDNN runs every **0.25–0.5 seconds** on overlapping 1.0–1.5 s windows, averaging logits or cosine scores across the last 2–3 hops prevents label flickering while keeping speaker detection latency under ~1.5 seconds.