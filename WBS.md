## WBS

A deliverable-based Work Breakdown Structure (WBS) organizes the project across parallel tracks so a 5-person team can build the data pipeline, ECAPA-TDNN model, real-time audio engine, and evaluation suite simultaneously without blocking each other.

### Team Role Allocation (5 Members)

* **Gunawan Dutayama Kesuma (M1) — Project Lead & Integration Engineer:** System architecture, repository/environment setup, end-to-end integration, and final demo/reporting.
* **Ahmad Ghatfaan (M2) — Audio & Dataset Engineer:** Recording protocol, 16 kHz mono WAV standardization, session-based splits, and Voice Activity Detection (VAD) trimming.
* **Muhammad Dzaky Alif (M3) — ML Modeling & Training Engineer:** SpeechBrain `spkrec-ecapa-voxceleb` setup, on-the-fly 1.0–1.5 s cropping, acoustic augmentation, and classifier/fine-tuning experiments.
* **Ridho Toyyib Al-Amin (M4) — Real-Time Streaming Engineer:** Live microphone ring buffer (`1.0–1.5 s` window, `0.25–0.5 s` hop), streaming VAD gating, score smoothing, and low-latency inference optimization.
* **Syarif Ahmad Al-Bukhori (M5) — Evaluation & QA Engineer:** Sliding-window offline benchmark, Top-1 Accuracy / Macro-F1 / confusion matrix suite, `minDCF` / EER threshold calibration, and live testing.

---

### Work Breakdown Structure (WBS)

| WBS ID | Phase / Work Package | Deliverable / Task Breakdown | Lead (Support) | Vibe-Coded Estimate | Estimate Rationale |
| --- | --- | --- | --- | --- | --- |
| **1.0** | **Project Initiation & Architecture** | **Approved system blueprint & reproducible environment** | **M1** (All) | — | — |
| 1.1 | Requirements & Scope Lock | Define target speaker count ($N$), latency budget (`< 1.5 s`), and unknown-speaker rejection policy. | M1 (M4, M5) | **1.5 hrs** | Quick team alignment on speaker count $N$, latency, and unknown rejection rule. |
| 1.2 | Environment & Repo Setup | Configure Python, PyTorch, SpeechBrain, `torchaudio`, and audio I/O (`sounddevice`) dependencies; lock `speechbrain/spkrec-ecapa-voxceleb` checkpoint. | M1 (M3, M4) | **2.0 hrs** | Setup scripts are quick to generate, but audio backend and dependency conflicts still require debugging. |
| 1.3 | Data & Interface Contracts | Standardize manifest schema (CSV/JSON) and tensor shapes (`[batch, samples]` at 16 kHz mono) between data, model, and streaming modules. | M1 (M2, M3, M4) | **1.5 hrs** | Agreeing on manifest columns and tensor shapes prevents incompatible modules. |
| **2.0** | **Dataset Collection & Preprocessing** | **Clean, leak-free 16 kHz mono WAV dataset & manifests** | **M2** (M1, M5) | — | — |
| 2.1 | Recording Protocol & Capture | Record **three 20+ second clips per speaker** across distinct sessions/mic distances to prevent session overfitting. | M2 (All) | **5.0–7.0 hrs** | Scheduling speakers and recording across separate sessions and positions are manual tasks. |
| 2.2 | Audio Standardization | Batch-convert recordings to **16 kHz, 1-channel (mono), 16-bit PCM WAV** and run automated duration/clipping checks. | M2 | **1.5 hrs** | Generate conversion and quality-check scripts, then verify the results. |
| 2.3 | VAD Silence Trimming | Apply VAD (e.g., Silero VAD) to strip leading/trailing and long mid-recording pauses so random crops contain active speech. | M2 (M4) | **2.0 hrs** | Implement VAD trimming and spot-check that speech is not clipped. |
| 2.4 | Session-Aware Split & Manifests | Assign **2 full files/speaker to Train** and **1 held-out file/speaker to Test**; generate leakage-free train/val/test manifests. | M2 (M5) | **1.5 hrs** | Generate manifests and manually audit for session leakage. |
| **3.0** | **ECAPA-TDNN Training & Optimization** | **Trained closed-set speaker model & calibrated weights** | **M3** (M1, M2) | — | — |
| 3.1 | On-the-Fly Short-Crop Loader | Implement PyTorch/SpeechBrain dataset loader sampling random **1.0–1.5 s crops** per step from the 20+ s training files. | M3 (M2) | **2.5 hrs** | Implement the dataset cropper and verify tensor shapes and sample rates. |
| 3.2 | Acoustic Augmentation Pipeline | Add on-the-fly RIR reverberation, background noise (10–20 dB SNR), and slight speed perturbation (`0.95x–1.05x`) to clean clips. | M3 | **2.5 hrs** | Integrate RIR, background noise, and speed perturbation without slowing data loading. |
| 3.3 | Frozen Embedding Baseline | Extract 192-d L2-normalized embeddings from `spkrec-ecapa-voxceleb` and build cosine-centroid & linear classifier baselines. | M3 (M5) | **2.5 hrs** | Implement embedding extraction and establish a working baseline. |
| 3.4 | Classifier Head / Partial Fine-Tuning | Train $N$-speaker **AAM-Softmax / AM-Softmax** head (and test unfreezing upper `SE-Res2Block` + `ASP` layers if beneficial). | M3 | **4.5–6.5 hrs** | Resolve recipe/configuration issues, run experiments, and check for overfitting. |
| 3.5 | Inference Export | Export final feature extractor + ECAPA-TDNN + classifier head (TorchScript / ONNX or optimized `inference_mode` checkpoint). | M3 (M4) | **1.5–2.0 hrs** | Export the model and verify outputs against the training version. |
| **4.0** | **Real-Time Streaming Pipeline** | **Live microphone speaker identification application** | **M4** (M1, M3) | — | — |
| 4.1 | Audio Capture & Ring Buffer | Build non-blocking 16 kHz mono audio stream with a **1.0–1.5 s circular buffer** stepping every **0.25–0.5 s**. | M4 | **3.0 hrs** | Implement capture and tune device selection and buffer sizing on the target OS. |
| 4.2 | Streaming VAD Gate | Integrate frame-level VAD to skip inference whenever active speech in the current window falls below **60–70%**. | M4 (M2) | **2.0 hrs** | Integrate frame-level VAD and the speech-ratio gate with the circular buffer. |
| 4.3 | Zero-Disk-I/O Inference Engine | Feed live `float32` PCM buffers directly into ECAPA-TDNN and measure per-hop latency (`< 50 ms` target). | M4 (M3) | **3.0–4.0 hrs** | Integrate live inference and profile per-hop latency. |
| 4.4 | Smoothing & Unknown Rejection | Implement 2–3 hop Exponential Moving Average (EMA) / majority vote plus confidence thresholding for `"Unknown"` / `"Silence"`. | M4 (M5) | **2.0–3.0 hrs** | Tune smoothing and confidence thresholds to prevent label flicker. |
| **5.0** | **Evaluation, Calibration & QA** | **Benchmark report, threshold settings & live validation** | **M5** (M3, M4) | — | — |
| 5.1 | Sliding-Window Offline Benchmark | Evaluate held-out 20+ s test files using **1.0–1.5 s sliding windows** (`0.25–0.5 s` hop) to mirror streaming conditions. | M5 (M3) | **2.5 hrs** | Implement the offline sliding-window evaluation harness. |
| 5.2 | Closed-Set Classification Metrics | Compute **Top-1 Accuracy**, **Macro-F1**, and **Confusion Matrix**; identify easily confused speaker pairs. | M5 | **1.5 hrs** | Compute standard metrics and summarize speaker-pair errors. |
| 5.3 | Verification & Threshold Calibration | Build target vs. non-target window trial pairs to compute **minDCF** and **EER**, locking the optimal `"Unknown"` rejection threshold. | M5 (M4) | **2.5 hrs** | Construct trial pairs and sweep thresholds for minDCF and EER. |
| 5.4 | Live End-to-End Stress Testing | Test live mic switching between speakers, background noise, silence, and non-enrolled impostor voices. | M5 (M1, M4) | **3.5–4.5 hrs** | Manually test speaker handoffs, noise, silence, and impostor voices. |
| **6.0** | **Deployment & Project Handover** | **Packaged demo, documentation & final presentation** | **M1** (All) | — | — |
| 6.1 | System Integration & CLI/UI Wrapper | Merge data, model, evaluation, and real-time inference scripts into a clean CLI or lightweight live status display. | M1 (M4) | **3.5–4.5 hrs** | Integrate modules and resolve interface mismatches. |
| 6.2 | Technical Documentation & Report | Document dataset splits, model hyperparameters, offline/online metrics, and setup instructions. | M1 (M2, M3, M5) | **2.5–3.5 hrs** | Draft documentation and report from project results, then review and polish. |

---

### Suggested Execution Timeline (4-Week Sprint View)

* **Week 1:** WBS **1.0** (Architecture & Repo) + WBS **2.0** (Record & clean all `3 × 20+ s` WAV files per speaker).
* **Week 2:** WBS **3.1–3.3** (1.5 s crop loader + frozen ECAPA baseline) in parallel with WBS **4.1–4.2** (Ring buffer + VAD gate) and WBS **5.1** (Offline sliding-window harness).
* **Week 3:** WBS **3.4–3.5** (AAM-Softmax training/fine-tuning & export) + WBS **4.3–4.4** (Live model integration & smoothing) + WBS **5.2–5.3** (Accuracy, Macro-F1 & `minDCF` calibration).
* **Week 4:** WBS **5.4** (Live multi-speaker & impostor QA) + WBS **6.0** (Packaging, documentation & final demo).

### Vibe-Coding Effort

With AI-assisted ("vibe") coding, total engineering effort for this 5-person project drops from roughly 110–140 traditional hours to **~62–82 hours total** (about **12–17 hours per person** over a 3–4 week sprint).

Vibe coding compresses boilerplate and script generation by roughly 40–55%, **but it does not compress physical voice recording, hardware mic debugging, SpeechBrain dependency/tensor-shape troubleshooting, or live end-to-end QA**. Those remain the main time sinks.

---

### Estimated Work Hours by Person (Summary)

| Team Member | Primary Focus | Vibe-Coded Hours | Traditional Hours (Ref) | Where Time Actually Goes |
| --- | --- | --- | --- | --- |
| **M1 — Lead & Integration** | Repo setup, interface contracts, merging branches, demo/docs | **12–15 hrs** | 22–26 hrs | Fixing mismatched tensor/manifest interfaces across teammates' AI-generated modules |
| **M2 — Audio & Dataset** | Recording `3 × 20+ s` per speaker, 16 kHz WAV conversion, VAD, splits | **13–17 hrs** | 18–22 hrs | Physical recording coordination (cannot be sped up by AI) + verifying zero session leakage |
| **M3 — ML & Training** | `spkrec-ecapa-voxceleb` loader, 1.5 s crop sampler, augmentation, AAM-Softmax | **14–19 hrs** | 26–32 hrs | Debugging SpeechBrain API versions/YAML configs, GPU/CPU training runs, and preventing overfitting |
| **M4 — Real-Time Streaming** | `sounddevice` ring buffer, Silero VAD gate, EMA smoothing, low-latency inference | **12–16 hrs** | 24–30 hrs | OS audio driver/buffer underruns, thread safety, and tuning window/hop latency |
| **M5 — Evaluation & QA** | Sliding-window offline benchmark, confusion matrix, `minDCF`, live mic tests | **11–15 hrs** | 20–26 hrs | Live multi-speaker & impostor stress tests and threshold calibration |
| **Total Team Effort** | **All 6 WBS Phases** | **62–82 hrs** | **110–136 hrs** | **~12.5–16.5 hours per member total** |

---

### Two Rules to Keep Vibe Coding From Backfiring on This Team

1. **Lock WBS 1.3 (Interface Contracts) before anyone prompts code:** Agree on exact file paths, manifest columns (`utt_id,speaker_id,wav_path,duration`), and model function signatures (`predict_window(pcm_16k_1d) -> (speaker_id, confidence)`) on Day 1. Otherwise, each teammate's AI assistant will invent incompatible data structures that eat up hours during WBS 6.1.
2. **Every contributor records ~1.5 hours of voice samples for M2:** Because M2 has the most non-automatable work (collecting `3 × 20+ s` recordings per speaker), having all 5 members help record and organize audio samples keeps everyone's workload balanced around **~14–16 hours total**.