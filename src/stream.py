"""Real-time microphone speaker identification using a 1.5s ring buffer and 0.5s hops.

Zero disk I/O occurs during streaming: PortAudio frames are pushed into an
in-memory circular ring buffer, gated by Silero VAD (<60% active speech ->
"Silence"), and smoothed across the last 3 hops via EMA or majority vote.
"""

from __future__ import annotations

import argparse
import queue
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Literal

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_utils import (
    DEFAULT_VAD_SPEECH_RATIO,
    HOP_SAMPLES,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    load_wav_16k,
)
from src.model import SpeakerIdentifier

SmoothingMode = Literal["ema", "majority"]


class CircularAudioBuffer:
    """Fixed-size 1D float32 circular ring buffer with zero disk I/O."""

    def __init__(self, capacity: int = WINDOW_SAMPLES) -> None:
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write_idx = 0
        self._total_written = 0

    @property
    def is_ready(self) -> bool:
        return self._total_written >= self.capacity

    def write(self, chunk: np.ndarray) -> None:
        """Append a 1D float32 audio chunk into the ring buffer."""
        samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = samples.size
        if n == 0:
            return
        if n >= self.capacity:
            self._buf[:] = samples[-self.capacity :]
            self._write_idx = 0
            self._total_written += n
            return

        end_idx = self._write_idx + n
        if end_idx <= self.capacity:
            self._buf[self._write_idx : end_idx] = samples
        else:
            first = self.capacity - self._write_idx
            self._buf[self._write_idx :] = samples[:first]
            self._buf[: end_idx % self.capacity] = samples[first:]

        self._write_idx = end_idx % self.capacity
        self._total_written += n

    def read_window(self) -> np.ndarray:
        """Return the latest ``capacity`` samples in chronological order."""
        if self._write_idx == 0:
            return self._buf.copy()
        return np.concatenate((self._buf[self._write_idx :], self._buf[: self._write_idx])).astype(
            np.float32, copy=False
        )


class PredictionSmoother:
    """Smooths per-hop speaker predictions across the last ``history_len`` hops."""

    def __init__(
        self,
        speakers: list[str],
        unknown_threshold: float,
        mode: SmoothingMode = "ema",
        history_len: int = 3,
        ema_alpha: float = 0.5,
    ) -> None:
        self.speakers = list(speakers)
        self.unknown_threshold = float(unknown_threshold)
        self.mode: SmoothingMode = mode
        self.history_len = max(1, int(history_len))
        self.ema_alpha = float(ema_alpha)

        self._label_history: deque[str] = deque(maxlen=self.history_len)
        self._score_history: deque[dict[str, float]] = deque(maxlen=self.history_len)
        self._conf_history: deque[float] = deque(maxlen=self.history_len)

    def update(self, raw_result: dict[str, object]) -> dict[str, object]:
        """Incorporate a single-hop prediction and return the smoothed decision."""
        raw_label = str(raw_result["speaker_id"])
        raw_conf = float(raw_result["confidence"])
        raw_scores: dict[str, float] = raw_result["scores"]  # type: ignore[assignment]

        self._label_history.append(raw_label)
        self._conf_history.append(raw_conf)

        if raw_label != "Silence":
            self._score_history.append(raw_scores)

        if self.mode == "majority":
            counts = Counter(self._label_history)
            max_count = max(counts.values())
            # Tie-break by most recent hop in the 3-hop window.
            smoothed_label = raw_label
            for lbl in reversed(self._label_history):
                if counts[lbl] == max_count:
                    smoothed_label = lbl
                    break

            if smoothed_label == "Silence":
                return {"speaker_id": "Silence", "confidence": 0.0, "scores": raw_scores}

            matching_confs = [
                c for lbl, c in zip(self._label_history, self._conf_history) if lbl == smoothed_label
            ]
            smoothed_conf = float(np.mean(matching_confs)) if matching_confs else raw_conf
            return {"speaker_id": smoothed_label, "confidence": smoothed_conf, "scores": raw_scores}

        # EMA mode over the last <=3 active-speech hops.
        silence_count = sum(1 for lbl in self._label_history if lbl == "Silence")
        if raw_label == "Silence" and (
            not self._score_history or silence_count >= (len(self._label_history) + 1) // 2
        ):
            if silence_count == len(self._label_history):
                self._score_history.clear()
            return {"speaker_id": "Silence", "confidence": 0.0, "scores": raw_scores}

        scores_list = list(self._score_history)
        ema_scores = {spk: float(scores_list[0][spk]) for spk in self.speakers}
        for s in scores_list[1:]:
            for spk in self.speakers:
                ema_scores[spk] = self.ema_alpha * float(s[spk]) + (1.0 - self.ema_alpha) * ema_scores[spk]

        best_spk = max(ema_scores, key=ema_scores.__getitem__)
        best_conf = float(ema_scores[best_spk])
        smoothed_label = best_spk if best_conf >= self.unknown_threshold else "Unknown"
        return {"speaker_id": smoothed_label, "confidence": best_conf, "scores": ema_scores}


def _process_chunk(
    chunk: np.ndarray,
    ring_buffer: CircularAudioBuffer,
    samples_since_step: int,
    hop_samples: int,
    identifier: SpeakerIdentifier,
    smoother: PredictionSmoother,
    hop_idx: int,
    start_time: float,
) -> tuple[int, int]:
    """Feed ``chunk`` into ``ring_buffer`` and run smoothed inference every ``hop_samples``."""
    ring_buffer.write(chunk)
    samples_since_step += chunk.size

    while samples_since_step >= hop_samples:
        samples_since_step -= hop_samples
        if not ring_buffer.is_ready:
            continue

        hop_idx += 1
        window = ring_buffer.read_window()
        raw_pred = identifier.predict_window(window, apply_vad=True)
        smoothed = smoother.update(raw_pred)

        elapsed = time.monotonic() - start_time
        print(
            f"[t={elapsed:6.1f}s | hop={hop_idx:04d}] "
            f"pred={str(smoothed['speaker_id']):10s} "
            f"conf={float(smoothed['confidence']):+.3f} "
            f"(raw={raw_pred['speaker_id']})"
        )
    return samples_since_step, hop_idx


def run_microphone_stream(
    identifier: SpeakerIdentifier,
    smoothing: SmoothingMode = "ema",
    history_hops: int = 3,
    ema_alpha: float = 0.5,
    device: int | str | None = None,
    blocksize: int = 2048,
) -> None:
    """Stream live 16 kHz mono audio from a microphone with zero disk I/O."""
    import sounddevice as sd

    ring_buffer = CircularAudioBuffer(capacity=WINDOW_SAMPLES)
    smoother = PredictionSmoother(
        speakers=identifier.speakers,
        unknown_threshold=identifier.unknown_threshold,
        mode=smoothing,
        history_len=history_hops,
        ema_alpha=ema_alpha,
    )
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"[stream] PortAudio status: {status}", file=sys.stderr)
        audio_queue.put(indata[:, 0].copy())

    print(
        f"[stream] Starting live 16 kHz mic capture (window=1.5s, hop=0.5s, "
        f"vad>={identifier.vad_threshold:.0%}, threshold={identifier.unknown_threshold:.3f}, "
        f"smoothing={smoothing}/{history_hops} hops). Press Ctrl+C to stop."
    )
    start_time = time.monotonic()
    samples_since_step = 0
    hop_idx = 0

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            device=device,
            callback=audio_callback,
        ):
            while True:
                chunk = audio_queue.get()
                samples_since_step, hop_idx = _process_chunk(
                    chunk=chunk,
                    ring_buffer=ring_buffer,
                    samples_since_step=samples_since_step,
                    hop_samples=HOP_SAMPLES,
                    identifier=identifier,
                    smoother=smoother,
                    hop_idx=hop_idx,
                    start_time=start_time,
                )
    except KeyboardInterrupt:
        print("\n[stream] Stopped microphone capture.")


def run_simulated_wav_stream(
    wav_path: Path,
    identifier: SpeakerIdentifier,
    smoothing: SmoothingMode = "ema",
    history_hops: int = 3,
    ema_alpha: float = 0.5,
    realtime: bool = False,
) -> None:
    """Feed a WAV file through the exact ring buffer + 3-hop smoother streaming pipeline."""
    wav = load_wav_16k(wav_path).numpy()
    ring_buffer = CircularAudioBuffer(capacity=WINDOW_SAMPLES)
    smoother = PredictionSmoother(
        speakers=identifier.speakers,
        unknown_threshold=identifier.unknown_threshold,
        mode=smoothing,
        history_len=history_hops,
        ema_alpha=ema_alpha,
    )

    print(
        f"[stream] Simulating real-time 1.5s/0.5s ring-buffer stream on '{wav_path}' "
        f"(smoothing={smoothing}/{history_hops} hops, threshold={identifier.unknown_threshold:.3f})."
    )
    start_time = time.monotonic()
    samples_since_step = 0
    hop_idx = 0
    chunk_size = 2048

    for pos in range(0, wav.size, chunk_size):
        chunk = wav[pos : pos + chunk_size]
        samples_since_step, hop_idx = _process_chunk(
            chunk=chunk,
            ring_buffer=ring_buffer,
            samples_since_step=samples_since_step,
            hop_samples=HOP_SAMPLES,
            identifier=identifier,
            smoother=smoother,
            hop_idx=hop_idx,
            start_time=start_time,
        )
        if realtime:
            time.sleep(chunk.size / float(SAMPLE_RATE))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time microphone closed-set speaker identification CLI.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/speaker_id.pt"),
        help="Path to speaker ID checkpoint (default: checkpoints/speaker_id.pt; pass checkpoints/production_model.pt for live deployment).",
    )
    parser.add_argument("--smoothing", choices=("ema", "majority"), default="ema")
    parser.add_argument("--history-hops", type=int, default=3, help="Number of 0.5s hops to smooth over.")
    parser.add_argument("--ema-alpha", type=float, default=0.5, help="EMA weight for the newest hop.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override checkpoint Unknown threshold (otherwise uses calibrated checkpoint value).",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=DEFAULT_VAD_SPEECH_RATIO,
        help="Minimum active speech ratio in 1.5s window to run inference (default: 0.60).",
    )
    parser.add_argument("--device", type=str, default=None, help="sounddevice input device index or name.")
    parser.add_argument("--list-devices", action="store_true", help="List available audio input devices and exit.")
    parser.add_argument(
        "--simulate-wav",
        type=Path,
        default=None,
        help="Optional WAV file to replay through the live ring-buffer pipeline without a microphone.",
    )
    parser.add_argument("--realtime", action="store_true", help="Pace --simulate-wav at 1x real time.")
    parser.add_argument("--torch-device", type=str, default=None, help="Inference device ('cpu' or 'cuda').")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return

    identifier = SpeakerIdentifier.load(args.checkpoint, device=args.torch_device)
    identifier.vad_threshold = float(args.vad_threshold)
    if args.threshold is not None:
        identifier.unknown_threshold = float(args.threshold)

    mic_device: int | str | None = args.device
    if isinstance(mic_device, str) and mic_device.isdigit():
        mic_device = int(mic_device)

    if args.simulate_wav is not None:
        run_simulated_wav_stream(
            wav_path=args.simulate_wav,
            identifier=identifier,
            smoothing=args.smoothing,
            history_hops=args.history_hops,
            ema_alpha=args.ema_alpha,
            realtime=args.realtime,
        )
    else:
        run_microphone_stream(
            identifier=identifier,
            smoothing=args.smoothing,
            history_hops=args.history_hops,
            ema_alpha=args.ema_alpha,
            device=mic_device,
        )


if __name__ == "__main__":
    main()
