"""Shared audio I/O, standardization, and Silero VAD utilities.

All audio tensors returned by this module follow the project standard:
1D ``torch.float32`` waveform in ``[-1.0, 1.0]`` sampled at 16,000 Hz.
On-disk WAV files are standardized to 16 kHz, 1-channel (mono), 16-bit PCM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torchaudio
from scipy.io import wavfile

if hasattr(torch.backends, "nnpack"):
    torch.backends.nnpack.set_flags(False)

SAMPLE_RATE: int = 16_000
WINDOW_SEC: float = 1.5
HOP_SEC: float = 0.5
WINDOW_SAMPLES: int = int(SAMPLE_RATE * WINDOW_SEC)  # 24,000 samples
HOP_SAMPLES: int = int(SAMPLE_RATE * HOP_SEC)  # 8,000 samples
DEFAULT_VAD_SPEECH_RATIO: float = 0.60


def to_16k_float_tensor(audio: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert a numpy array or torch Tensor into a 1D float32 CPU tensor.

    Accepts ``int16`` PCM (scaled to ``[-1.0, 1.0]``) or floating-point audio
    in shape ``(T,)``, ``(1, T)``, or ``(T, 1)``.
    """
    if isinstance(audio, np.ndarray):
        if audio.dtype == np.int16:
            tensor = torch.from_numpy(audio.astype(np.float32) / 32768.0)
        elif audio.dtype == np.int32:
            tensor = torch.from_numpy(audio.astype(np.float32) / 2147483648.0)
        elif audio.dtype == np.uint8:
            tensor = torch.from_numpy((audio.astype(np.float32) - 128.0) / 128.0)
        else:
            tensor = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    elif isinstance(audio, torch.Tensor):
        tensor = audio.detach().cpu()
        if tensor.dtype == torch.int16:
            tensor = tensor.to(torch.float32) / 32768.0
        elif tensor.dtype == torch.int32:
            tensor = tensor.to(torch.float32) / 2147483648.0
        elif tensor.dtype == torch.uint8:
            tensor = (tensor.to(torch.float32) - 128.0) / 128.0
        else:
            tensor = tensor.to(torch.float32)
    else:
        raise TypeError(f"Unsupported audio type: {type(audio)!r}")

    if tensor.ndim == 2:
        if tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        elif tensor.shape[1] == 1:
            tensor = tensor.squeeze(1)
        else:
            # Mix multi-channel audio down to mono along the channel axis.
            channel_dim = 0 if tensor.shape[0] < tensor.shape[1] else 1
            tensor = tensor.mean(dim=channel_dim)
    elif tensor.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio tensor, got shape {tuple(tensor.shape)}")

    return tensor.contiguous()


def load_wav_16k(path: str | Path) -> torch.Tensor:
    """Load an audio file as a 1D ``float32`` tensor at 16,000 Hz mono."""
    path = Path(path)
    try:
        sr, data = wavfile.read(str(path))
        if data.ndim == 2:
            # scipy.io.wavfile returns shape (T, C)
            data = data.mean(axis=1)
        waveform = to_16k_float_tensor(data)
    except Exception:
        waveform_2d, sr = torchaudio.load(str(path))
        if waveform_2d.shape[0] > 1:
            waveform_2d = waveform_2d.mean(dim=0, keepdim=True)
        waveform = waveform_2d.squeeze(0).to(torch.float32).contiguous()

    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=SAMPLE_RATE)

    return waveform.clamp(-1.0, 1.0).contiguous()


def save_wav_16k(path: str | Path, waveform: np.ndarray | torch.Tensor) -> None:
    """Write a waveform to disk as 16 kHz, mono, 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensor = to_16k_float_tensor(waveform).clamp(-1.0, 1.0)
    pcm16 = (tensor.numpy() * 32767.0).round().astype(np.int16)
    wavfile.write(str(out_path), SAMPLE_RATE, pcm16)


class SileroVAD:
    """Lightweight wrapper around Silero VAD for 16 kHz speech detection."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 150,
        min_silence_duration_ms: int = 100,
        speech_pad_ms: int = 30,
    ) -> None:
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.speech_pad_ms = speech_pad_ms
        self._model, self._get_speech_timestamps = self._load_silero_vad()

    @staticmethod
    def _load_silero_vad():
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad

            model = load_silero_vad()
            return model, get_speech_timestamps
        except ImportError:
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
                verbose=False,
            )
            model.eval()
            get_speech_timestamps = utils[0]
            return model, get_speech_timestamps

    def get_speech_timestamps(self, waveform_16k: np.ndarray | torch.Tensor) -> list[dict[str, int]]:
        """Return sample-indexed speech intervals ``[{'start': int, 'end': int}, ...]``."""
        wav = to_16k_float_tensor(waveform_16k)
        if wav.numel() < 512:
            return []

        with torch.no_grad():
            timestamps = self._get_speech_timestamps(
                wav,
                self._model,
                threshold=self.threshold,
                sampling_rate=SAMPLE_RATE,
                min_speech_duration_ms=self.min_speech_duration_ms,
                min_silence_duration_ms=self.min_silence_duration_ms,
                speech_pad_ms=self.speech_pad_ms,
                return_seconds=False,
            )
        return [{"start": int(seg["start"]), "end": int(seg["end"])} for seg in timestamps]

    def speech_ratio(self, waveform_16k: np.ndarray | torch.Tensor) -> float:
        """Return the fraction of samples in ``waveform_16k`` classified as active speech."""
        wav = to_16k_float_tensor(waveform_16k)
        total = wav.numel()
        if total == 0:
            return 0.0
        timestamps = self.get_speech_timestamps(wav)
        speech_samples = sum(max(0, seg["end"] - seg["start"]) for seg in timestamps)
        return float(min(1.0, speech_samples / total))

    def strip_silence(
        self,
        waveform_16k: np.ndarray | torch.Tensor,
        mode: Literal["all", "edges", "none"] = "all",
    ) -> torch.Tensor:
        """Trim silence from ``waveform_16k``.

        Args:
            waveform_16k: 16 kHz mono audio.
            mode:
                - ``"all"``: concatenate all detected speech segments.
                - ``"edges"``: trim only leading and trailing silence, keeping internal pauses.
                - ``"none"``: return the standardized waveform unmodified.
        """
        wav = to_16k_float_tensor(waveform_16k)
        if mode == "none" or wav.numel() == 0:
            return wav

        timestamps = self.get_speech_timestamps(wav)
        if not timestamps:
            return wav.new_empty(0)

        if mode == "edges":
            start = max(0, timestamps[0]["start"])
            end = min(wav.numel(), timestamps[-1]["end"])
            return wav[start:end].contiguous()

        if mode == "all":
            chunks = [wav[seg["start"] : seg["end"]] for seg in timestamps if seg["end"] > seg["start"]]
            if not chunks:
                return wav.new_empty(0)
            return torch.cat(chunks, dim=0).contiguous()

        raise ValueError(f"Unsupported VAD strip mode: {mode!r}")
