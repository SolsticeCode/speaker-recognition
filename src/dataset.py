"""PyTorch Dataset for on-the-fly 1.5-second random speech crops with Silero VAD and augmentation."""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_utils import SAMPLE_RATE, WINDOW_SAMPLES, SileroVAD, load_wav_16k


@dataclass(frozen=True)
class UtteranceRecord:
    """Single row parsed from a CSV manifest."""

    utt_id: str
    speaker_id: str
    wav_path: Path
    duration: float


def read_manifest(manifest_csv: str | Path) -> list[UtteranceRecord]:
    """Read a CSV manifest with columns ``utt_id,speaker_id,wav_path,duration``."""
    manifest_path = Path(manifest_csv)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: '{manifest_path}'")

    records: list[UtteranceRecord] = []
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"utt_id", "speaker_id", "wav_path", "duration"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Manifest '{manifest_path}' must contain columns {sorted(required)}")
        for row in reader:
            records.append(
                UtteranceRecord(
                    utt_id=row["utt_id"].strip(),
                    speaker_id=row["speaker_id"].strip(),
                    wav_path=Path(row["wav_path"].strip()),
                    duration=float(row["duration"]),
                )
            )
    if not records:
        raise ValueError(f"Manifest '{manifest_path}' is empty.")
    return records


class SpeakerCropDataset(Dataset):
    """On-the-fly random 1.5s crop Dataset from VAD-stripped training recordings.

    Each recording is stripped of silence via Silero VAD once on initialization,
    then random ``crop_samples`` (24,000 = 1.5 s at 16 kHz) windows are cropped
    on the fly in ``__getitem__`` with optional noise and reverb augmentation.
    """

    def __init__(
        self,
        manifest_csv: str | Path | None = None,
        crop_samples: int = WINDOW_SAMPLES,
        crops_per_utt: int = 20,
        strip_vad: bool = True,
        vad: SileroVAD | None = None,
        augment: bool = False,
        noise_prob: float = 0.5,
        reverb_prob: float = 0.35,
        snr_db_range: tuple[float, float] = (10.0, 25.0),
        seed: int = 42,
        records: list[UtteranceRecord] | None = None,
    ) -> None:
        super().__init__()
        if records is not None:
            if not records:
                raise ValueError("Provided records list is empty.")
            self.records = list(records)
        elif manifest_csv is not None:
            self.records = read_manifest(manifest_csv)
        else:
            raise ValueError("Either 'manifest_csv' or 'records' must be provided.")
        self.speakers = sorted({r.speaker_id for r in self.records})
        self.speaker_to_idx = {spk: i for i, spk in enumerate(self.speakers)}
        self.crop_samples = crop_samples
        self.crops_per_utt = max(1, crops_per_utt)
        self.augment = augment
        self.noise_prob = noise_prob
        self.reverb_prob = reverb_prob
        self.snr_db_range = snr_db_range
        self._rng = torch.Generator().manual_seed(seed)

        vad_engine = vad if (vad is not None or not strip_vad) else SileroVAD()
        self._waveforms: list[torch.Tensor] = []
        self._labels: list[int] = []

        for rec in self.records:
            wav = load_wav_16k(rec.wav_path)
            if strip_vad and vad_engine is not None:
                speech = vad_engine.strip_silence(wav, mode="all")
                if speech.numel() >= int(0.5 * SAMPLE_RATE):
                    wav = speech
            self._waveforms.append(wav)
            self._labels.append(self.speaker_to_idx[rec.speaker_id])

    def __len__(self) -> int:
        return len(self.records) * self.crops_per_utt

    def _rand_uniform(self, low: float, high: float) -> float:
        return float(low + (high - low) * torch.rand(1, generator=self._rng).item())

    def _apply_reverb(self, wav: torch.Tensor) -> torch.Tensor:
        """Convolve waveform with a synthetic exponentially decaying RIR."""
        rt60 = self._rand_uniform(0.10, 0.32)
        rir_len = int(rt60 * SAMPLE_RATE)
        if rir_len < 64:
            return wav
        t = torch.arange(rir_len, dtype=torch.float32) / float(SAMPLE_RATE)
        decay = torch.exp(-6.9078 * t / rt60)
        rir = torch.randn(rir_len, generator=self._rng) * decay
        rir[0] = 1.0
        rir = rir / (torch.norm(rir, p=2) + 1e-8)

        # 1D convolution with causal padding, keeping original length.
        x = wav.view(1, 1, -1)
        kernel = torch.flip(rir, dims=[0]).view(1, 1, -1)
        reverbed = F.conv1d(F.pad(x, (rir_len - 1, 0)), kernel).view(-1)
        # Blend dry + wet so direct speaker timbre remains prominent.
        wet = self._rand_uniform(0.15, 0.40)
        return (1.0 - wet) * wav + wet * reverbed

    def _apply_noise(self, wav: torch.Tensor) -> torch.Tensor:
        """Add random noise at a sampled SNR in ``snr_db_range``."""
        snr_db = self._rand_uniform(self.snr_db_range[0], self.snr_db_range[1])
        noise = torch.randn(wav.shape, generator=self._rng, dtype=torch.float32)
        sig_power = wav.pow(2).mean().clamp_min(1e-9)
        noise_power = noise.pow(2).mean().clamp_min(1e-9)
        scale = torch.sqrt(sig_power / (noise_power * (10.0 ** (snr_db / 10.0))))
        return wav + scale * noise

    def _augment_waveform(self, wav: torch.Tensor) -> torch.Tensor:
        if torch.rand(1, generator=self._rng).item() < self.reverb_prob:
            wav = self._apply_reverb(wav)
        if torch.rand(1, generator=self._rng).item() < self.noise_prob:
            wav = self._apply_noise(wav)
        # Random gain perturbation in [-6, +3] dB.
        gain_db = self._rand_uniform(-6.0, 3.0)
        wav = wav * (10.0 ** (gain_db / 20.0))
        return wav.clamp(-1.0, 1.0)

    def _random_crop(self, wav: torch.Tensor) -> torch.Tensor:
        n = wav.numel()
        if n > self.crop_samples:
            max_start = n - self.crop_samples
            start = int(torch.randint(0, max_start + 1, (1,), generator=self._rng).item())
            return wav[start : start + self.crop_samples].clone()
        if n == self.crop_samples:
            return wav.clone()
        repeats = math.ceil(self.crop_samples / max(1, n))
        return wav.repeat(repeats)[: self.crop_samples].clone()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        utt_idx = index % len(self.records)
        crop = self._random_crop(self._waveforms[utt_idx])
        if self.augment:
            crop = self._augment_waveform(crop)
        return crop, self._labels[utt_idx]
