"""Data preparation, audio standardization, Silero VAD trimming, and split manifest generation.

Enforces strict session-level (whole-file) splitting with zero recording overlap
between ``data/manifests/train.csv`` and ``data/manifests/test.csv``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import signal

# Support running either as `python -m src.prepare_data` or `python src/prepare_data.py`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_utils import SAMPLE_RATE, SileroVAD, load_wav_16k, save_wav_16k


def _synthesize_speech_like_session(
    rng: np.random.Generator,
    base_f0: float,
    formants_hz: tuple[float, float, float],
    duration_sec: float = 22.0,
    include_internal_silence: bool = False,
) -> np.ndarray:
    """Synthesize a 16 kHz speech-like waveform for end-to-end smoke testing.

    Combines a pitch-modulated glottal harmonic source, broad vocal-tract formant
    resonators, syllabic vowel-consonant bursts, and light room noise so Silero VAD
    reliably detects speech segments while ECAPA-TDNN separates speakers.
    """
    n_samples = int(duration_sec * SAMPLE_RATE)
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE
    nyquist = 0.5 * SAMPLE_RATE

    # Natural pitch contour around the speaker's base F0.
    f0_contour = base_f0 * (
        1.0
        + 0.08 * np.sin(2.0 * np.pi * 0.65 * t + rng.uniform(0, 2 * np.pi))
        + 0.04 * np.sin(2.0 * np.pi * 2.2 * t + rng.uniform(0, 2 * np.pi))
    )
    phase = 2.0 * np.pi * np.cumsum(f0_contour) / SAMPLE_RATE

    # Rich glottal harmonic source (1/k spectral tilt) + subtle aspiration.
    glottal = np.zeros(n_samples, dtype=np.float64)
    max_harmonic = min(35, int((SAMPLE_RATE * 0.45) / base_f0))
    for k in range(1, max_harmonic + 1):
        glottal += (1.0 / k) * np.sin(k * phase)
    glottal += 0.05 * rng.standard_normal(n_samples)

    # Broad vocal-tract formant resonators added to the direct glottal floor.
    voiced = 0.25 * glottal
    bandwidths = (220.0, 420.0, 520.0)
    gains = (1.2, 0.9, 0.5)
    for f_center, bw, gain in zip(formants_hz, bandwidths, gains):
        low = max(80.0, f_center - bw) / nyquist
        high = min(nyquist - 150.0, f_center + bw) / nyquist
        if high > low:
            sos = signal.butter(2, [low, high], btype="bandpass", output="sos")
            voiced += gain * signal.sosfilt(sos, glottal)

    # Syllabic cadence (~3.8 Hz) alternating voiced vowels and brief fricative bursts.
    syllable_rate = rng.uniform(3.5, 4.3)
    syll_phase = 2.0 * np.pi * syllable_rate * t + rng.uniform(0, 2 * np.pi)
    syllable_env = np.maximum(0.05, np.sin(syll_phase)) ** 0.6
    fric_sos = signal.butter(2, [2500.0 / nyquist, 6500.0 / nyquist], btype="bandpass", output="sos")
    fricatives = signal.sosfilt(fric_sos, rng.standard_normal(n_samples))
    consonant_gate = (np.sin(syll_phase + 1.8) > 0.75).astype(np.float64)

    # Phrase envelope: active speech separated by leading/trailing and internal pauses.
    phrase_env = np.ones(n_samples, dtype=np.float64)
    phrase_env[: int(0.6 * SAMPLE_RATE)] = 0.0
    phrase_env[-int(0.6 * SAMPLE_RATE) :] = 0.0
    for pause_start_sec in (5.2, 16.0):
        s_idx = int(pause_start_sec * SAMPLE_RATE)
        e_idx = int((pause_start_sec + 0.35) * SAMPLE_RATE)
        if e_idx < n_samples:
            phrase_env[s_idx:e_idx] = 0.0

    # Longer 2.6s pause in test recordings to exercise <60% active-speech VAD skipping.
    if include_internal_silence:
        s_idx = int(10.0 * SAMPLE_RATE)
        e_idx = int(12.6 * SAMPLE_RATE)
        if e_idx < n_samples:
            phrase_env[s_idx:e_idx] = 0.0

    win = np.hanning(int(0.02 * SAMPLE_RATE) * 2 + 1)
    win /= win.sum()
    phrase_env = np.convolve(phrase_env, win, mode="same")

    audio = (0.60 * voiced * syllable_env + 0.25 * fricatives * consonant_gate) * phrase_env
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = 0.70 * (audio / peak)

    audio += 0.005 * rng.standard_normal(n_samples)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def generate_synthetic_demo(
    raw_dir: Path,
    num_speakers: int = 4,
    duration_sec: float = 22.0,
    seed: int = 42,
) -> None:
    """Create dummy 20+ second 16 kHz mono WAVs for ``session1..3`` per speaker."""
    rng = np.random.default_rng(seed)
    speaker_profiles = [
        (105.0, (420.0, 1220.0, 2380.0)),
        (148.0, (560.0, 1620.0, 2650.0)),
        (195.0, (690.0, 1960.0, 2920.0)),
        (242.0, (360.0, 1040.0, 2220.0)),
        (126.0, (480.0, 1420.0, 2510.0)),
        (172.0, (620.0, 1780.0, 2780.0)),
    ]

    for idx in range(num_speakers):
        spk_id = f"spk_{idx + 1:02d}"
        spk_dir = raw_dir / spk_id
        spk_dir.mkdir(parents=True, exist_ok=True)

        if idx < len(speaker_profiles):
            base_f0, formants = speaker_profiles[idx]
        else:
            base_f0 = float(100.0 + idx * 28.0)
            formants = (400.0 + idx * 45.0, 1200.0 + idx * 120.0, 2400.0 + idx * 80.0)

        for sess_idx, sess_name in enumerate(("session1", "session2", "session3"), start=1):
            # Subtle per-session pitch/formant drift so train/test are distinct sessions.
            f0_jitter = base_f0 * rng.uniform(0.96, 1.04)
            formant_jitter = tuple(f * rng.uniform(0.97, 1.03) for f in formants)
            wav = _synthesize_speech_like_session(
                rng=rng,
                base_f0=f0_jitter,
                formants_hz=(formant_jitter[0], formant_jitter[1], formant_jitter[2]),
                duration_sec=duration_sec,
                include_internal_silence=(sess_idx == 3),
            )
            save_wav_16k(spk_dir / f"{sess_name}.wav", wav)

    print(f"[prepare_data] Generated synthetic demo data for {num_speakers} speakers in '{raw_dir}'.")


def _split_speaker_recordings(wav_files: list[Path]) -> tuple[list[Path], list[Path]]:
    """Split a speaker's whole WAV files into train and test without leakage.

    Follows the convention ``session1*`` + ``session2*`` -> train, ``session3*`` -> test.
    Falls back to holding out the last sorted recording as test if custom names are used.
    """
    sorted_files = sorted(wav_files)
    if len(sorted_files) < 2:
        raise ValueError(
            f"Need at least 2 whole recordings for speaker '{sorted_files[0].parent.name if sorted_files else '?'}' "
            f"to perform a leak-free train/test split; found {len(sorted_files)}."
        )

    train_named = [p for p in sorted_files if p.stem.lower().startswith(("session1", "session2"))]
    test_named = [p for p in sorted_files if p.stem.lower().startswith("session3")]

    if train_named and test_named:
        extra_train = [p for p in sorted_files if p not in train_named and p not in test_named]
        train_files = train_named + extra_train
        test_files = test_named
    else:
        train_files = sorted_files[:-1]
        test_files = sorted_files[-1:]

    if not set(train_files).isdisjoint(set(test_files)):
        raise RuntimeError("Recording leakage detected between train and test splits.")

    return train_files, test_files


def prepare_dataset(
    raw_dir: Path,
    processed_dir: Path,
    manifests_dir: Path,
    train_vad_mode: Literal["all", "edges", "none"] = "all",
    test_vad_mode: Literal["all", "edges", "none"] = "edges",
    vad_threshold: float = 0.5,
) -> tuple[Path, Path]:
    """Standardize audio to 16 kHz mono WAV, apply VAD trimming, and write CSV manifests."""
    speaker_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    if not speaker_dirs:
        raise FileNotFoundError(
            f"No speaker directories found under '{raw_dir}'. "
            "Add data/raw/<speaker_id>/session*.wav or pass --generate-synthetic-demo."
        )

    vad = SileroVAD(threshold=vad_threshold)
    train_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []

    for spk_dir in speaker_dirs:
        speaker_id = spk_dir.name
        wav_files = sorted(p for p in spk_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
        if not wav_files:
            continue

        train_files, test_files = _split_speaker_recordings(wav_files)

        for split_name, files, vad_mode, rows in (
            ("train", train_files, train_vad_mode, train_rows),
            ("test", test_files, test_vad_mode, test_rows),
        ):
            for raw_path in files:
                waveform = load_wav_16k(raw_path)
                trimmed = vad.strip_silence(waveform, mode=vad_mode)
                if trimmed.numel() < SAMPLE_RATE:
                    print(
                        f"[prepare_data] Warning: VAD left <1.0s speech for '{raw_path}' "
                        f"({trimmed.numel() / SAMPLE_RATE:.2f}s); falling back to untrimmed audio."
                    )
                    trimmed = waveform

                out_path = processed_dir / speaker_id / f"{raw_path.stem}.wav"
                save_wav_16k(out_path, trimmed)
                duration = trimmed.numel() / float(SAMPLE_RATE)
                rows.append(
                    {
                        "utt_id": f"{speaker_id}_{raw_path.stem}",
                        "speaker_id": speaker_id,
                        "wav_path": out_path.as_posix(),
                        "duration": f"{duration:.3f}",
                    }
                )
                print(
                    f"[prepare_data] [{split_name:5s}] {speaker_id}/{raw_path.name} -> "
                    f"{out_path.as_posix()} ({duration:.2f}s)"
                )

    # Anti-leakage sanity check on final manifest wav_paths.
    train_paths = {r["wav_path"] for r in train_rows}
    test_paths = {r["wav_path"] for r in test_rows}
    assert train_paths.isdisjoint(test_paths), "Leakage detected between train and test manifests!"

    manifests_dir.mkdir(parents=True, exist_ok=True)
    train_csv = manifests_dir / "train.csv"
    test_csv = manifests_dir / "test.csv"

    fieldnames = ["utt_id", "speaker_id", "wav_path", "duration"]
    for csv_path, rows in ((train_csv, train_rows), (test_csv, test_rows)):
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(
        f"[prepare_data] Wrote {len(train_rows)} train utterances -> '{train_csv}' "
        f"and {len(test_rows)} test utterances -> '{test_csv}'."
    )
    return train_csv, test_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standardize audio to 16 kHz mono WAV, trim silence with Silero VAD, and build split manifests."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Directory of raw <speaker_id>/*.wav")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for standardized 16 kHz mono 16-bit PCM WAV files.",
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=Path("data/manifests"),
        help="Output directory for train.csv and test.csv manifests.",
    )
    parser.add_argument(
        "--train-vad-mode",
        choices=("all", "edges", "none"),
        default="all",
        help="Silero VAD trimming mode for training files (default: all).",
    )
    parser.add_argument(
        "--test-vad-mode",
        choices=("all", "edges", "none"),
        default="edges",
        help="Silero VAD trimming mode for test files (default: edges, preserving internal pauses).",
    )
    parser.add_argument("--vad-threshold", type=float, default=0.5, help="Silero VAD speech probability threshold.")
    parser.add_argument(
        "--generate-synthetic-demo",
        action="store_true",
        help="Generate synthetic 22s speaker WAVs under data/raw/<speaker_id>/session1..3.wav before preparing.",
    )
    parser.add_argument("--num-speakers", type=int, default=4, help="Number of speakers for --generate-synthetic-demo.")
    parser.add_argument("--demo-duration", type=float, default=22.0, help="Seconds per synthetic session WAV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.generate_synthetic_demo:
        generate_synthetic_demo(
            raw_dir=args.raw_dir,
            num_speakers=args.num_speakers,
            duration_sec=args.demo_duration,
        )
    prepare_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        manifests_dir=args.manifests_dir,
        train_vad_mode=args.train_vad_mode,
        test_vad_mode=args.test_vad_mode,
        vad_threshold=args.vad_threshold,
    )


if __name__ == "__main__":
    main()
