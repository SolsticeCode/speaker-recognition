"""Build a production speaker identification checkpoint using all available sessions.

Intended for Stage 2 deployment *after* offline evaluation on ``train.csv`` vs.
``test.csv`` is complete. Merges both manifests in memory without modifying
the split files on disk, reuses the exact training/enrollment classes and
checkpoint format from ``src.model`` and ``src.dataset``, and writes a separate
production artifact (default: ``checkpoints/production_model.pt``).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_utils import DEFAULT_VAD_SPEECH_RATIO, WINDOW_SAMPLES, SileroVAD
from src.dataset import SpeakerCropDataset, UtteranceRecord, read_manifest
from src.model import SpeakerIdentifier


def merge_manifests(train_manifest: Path, test_manifest: Path) -> list[UtteranceRecord]:
    """Load and merge ``train.csv`` and ``test.csv`` records in memory."""
    train_records = read_manifest(train_manifest)
    test_records = read_manifest(test_manifest)

    merged: list[UtteranceRecord] = []
    seen_paths: set[Path] = set()
    for rec in (*train_records, *test_records):
        resolved = rec.wav_path.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        merged.append(rec)

    by_speaker: dict[str, list[str]] = defaultdict(list)
    for rec in merged:
        by_speaker[rec.speaker_id].append(rec.wav_path.stem)

    print(
        f"[export_production] Merged {len(train_records)} train + {len(test_records)} test "
        f"recordings -> {len(merged)} total utterances across {len(by_speaker)} speakers:"
    )
    for spk in sorted(by_speaker):
        sessions = ", ".join(by_speaker[spk])
        print(f"  - {spk}: {len(by_speaker[spk])} recordings ({sessions})")

    return merged


def _resolve_thresholds(
    eval_checkpoint: Path | None,
    unknown_threshold: float | None,
    vad_threshold: float | None,
) -> tuple[float, float]:
    """Resolve thresholds, optionally inheriting calibrated values from Stage 1 checkpoint."""
    resolved_unknown = 0.25
    resolved_vad = DEFAULT_VAD_SPEECH_RATIO

    if eval_checkpoint is not None:
        if not eval_checkpoint.exists():
            raise FileNotFoundError(f"Evaluation checkpoint not found: '{eval_checkpoint}'")
        payload = torch.load(eval_checkpoint, map_location="cpu", weights_only=True)
        resolved_unknown = float(payload.get("unknown_threshold", resolved_unknown))
        resolved_vad = float(payload.get("vad_threshold", resolved_vad))
        print(
            f"[export_production] Inherited calibrated thresholds from '{eval_checkpoint}' "
            f"(unknown_threshold={resolved_unknown:.4f}, vad_threshold={resolved_vad:.2f})."
        )

    if unknown_threshold is not None:
        resolved_unknown = float(unknown_threshold)
    if vad_threshold is not None:
        resolved_vad = float(vad_threshold)
    return resolved_unknown, resolved_vad


def export_production_model(
    train_manifest: Path = Path("data/manifests/train.csv"),
    test_manifest: Path = Path("data/manifests/test.csv"),
    output_path: Path = Path("checkpoints/production_model.pt"),
    mode: str = "centroid",
    crops_per_utt: int = 20,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-2,
    augment: bool = False,
    unknown_threshold: float | None = None,
    vad_threshold: float | None = None,
    eval_checkpoint: Path | None = None,
    device: str | None = None,
) -> Path:
    """Train/enroll ``SpeakerIdentifier`` on all combined sessions and save to ``output_path``."""
    merged_records = merge_manifests(train_manifest=train_manifest, test_manifest=test_manifest)
    resolved_unknown, resolved_vad = _resolve_thresholds(
        eval_checkpoint=eval_checkpoint,
        unknown_threshold=unknown_threshold,
        vad_threshold=vad_threshold,
    )

    vad = SileroVAD()
    dataset = SpeakerCropDataset(
        records=merged_records,
        crop_samples=WINDOW_SAMPLES,
        crops_per_utt=crops_per_utt,
        strip_vad=True,
        vad=vad,
        augment=augment,
    )
    identifier = SpeakerIdentifier(
        speakers=dataset.speakers,
        mode=mode,  # type: ignore[arg-type]
        unknown_threshold=resolved_unknown,
        vad_threshold=resolved_vad,
        device=device,
        vad=vad,
    )
    if mode == "centroid":
        identifier.fit_centroids(dataset, batch_size=batch_size)
    else:
        identifier.fit_classifier(
            dataset,
            head_type=mode,  # type: ignore[arg-type]
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )
    return identifier.save(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build final production speaker ID checkpoint using train.csv + test.csv combined."
    )
    parser.add_argument("--train-manifest", type=Path, default=Path("data/manifests/train.csv"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/manifests/test.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/production_model.pt"),
        help="Output checkpoint path (kept separate from evaluation checkpoints).",
    )
    parser.add_argument("--mode", choices=("centroid", "aam_softmax", "linear"), default="centroid")
    parser.add_argument("--crops-per-utt", type=int, default=20, help="Random 1.5s crops per utterance/epoch.")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs for classifier heads.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--augment", action="store_true", help="Enable on-the-fly noise & reverb augmentation.")
    parser.add_argument(
        "--eval-checkpoint",
        type=Path,
        default=None,
        help="Optional Stage 1 evaluation checkpoint from which to inherit calibrated thresholds.",
    )
    parser.add_argument(
        "--unknown-threshold",
        type=float,
        default=None,
        help="Unknown rejection threshold (defaults to 0.25 unless --eval-checkpoint is provided).",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=None,
        help=f"VAD active speech ratio threshold (defaults to {DEFAULT_VAD_SPEECH_RATIO}).",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_production_model(
        train_manifest=args.train_manifest,
        test_manifest=args.test_manifest,
        output_path=args.output,
        mode=args.mode,
        crops_per_utt=args.crops_per_utt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        augment=args.augment,
        unknown_threshold=args.unknown_threshold,
        vad_threshold=args.vad_threshold,
        eval_checkpoint=args.eval_checkpoint,
        device=args.device,
    )


if __name__ == "__main__":
    main()
