"""Offline 1.5s sliding-window evaluation with 0.5s hop and Silero VAD gating."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_curve

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_utils import (
    DEFAULT_VAD_SPEECH_RATIO,
    HOP_SAMPLES,
    WINDOW_SAMPLES,
    SileroVAD,
    load_wav_16k,
)
from src.dataset import read_manifest
from src.model import SpeakerIdentifier


def compute_eer_and_mindcf(
    target_scores: np.ndarray,
    non_target_scores: np.ndarray,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> dict[str, float]:
    """Compute Equal Error Rate (EER), normalized minDCF, and optimal thresholds."""
    if target_scores.size == 0 or non_target_scores.size == 0:
        raise ValueError("Both target and non-target trial arrays must be non-empty.")

    y_true = np.concatenate([np.ones(target_scores.size), np.zeros(non_target_scores.size)])
    y_score = np.concatenate([target_scores, non_target_scores])

    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr

    # EER: point where FNR and FPR intersect.
    diff = fnr - fpr
    abs_diff = np.abs(diff)
    eer_idx = int(np.argmin(abs_diff))
    eer = float(0.5 * (fnr[eer_idx] + fpr[eer_idx]))
    eer_thresh = float(thresholds[eer_idx])
    if not np.isfinite(eer_thresh):
        eer_thresh = float(np.max(y_score))

    # Normalized minDCF (NIST SRE formulation).
    dcf = c_miss * p_target * fnr + c_fa * (1.0 - p_target) * fpr
    c_default = min(c_miss * p_target, c_fa * (1.0 - p_target))
    norm_dcf = dcf / max(c_default, 1e-12)
    dcf_idx = int(np.argmin(norm_dcf))
    min_dcf = float(norm_dcf[dcf_idx])
    mindcf_thresh = float(thresholds[dcf_idx])
    if not np.isfinite(mindcf_thresh):
        mindcf_thresh = float(np.max(y_score))

    return {
        "eer": eer,
        "eer_threshold": eer_thresh,
        "min_dcf": min_dcf,
        "mindcf_threshold": mindcf_thresh,
    }


def format_confusion_matrix(cm: np.ndarray, labels: list[str]) -> str:
    """Format a confusion matrix with aligned speaker row/column headers."""
    col_w = max(8, max(len(lbl) for lbl in labels) + 2)
    header = "true\\pred".ljust(col_w) + "".join(lbl.rjust(col_w) for lbl in labels)
    lines = [header, "-" * len(header)]
    for i, lbl in enumerate(labels):
        row = lbl.ljust(col_w) + "".join(str(int(cm[i, j])).rjust(col_w) for j in range(len(labels)))
        lines.append(row)
    return "\n".join(lines)


def evaluate_sliding_windows(
    identifier: SpeakerIdentifier,
    test_manifest: Path,
    window_samples: int = WINDOW_SAMPLES,
    hop_samples: int = HOP_SAMPLES,
    vad_threshold: float = DEFAULT_VAD_SPEECH_RATIO,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> dict[str, object]:
    """Run 1.5s sliding-window (0.5s hop) evaluation on ``test_manifest``."""
    records = read_manifest(test_manifest)
    vad = identifier.vad if identifier.vad is not None else SileroVAD()

    y_true: list[str] = []
    y_pred_closed: list[str] = []
    y_pred_open: list[str] = []
    target_scores: list[float] = []
    non_target_scores: list[float] = []

    total_windows = 0
    skipped_vad_windows = 0

    for rec in records:
        if rec.speaker_id not in identifier.speaker_to_idx:
            raise ValueError(
                f"Test speaker '{rec.speaker_id}' in '{test_manifest}' is not enrolled in checkpoint "
                f"(enrolled: {identifier.speakers})."
            )

        wav = load_wav_16k(rec.wav_path)
        if wav.numel() < window_samples:
            wav = torch.nn.functional.pad(wav, (0, window_samples - wav.numel()))

        for start in range(0, wav.numel() - window_samples + 1, hop_samples):
            total_windows += 1
            win = wav[start : start + window_samples]
            speech_frac = vad.speech_ratio(win)
            if speech_frac < vad_threshold:
                skipped_vad_windows += 1
                continue

            result = identifier.predict_window(win, apply_vad=False)
            scores: dict[str, float] = result["scores"]  # type: ignore[assignment]
            best_closed = max(scores, key=scores.__getitem__)

            y_true.append(rec.speaker_id)
            y_pred_closed.append(best_closed)
            y_pred_open.append(str(result["speaker_id"]))

            for spk, score in scores.items():
                if spk == rec.speaker_id:
                    target_scores.append(score)
                else:
                    non_target_scores.append(score)

    evaluated_windows = len(y_true)
    if evaluated_windows == 0:
        raise RuntimeError(
            f"All {total_windows} sliding windows were skipped by VAD (<{vad_threshold:.0%} speech)."
        )

    top1_acc = float(accuracy_score(y_true, y_pred_closed))
    macro_f1 = float(f1_score(y_true, y_pred_closed, labels=identifier.speakers, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred_closed, labels=identifier.speakers)

    open_correct = sum(1 for yt, yp in zip(y_true, y_pred_open) if yt == yp)
    open_unknown = sum(1 for yp in y_pred_open if yp == "Unknown")

    tgt_arr = np.asarray(target_scores, dtype=np.float64)
    nontgt_arr = np.asarray(non_target_scores, dtype=np.float64)
    det_metrics = compute_eer_and_mindcf(
        tgt_arr,
        nontgt_arr,
        p_target=p_target,
        c_miss=c_miss,
        c_fa=c_fa,
    )

    print("\n=== Offline Sliding-Window Evaluation (1.5s window, 0.5s hop) ===")
    print(f"Utterances evaluated : {len(records)}")
    print(f"Total windows        : {total_windows}")
    print(f"Skipped (<{vad_threshold:.0%} VAD)   : {skipped_vad_windows}")
    print(f"Evaluated windows    : {evaluated_windows}")
    print(f"Top-1 Accuracy       : {top1_acc * 100:.2f}%")
    print(f"Macro-F1             : {macro_f1:.4f}")
    print(
        f"Current threshold    : {identifier.unknown_threshold:.4f} "
        f"(open-set acc={open_correct / evaluated_windows * 100:.2f}%, "
        f"rejected as Unknown={open_unknown}/{evaluated_windows})"
    )
    print(
        f"Target scores        : mean={tgt_arr.mean():.4f}, min={tgt_arr.min():.4f}, max={tgt_arr.max():.4f}"
    )
    print(
        f"Non-target scores    : mean={nontgt_arr.mean():.4f}, min={nontgt_arr.min():.4f}, max={nontgt_arr.max():.4f}"
    )
    print(f"EER                  : {det_metrics['eer'] * 100:.2f}% (threshold={det_metrics['eer_threshold']:.4f})")
    print(
        f"minDCF (P={p_target:.3f})   : {det_metrics['min_dcf']:.4f} "
        f"(threshold={det_metrics['mindcf_threshold']:.4f})"
    )
    print("\nConfusion Matrix (Closed-Set):")
    print(format_confusion_matrix(cm, identifier.speakers))
    print()

    return {
        "total_windows": total_windows,
        "skipped_vad_windows": skipped_vad_windows,
        "evaluated_windows": evaluated_windows,
        "top1_accuracy": top1_acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm,
        **det_metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate speaker ID checkpoint with 1.5s/0.5s sliding windows.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/speaker_id.pt"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/manifests/test.csv"))
    parser.add_argument("--vad-threshold", type=float, default=DEFAULT_VAD_SPEECH_RATIO)
    parser.add_argument("--p-target", type=float, default=0.01, help="Prior target probability for minDCF.")
    parser.add_argument("--c-miss", type=float, default=1.0, help="Miss cost for minDCF.")
    parser.add_argument("--c-fa", type=float, default=1.0, help="False alarm cost for minDCF.")
    parser.add_argument(
        "--update-threshold",
        choices=("none", "eer", "mindcf"),
        default="none",
        help="Optionally save the calibrated EER or minDCF Unknown threshold back into the checkpoint.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    identifier = SpeakerIdentifier.load(args.checkpoint, device=args.device)
    metrics = evaluate_sliding_windows(
        identifier=identifier,
        test_manifest=args.test_manifest,
        vad_threshold=args.vad_threshold,
        p_target=args.p_target,
        c_miss=args.c_miss,
        c_fa=args.c_fa,
    )
    if args.update_threshold != "none":
        key = "eer_threshold" if args.update_threshold == "eer" else "mindcf_threshold"
        new_thresh = float(metrics[key])
        identifier.unknown_threshold = new_thresh
        identifier.save(args.checkpoint)
        print(f"[evaluate] Updated checkpoint unknown_threshold -> {new_thresh:.4f} ({args.update_threshold}).")


if __name__ == "__main__":
    main()
