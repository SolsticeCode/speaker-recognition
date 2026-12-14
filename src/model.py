"""ECAPA-TDNN speaker embedding extractor, enrollment/classifier heads, and window inference."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio_utils import (
    DEFAULT_VAD_SPEECH_RATIO,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    SileroVAD,
    to_16k_float_tensor,
)
from src.dataset import SpeakerCropDataset

ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
EMBEDDING_DIM = 192
HeadMode = Literal["centroid", "linear", "aam_softmax"]


class AAMSoftmaxHead(nn.Module):
    """Additive Angular Margin (ArcFace) cosine classifier on L2-normalized embeddings."""

    def __init__(self, emb_dim: int, num_classes: int, scale: float = 30.0, margin: float = 0.20) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def cosine_scores(self, emb: torch.Tensor) -> torch.Tensor:
        """Compute raw cosine similarities in ``[-1, 1]`` of shape ``(B, C)``."""
        norm_emb = F.normalize(emb, p=2, dim=-1)
        norm_w = F.normalize(self.weight, p=2, dim=-1)
        return F.linear(norm_emb, norm_w).clamp(-1.0, 1.0)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = self.cosine_scores(emb)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-6))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).to(cosine.dtype)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.scale


class SpeakerIdentifier:
    """Closed-set speaker identification using frozen ECAPA-TDNN embeddings.

    Supports:
    - ``"centroid"``: Averaged L2-normalized speaker centroids + cosine similarity.
    - ``"aam_softmax"``: Cosine-prototype classifier trained with AAM-Softmax on 1.5s crops.
    - ``"linear"``: Linear softmax classifier head trained on 1.5s crop embeddings.
    """

    def __init__(
        self,
        speakers: list[str],
        mode: HeadMode = "centroid",
        ecapa_source: str = ECAPA_SOURCE,
        ecapa_savedir: str | Path = "pretrained_models/spkrec-ecapa-voxceleb",
        unknown_threshold: float = 0.25,
        vad_threshold: float = DEFAULT_VAD_SPEECH_RATIO,
        device: str | None = None,
        vad: SileroVAD | None = None,
        load_vad: bool = True,
    ) -> None:
        self.speakers = list(speakers)
        self.speaker_to_idx = {spk: i for i, spk in enumerate(self.speakers)}
        self.mode: HeadMode = mode
        self.ecapa_source = ecapa_source
        self.ecapa_savedir = str(ecapa_savedir)
        self.unknown_threshold = float(unknown_threshold)
        self.vad_threshold = float(vad_threshold)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.vad: SileroVAD | None = vad if vad is not None else (SileroVAD() if load_vad else None)
        self.encoder = self._load_ecapa_encoder(self.ecapa_source, self.ecapa_savedir, self.device)

        self.centroids: torch.Tensor | None = None  # Shape: (N, 192)
        self.head: nn.Module | None = None
        if self.mode == "linear":
            self.head = nn.Linear(EMBEDDING_DIM, len(self.speakers)).to(self.device)
        elif self.mode == "aam_softmax":
            self.head = AAMSoftmaxHead(EMBEDDING_DIM, len(self.speakers)).to(self.device)

    @staticmethod
    def _load_ecapa_encoder(source: str, savedir: str, device: str):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
<<<<<<< HEAD
        
=======

>>>>>>> 1d2503c1856dee73117fea2a4c783b9879807706
        encoder = EncoderClassifier.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": device},
<<<<<<< HEAD
            local_strategy=LocalStrategy.COPY,
=======
            local_strategy=LocalStrategy.COPY
>>>>>>> 1d2503c1856dee73117fea2a4c783b9879807706
        )
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad_(False)
        return encoder

    @torch.inference_mode()
    def extract_embeddings(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Extract 192-d L2-normalized embeddings for a batch of 16 kHz waveforms ``(B, T)``."""
        if waveforms.ndim == 1:
            waveforms = waveforms.unsqueeze(0)
        batch = waveforms.to(self.device, dtype=torch.float32)
        emb = self.encoder.encode_batch(batch)
        if emb.ndim == 3:
            emb = emb.squeeze(1)
        return F.normalize(emb, p=2, dim=-1)

    def fit_centroids(self, dataset: SpeakerCropDataset, batch_size: int = 16) -> None:
        """Enroll speakers by averaging L2-normalized 1.5s crop embeddings per speaker."""
        self.mode = "centroid"
        self.head = None
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        sums = torch.zeros((len(self.speakers), EMBEDDING_DIM), dtype=torch.float32)
        counts = torch.zeros(len(self.speakers), dtype=torch.long)

        for crops, labels in loader:
            embs = self.extract_embeddings(crops).cpu()
            for emb, label in zip(embs, labels):
                idx = int(label.item())
                sums[idx] += emb
                counts[idx] += 1

        if torch.any(counts == 0):
            missing = [self.speakers[i] for i in range(len(self.speakers)) if counts[i] == 0]
            raise RuntimeError(f"No enrollment crops found for speakers: {missing}")

        centroids = sums / counts.unsqueeze(1).to(torch.float32)
        self.centroids = F.normalize(centroids, p=2, dim=-1).to(self.device)
        print(f"[model] Enrolled {len(self.speakers)} speaker centroids from {len(dataset)} 1.5s crops.")

    def fit_classifier(
        self,
        dataset: SpeakerCropDataset,
        head_type: Literal["linear", "aam_softmax"] = "aam_softmax",
        epochs: int = 15,
        batch_size: int = 16,
        lr: float = 1e-2,
        weight_decay: float = 1e-4,
    ) -> None:
        """Train a lightweight classifier head on 1.5s crop ECAPA embeddings."""
        self.mode = head_type
        self.centroids = None
        if head_type == "linear":
            self.head = nn.Linear(EMBEDDING_DIM, len(self.speakers)).to(self.device)
        elif head_type == "aam_softmax":
            self.head = AAMSoftmaxHead(EMBEDDING_DIM, len(self.speakers)).to(self.device)
        else:
            raise ValueError(f"Unsupported classifier head_type: {head_type!r}")

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        optimizer = torch.optim.AdamW(self.head.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()

        self.head.train()
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            correct = 0
            total = 0

            for crops, labels in loader:
                embs = self.extract_embeddings(crops)
                targets = labels.to(self.device, dtype=torch.long)

                optimizer.zero_grad(set_to_none=True)
                if isinstance(self.head, AAMSoftmaxHead):
                    logits = self.head(embs, targets)
                    with torch.no_grad():
                        preds = self.head.cosine_scores(embs).argmax(dim=-1)
                else:
                    logits = self.head(embs)
                    preds = logits.argmax(dim=-1)

                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

                bs = targets.shape[0]
                total_loss += float(loss.item()) * bs
                correct += int((preds == targets).sum().item())
                total += bs

            if epoch == 1 or epoch == epochs or epoch % 5 == 0:
                print(
                    f"[model] Epoch {epoch:02d}/{epochs:02d} | "
                    f"loss={total_loss / max(1, total):.4f} | crop_acc={correct / max(1, total):.4f}"
                )
        self.head.eval()

    @torch.inference_mode()
    def score_embedding(self, emb: torch.Tensor) -> dict[str, float]:
        """Score a single or batched 192-d L2-normalized embedding against enrolled speakers."""
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)
        emb = emb.to(self.device, dtype=torch.float32)

        if self.mode == "centroid":
            if self.centroids is None:
                raise RuntimeError("Centroids not initialized. Call fit_centroids() or load() first.")
            raw_scores = F.linear(emb, self.centroids).clamp(-1.0, 1.0)[0]
        elif self.mode == "aam_softmax":
            if not isinstance(self.head, AAMSoftmaxHead):
                raise RuntimeError("AAMSoftmaxHead not initialized.")
            raw_scores = self.head.cosine_scores(emb)[0]
        elif self.mode == "linear":
            if self.head is None:
                raise RuntimeError("Linear head not initialized.")
            logits = self.head(emb)
            raw_scores = F.softmax(logits, dim=-1)[0]
        else:
            raise ValueError(f"Unsupported mode: {self.mode!r}")

        return {spk: float(raw_scores[i].item()) for i, spk in enumerate(self.speakers)}

    @torch.inference_mode()
    def predict_window(
        self,
        pcm_16k: np.ndarray | torch.Tensor,
        *,
        apply_vad: bool = True,
    ) -> dict[str, object]:
        """Predict speaker identity for a single 16 kHz mono audio window.

        Args:
            pcm_16k: 16 kHz mono waveform (``float32`` in ``[-1, 1]`` or ``int16`` PCM).
            apply_vad: If True and Silero VAD detects ``< vad_threshold`` active speech,
                skips ECAPA inference and returns ``"Silence"``.

        Returns:
            ``{"speaker_id": str, "confidence": float, "scores": dict[str, float]}``
        """
        wav = to_16k_float_tensor(pcm_16k)
        if wav.numel() == 0:
            return {
                "speaker_id": "Silence",
                "confidence": 0.0,
                "scores": {spk: 0.0 for spk in self.speakers},
            }

        if apply_vad and self.vad is not None:
            if self.vad.speech_ratio(wav) < self.vad_threshold:
                return {
                    "speaker_id": "Silence",
                    "confidence": 0.0,
                    "scores": {spk: 0.0 for spk in self.speakers},
                }

        emb = self.extract_embeddings(wav.unsqueeze(0))
        scores = self.score_embedding(emb)
        best_spk = max(scores, key=scores.__getitem__)
        confidence = float(scores[best_spk])
        predicted = best_spk if confidence >= self.unknown_threshold else "Unknown"
        return {
            "speaker_id": predicted,
            "confidence": confidence,
            "scores": scores,
        }

    def save(self, checkpoint_path: str | Path) -> Path:
        """Save enrollment centroids or trained classifier head + metadata to a ``.pt`` file."""
        out_path = Path(checkpoint_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "speakers": self.speakers,
            "mode": self.mode,
            "ecapa_source": self.ecapa_source,
            "ecapa_savedir": self.ecapa_savedir,
            "unknown_threshold": self.unknown_threshold,
            "vad_threshold": self.vad_threshold,
            "sample_rate": SAMPLE_RATE,
            "window_samples": WINDOW_SAMPLES,
            "centroids": self.centroids.detach().cpu() if self.centroids is not None else None,
            "head_state_dict": self.head.state_dict() if self.head is not None else None,
        }
        torch.save(payload, out_path)
        print(f"[model] Saved checkpoint ({self.mode}, {len(self.speakers)} speakers) -> '{out_path}'.")
        return out_path

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        device: str | None = None,
        vad: SileroVAD | None = None,
        load_vad: bool = True,
    ) -> "SpeakerIdentifier":
        """Restore a saved ``SpeakerIdentifier`` checkpoint."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: '{ckpt_path}'")

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        instance = cls(
            speakers=payload["speakers"],
            mode=payload["mode"],
            ecapa_source=payload.get("ecapa_source", ECAPA_SOURCE),
            ecapa_savedir=payload.get("ecapa_savedir", "pretrained_models/spkrec-ecapa-voxceleb"),
            unknown_threshold=float(payload.get("unknown_threshold", 0.25)),
            vad_threshold=float(payload.get("vad_threshold", DEFAULT_VAD_SPEECH_RATIO)),
            device=device,
            vad=vad,
            load_vad=load_vad,
        )
        if payload.get("centroids") is not None:
            instance.centroids = payload["centroids"].to(instance.device)
        if payload.get("head_state_dict") is not None and instance.head is not None:
            instance.head.load_state_dict(payload["head_state_dict"])
            instance.head.to(instance.device).eval()
        return instance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/enroll ECAPA-TDNN closed-set speaker identifier.")
    parser.add_argument("--train-manifest", type=Path, default=Path("data/manifests/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/speaker_id.pt"))
    parser.add_argument("--mode", choices=("centroid", "aam_softmax", "linear"), default="centroid")
    parser.add_argument("--crops-per-utt", type=int, default=20, help="Random 1.5s crops per training utterance/epoch.")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs for classifier heads.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--augment", action="store_true", help="Enable on-the-fly noise & reverb augmentation.")
    parser.add_argument("--unknown-threshold", type=float, default=0.25)
    parser.add_argument("--vad-threshold", type=float, default=DEFAULT_VAD_SPEECH_RATIO)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vad = SileroVAD()
    dataset = SpeakerCropDataset(
        manifest_csv=args.train_manifest,
        crop_samples=WINDOW_SAMPLES,
        crops_per_utt=args.crops_per_utt,
        strip_vad=True,
        vad=vad,
        augment=args.augment,
    )
    identifier = SpeakerIdentifier(
        speakers=dataset.speakers,
        mode=args.mode,
        unknown_threshold=args.unknown_threshold,
        vad_threshold=args.vad_threshold,
        device=args.device,
        vad=vad,
    )
    if args.mode == "centroid":
        identifier.fit_centroids(dataset, batch_size=args.batch_size)
    else:
        identifier.fit_classifier(
            dataset,
            head_type=args.mode,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
    identifier.save(args.output)


if __name__ == "__main__":
    main()
