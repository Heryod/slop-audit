"""Deterministic multi-signal AI ensemble fusion and batch runner."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from typing import Any, Literal

from reelscope.config import AppConfig, EnsembleConfig
from reelscope.detectors.audio_detector import AudioDetector
from reelscope.detectors.base import BaseDetector, load_media_artifacts
from reelscope.detectors.metadata_rules import MetadataRulesDetector
from reelscope.detectors.vlm_detector import VLMDetector
from reelscope.models import (
    AIDetectionResult,
    AILabel,
    DetectionSummary,
    DetectorSignal,
    ReelRecord,
    ReelSource,
)
from reelscope.storage.db import Database
from reelscope.utils import clamp, json_dumps_canonical, utc_now_iso

logger = logging.getLogger(__name__)


class EnsembleClassifier:
    """Combines visual, audio, and metadata signals into a calibrated 5-class result."""

    def __init__(self, config: EnsembleConfig, detector_version: str) -> None:
        self._cfg = config
        self._detector_version = detector_version

    def fuse(self, reel: ReelRecord, signals: list[DetectorSignal]) -> AIDetectionResult:
        by_source: dict[str, DetectorSignal] = {s.signal_source: s for s in signals}
        visual = by_source.get("visual")
        audio = by_source.get("audio")
        metadata = by_source.get("metadata")

        visual_score = visual.score if (visual and visual.available) else None
        audio_score = audio.score if (audio and audio.available) else None
        metadata_flag = bool(
            metadata and metadata.available and metadata.flags.get("metadata_flag", False)
        )

        evidence: list[str] = []
        for sig in signals:
            for line in sig.evidence:
                evidence.append(f"[{sig.detector_name}] {line}")
            if not sig.available and sig.error:
                evidence.append(f"[{sig.detector_name}] unavailable: {sig.error}")

        signals_payload: dict[str, Any] = {
            sig.detector_name: {
                "signal_source": sig.signal_source,
                "available": sig.available,
                "score": sig.score,
                "predicted_label": sig.predicted_label,
                "confidence": sig.confidence,
                "flags": sig.flags,
                "error": sig.error,
            }
            for sig in signals
        }

        usable = [s for s in signals if s.available and s.score is not None]
        visual_usable = visual is not None and visual.available and visual.score is not None
        audio_usable = audio is not None and audio.available and audio.score is not None
        metadata_score = (
            metadata.score
            if (metadata and metadata.available and metadata.score is not None)
            else 0.0
        )

        # Guard: insufficient signal if neither visual nor audio is available and metadata is negative
        if not visual_usable and not audio_usable and not metadata_flag and metadata_score <= 0.35:
            evidence.append("[ensemble] Insufficient media/metadata signals for classification")
            return AIDetectionResult(
                reel_id=reel.reel_id,
                detector_version=self._detector_version,
                final_label="uncertain",
                confidence=0.0,
                visual_score=visual_score,
                audio_score=audio_score,
                metadata_flag=metadata_flag,
                signals_json=json_dumps_canonical(signals_payload),
                evidence_json=json_dumps_canonical(evidence),
                assessed_at=utc_now_iso(),
            )

        base_weights = {
            "visual": self._cfg.weight_visual,
            "audio": self._cfg.weight_audio,
            "metadata": self._cfg.weight_metadata,
        }
        eff_weights = [
            base_weights.get(s.signal_source, 0.1) * max(s.confidence, 0.10) for s in usable
        ]
        total_w = sum(eff_weights)
        norm_weights = [w / total_w for w in eff_weights]

        fused_score = sum(w * float(s.score) for w, s in zip(norm_weights, usable, strict=True))
        fused_conf = sum(w * s.confidence for w, s in zip(norm_weights, usable, strict=True))

        # Platform / C2PA provenance floor
        if metadata_flag:
            fused_score = max(fused_score, self._cfg.metadata_floor_score)
            fused_conf = max(fused_conf, 0.85)
            evidence.append(
                f"[ensemble] Metadata provenance flag enforced AI floor ({fused_score:.2f})"
            )

        final_label: AILabel
        final_confidence: float

        # Hybrid check: low-AI visuals + high-AI synthetic audio/voiceover
        if (
            visual_usable
            and audio_usable
            and visual is not None
            and audio is not None
            and visual.score is not None
            and audio.score is not None
            and visual.score <= self._cfg.hybrid_visual_max
            and audio.score >= self._cfg.hybrid_audio_min
            and audio.confidence >= 0.55
        ):
            final_label = "ai_hybrid"
            final_confidence = clamp((visual.confidence + audio.confidence) / 2.0)
            evidence.append(
                "[ensemble] Real/low-AI visuals combined with high-AI audio/voiceover signal -> ai_hybrid"
            )
        # Unresolved strong high-confidence conflict between visual and audio
        elif (
            visual_usable
            and audio_usable
            and visual is not None
            and audio is not None
            and visual.score is not None
            and audio.score is not None
            and visual.confidence >= 0.65
            and audio.confidence >= 0.65
            and abs(visual.score - audio.score) >= self._cfg.conflict_delta
            and not metadata_flag
        ):
            final_label = "uncertain"
            final_confidence = clamp(min(fused_conf, 0.40))
            evidence.append(
                "[ensemble] Strong conflict between visual and audio signals -> uncertain"
            )
        # Standard 5-class decision tree
        elif fused_conf < self._cfg.min_confidence:
            final_label = "uncertain"
            final_confidence = clamp(fused_conf)
            evidence.append(
                f"[ensemble] Fused confidence ({fused_conf:.2f}) below threshold ({self._cfg.min_confidence:.2f}) -> uncertain"
            )
        elif fused_score >= self._cfg.ai_threshold:
            if (
                visual_usable
                and visual is not None
                and (
                    visual.flags.get("is_slideshow") is True
                    or visual.predicted_label == "ai_slideshow"
                )
            ):
                final_label = "ai_slideshow"
            elif visual_usable and visual is not None and visual.predicted_label == "ai_hybrid":
                final_label = "ai_hybrid"
            elif visual_usable and visual is not None and visual.predicted_label == "ai_full_video":
                final_label = "ai_full_video"
            elif audio_usable and audio is not None and audio.predicted_label == "ai_hybrid":
                final_label = "ai_hybrid"
            else:
                final_label = "ai_full_video"
            final_confidence = clamp(fused_conf)
            evidence.append(
                f"[ensemble] Fused score {fused_score:.2f} >= {self._cfg.ai_threshold:.2f} -> {final_label}"
            )
        elif fused_score <= self._cfg.human_threshold:
            final_label = "human"
            final_confidence = clamp(fused_conf)
            evidence.append(
                f"[ensemble] Fused score {fused_score:.2f} <= {self._cfg.human_threshold:.2f} -> human"
            )
        else:
            final_label = "uncertain"
            final_confidence = clamp(min(fused_conf, 0.49))
            evidence.append(
                f"[ensemble] Fused score {fused_score:.2f} in ambiguous band -> uncertain"
            )

        return AIDetectionResult(
            reel_id=reel.reel_id,
            detector_version=self._detector_version,
            final_label=final_label,
            confidence=round(final_confidence, 4),
            visual_score=None if visual_score is None else round(visual_score, 4),
            audio_score=None if audio_score is None else round(audio_score, 4),
            metadata_flag=metadata_flag,
            signals_json=json_dumps_canonical(signals_payload),
            evidence_json=json_dumps_canonical(evidence),
            assessed_at=utc_now_iso(),
        )


def build_default_detectors(config: AppConfig) -> list[BaseDetector]:
    """Instantiate the standard 3-signal detector suite from AppConfig."""
    return [
        MetadataRulesDetector(config.rubric),
        VLMDetector(config),
        AudioDetector(config),
    ]


def run_detection_pipeline(
    db: Database,
    config: AppConfig,
    detectors: Sequence[BaseDetector] | None = None,
    source: ReelSource | Literal["all"] = "all",
    batch_size: int | None = None,
    force: bool = False,
) -> DetectionSummary:
    """Run multi-signal AI detection over pending Reels and store results in SQLite."""
    version = config.rubric.detector_version
    summary = DetectionSummary(detector_version=version)
    limit = batch_size if batch_size is not None else config.detection.default_batch_size

    candidates = db.get_reels_needing_detection(
        detector_version=version,
        source=source,
        limit=limit,
        force=force,
    )
    if not candidates:
        logger.info("No reels pending detection for detector_version=%s.", version)
        return summary

    active_detectors: Sequence[BaseDetector] = (
        detectors if detectors is not None else build_default_detectors(config)
    )
    ensemble = EnsembleClassifier(config.ensemble, detector_version=version)
    counts: Counter[str] = Counter()

    for reel in candidates:
        summary.attempted += 1
        try:
            artifacts = load_media_artifacts(reel)
            signals = [detector.detect(reel, artifacts) for detector in active_detectors]
            result = ensemble.fuse(reel, signals)
            db.upsert_ai_assessment(result)
            summary.assessed += 1
            counts[result.final_label] += 1
        except Exception as exc:
            logger.error("Detection pipeline failed for %s: %s", reel.reel_id, exc)
            summary.failed += 1

    summary.label_counts = dict(counts)
    logger.info(
        "Detection complete (version=%s): attempted=%d assessed=%d failed=%d labels=%s",
        version,
        summary.attempted,
        summary.assessed,
        summary.failed,
        summary.label_counts,
    )
    return summary
