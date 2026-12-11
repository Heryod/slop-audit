"""Unit tests for M4: EnsembleClassifier 5-class fusion rules and batch pipeline."""

from __future__ import annotations

from reelscope.config import load_config
from reelscope.detectors.base import BaseDetector
from reelscope.detectors.ensemble import EnsembleClassifier, run_detection_pipeline
from reelscope.models import DetectorSignal, MediaArtifacts, ReelRecord
from reelscope.storage.db import Database


def _make_reel(reel_id: str = "R1") -> ReelRecord:
    return ReelRecord(
        reel_id=reel_id,
        url=f"https://www.instagram.com/reel/{reel_id}/",
        source="feed",
        availability="available",
    )


def test_ensemble_classifies_all_five_categories() -> None:
    cfg = load_config(load_env=False)
    ens = EnsembleClassifier(cfg.ensemble, detector_version="v1.0.0")
    reel = _make_reel()

    # 1. human
    res_human = ens.fuse(
        reel,
        [
            DetectorSignal(
                "vlm", "visual", True, score=0.10, predicted_label="human", confidence=0.90
            ),
            DetectorSignal(
                "aud", "audio", True, score=0.20, predicted_label="human", confidence=0.60
            ),
            DetectorSignal(
                "meta",
                "metadata",
                True,
                score=0.10,
                confidence=0.25,
                flags={"metadata_flag": False},
            ),
        ],
    )
    assert res_human.final_label == "human"
    assert res_human.confidence >= 0.60

    # 2. ai_full_video
    res_full = ens.fuse(
        reel,
        [
            DetectorSignal(
                "vlm", "visual", True, score=0.92, predicted_label="ai_full_video", confidence=0.90
            ),
            DetectorSignal(
                "meta",
                "metadata",
                True,
                score=0.10,
                confidence=0.25,
                flags={"metadata_flag": False},
            ),
        ],
    )
    assert res_full.final_label == "ai_full_video"

    # 3. ai_slideshow
    res_slide = ens.fuse(
        reel,
        [
            DetectorSignal(
                "vlm",
                "visual",
                True,
                score=0.88,
                predicted_label="ai_slideshow",
                confidence=0.85,
                flags={"is_slideshow": True},
            ),
            DetectorSignal(
                "meta",
                "metadata",
                True,
                score=0.10,
                confidence=0.25,
                flags={"metadata_flag": False},
            ),
        ],
    )
    assert res_slide.final_label == "ai_slideshow"

    # 4. ai_hybrid via real visuals + high-AI voiceover
    res_hybrid = ens.fuse(
        reel,
        [
            DetectorSignal(
                "vlm", "visual", True, score=0.18, predicted_label="human", confidence=0.85
            ),
            DetectorSignal(
                "aud", "audio", True, score=0.82, predicted_label="ai_hybrid", confidence=0.70
            ),
            DetectorSignal(
                "meta",
                "metadata",
                True,
                score=0.10,
                confidence=0.25,
                flags={"metadata_flag": False},
            ),
        ],
    )
    assert res_hybrid.final_label == "ai_hybrid"

    # 5. uncertain via zero usable media signals
    res_none = ens.fuse(
        reel,
        [
            DetectorSignal("vlm", "visual", False, error="No keyframes"),
            DetectorSignal("aud", "audio", False, error="No audio"),
            DetectorSignal(
                "meta",
                "metadata",
                True,
                score=0.10,
                confidence=0.25,
                flags={"metadata_flag": False},
            ),
        ],
    )
    assert res_none.final_label == "uncertain"
    assert res_none.confidence == 0.0


def test_ensemble_metadata_floor_and_conflict_rules() -> None:
    cfg = load_config(load_env=False)
    ens = EnsembleClassifier(cfg.ensemble, detector_version="v1.0.0")
    reel = _make_reel()

    # Platform AI Info flag overrides low visual score via provenance floor
    res_flag = ens.fuse(
        reel,
        [
            DetectorSignal(
                "vlm", "visual", True, score=0.30, predicted_label="human", confidence=0.70
            ),
            DetectorSignal(
                "meta", "metadata", True, score=0.95, confidence=0.95, flags={"metadata_flag": True}
            ),
        ],
    )
    assert res_flag.metadata_flag is True
    assert res_flag.final_label == "ai_full_video"
    assert res_flag.confidence >= 0.85

    # Strong high-confidence conflict (high visual AI, very low human audio, no flag) -> uncertain
    res_conflict = ens.fuse(
        reel,
        [
            DetectorSignal(
                "vlm", "visual", True, score=0.90, predicted_label="ai_full_video", confidence=0.80
            ),
            DetectorSignal(
                "aud", "audio", True, score=0.15, predicted_label="human", confidence=0.80
            ),
            DetectorSignal(
                "meta",
                "metadata",
                True,
                score=0.10,
                confidence=0.25,
                flags={"metadata_flag": False},
            ),
        ],
    )
    assert res_conflict.final_label == "uncertain"
    assert res_conflict.confidence <= 0.40


class _StaticDetector(BaseDetector):
    name = "static_visual"
    signal_source = "visual"

    def detect(self, reel: ReelRecord, artifacts: MediaArtifacts) -> DetectorSignal:
        return DetectorSignal(
            detector_name=self.name,
            signal_source=self.signal_source,
            available=True,
            score=0.90 if reel.reel_id.startswith("AI") else 0.12,
            predicted_label="ai_full_video" if reel.reel_id.startswith("AI") else "human",
            confidence=0.88,
            evidence=["mock visual signal"],
        )


def test_run_detection_pipeline_is_resumable() -> None:
    cfg = load_config(load_env=False)
    with Database(":memory:") as db:
        db.init_schema()
        db.upsert_reel(_make_reel("AI0001"))
        db.upsert_reel(_make_reel("HUM001"))

        summary1 = run_detection_pipeline(db, cfg, detectors=[_StaticDetector()])
        assert summary1.assessed == 2
        assert summary1.label_counts == {"ai_full_video": 1, "human": 1}

        # Second run skips already-assessed reels for the same detector_version.
        summary2 = run_detection_pipeline(db, cfg, detectors=[_StaticDetector()])
        assert summary2.attempted == 0
        assert summary2.assessed == 0
