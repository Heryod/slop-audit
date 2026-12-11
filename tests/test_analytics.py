"""Unit tests for M5: DM stats, AI calibration, Feed vs DM comparison, and labeling script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from reelscope.analytics.ai_stats import compute_ai_analytics
from reelscope.analytics.comparison import (
    compute_feed_vs_dm_comparison,
    two_proportion_z_test,
    wilson_confidence_interval,
)
from reelscope.analytics.dm_stats import compute_dm_analytics
from reelscope.models import (
    AIDetectionResult,
    DMShareEvent,
    GroundTruthLabel,
    ReelRecord,
)
from reelscope.storage.db import Database


def _load_label_script() -> object:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "label_sample.py"
    spec = importlib.util.spec_from_file_location("label_sample", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed_analytics_db(db: Database) -> None:
    db.init_schema()
    reels = [
        # Feed-only reels (3 AI, 1 human)
        ReelRecord(
            "F_AI1",
            "https://www.instagram.com/reel/F_AI1/",
            "feed",
            "ai_studio",
            duration_sec=10.0,
            availability="available",
        ),
        ReelRecord(
            "F_AI2",
            "https://www.instagram.com/reel/F_AI2/",
            "feed",
            "ai_studio",
            duration_sec=12.0,
            availability="available",
        ),
        ReelRecord(
            "F_SLIDE",
            "https://www.instagram.com/reel/F_SLIDE/",
            "feed",
            "slop_maker",
            duration_sec=8.0,
            availability="available",
        ),
        ReelRecord(
            "F_HUM1",
            "https://www.instagram.com/reel/F_HUM1/",
            "feed",
            "shared_creator",
            duration_sec=25.0,
            availability="available",
        ),
        # Overlap reel (both Feed and DM)
        ReelRecord(
            "BOTH_HYB",
            "https://www.instagram.com/reel/BOTH_HYB/",
            "both",
            "shared_creator",
            duration_sec=15.0,
            availability="available",
        ),
        # DM-only reels (3 human, 1 deleted)
        ReelRecord(
            "D_HUM1",
            "https://www.instagram.com/reel/D_HUM1/",
            "dm",
            "friend_creator",
            duration_sec=30.0,
            availability="available",
        ),
        ReelRecord(
            "D_HUM2",
            "https://www.instagram.com/reel/D_HUM2/",
            "dm",
            "friend_creator",
            duration_sec=20.0,
            availability="available",
        ),
        ReelRecord(
            "D_UNC",
            "https://www.instagram.com/reel/D_UNC/",
            "dm",
            "friend_creator",
            duration_sec=18.0,
            availability="available",
        ),
        ReelRecord(
            "D_DEL", "https://www.instagram.com/reel/D_DEL/", "dm", None, availability="deleted"
        ),
    ]
    for r in reels:
        db.upsert_reel(r)

    dm_events = [
        DMShareEvent(
            "e1",
            "D_HUM1",
            "t_alex",
            "Alex",
            "Alex",
            1735732800000,
            reaction_count=2,
            is_from_me=False,
        ),
        DMShareEvent(
            "e2", "D_HUM2", "t_alex", "Alex", "Me", 1735736400000, reaction_count=1, is_from_me=True
        ),
        DMShareEvent(
            "e3",
            "BOTH_HYB",
            "t_maja",
            "Maja",
            "Maja",
            1738411200000,
            reaction_count=0,
            is_from_me=False,
        ),
        DMShareEvent(
            "e4", "D_DEL", "t_maja", "Maja", "Me", 1738414800000, reaction_count=1, is_from_me=True
        ),
    ]
    for ev in dm_events:
        db.insert_dm_event(ev)

    assessments = [
        AIDetectionResult(
            "F_AI1",
            "v1.0.0",
            "ai_full_video",
            0.92,
            visual_score=0.92,
            audio_score=0.70,
            metadata_flag=True,
        ),
        AIDetectionResult("F_AI2", "v1.0.0", "ai_full_video", 0.88, visual_score=0.88),
        AIDetectionResult("F_SLIDE", "v1.0.0", "ai_slideshow", 0.85, visual_score=0.86),
        AIDetectionResult("F_HUM1", "v1.0.0", "human", 0.90, visual_score=0.10, audio_score=0.15),
        AIDetectionResult(
            "BOTH_HYB", "v1.0.0", "ai_hybrid", 0.78, visual_score=0.25, audio_score=0.82
        ),
        AIDetectionResult("D_HUM1", "v1.0.0", "human", 0.91, visual_score=0.12),
        AIDetectionResult("D_HUM2", "v1.0.0", "human", 0.89, visual_score=0.14),
        AIDetectionResult("D_UNC", "v1.0.0", "uncertain", 0.35, visual_score=0.50),
    ]
    for a in assessments:
        db.upsert_ai_assessment(a)

    gt = [
        GroundTruthLabel("F_AI1", "ai_full_video"),
        GroundTruthLabel("F_AI2", "ai_full_video"),
        GroundTruthLabel("F_SLIDE", "ai_slideshow"),
        GroundTruthLabel("F_HUM1", "human"),
        GroundTruthLabel("BOTH_HYB", "ai_hybrid"),
        GroundTruthLabel("D_HUM1", "human"),
        GroundTruthLabel("D_HUM2", "ai_hybrid"),  # 1 false negative for realistic calibration
    ]
    for g in gt:
        db.upsert_ground_truth(g)


def test_dm_analytics() -> None:
    with Database(":memory:") as db:
        _seed_analytics_db(db)
        dm = compute_dm_analytics(db)
        assert dm.total_events == 4
        assert dm.unique_reels == 4
        assert dm.unique_threads == 2
        assert dm.sent_by_me_count == 2
        assert dm.received_count == 2
        assert dm.avg_reactions_per_event == 1.0
        assert dm.availability_counts["deleted"] == 1
        assert dm.hourly_weekday_matrix.shape == (7, 24)
        assert int(dm.hourly_weekday_matrix.values.sum()) == 4
        assert list(dm.monthly_volume["year_month"]) == ["2025-01", "2025-02"]
        assert set(dm.top_threads["reciprocity_ratio"]) == {0.5}


def test_ai_analytics_and_calibration() -> None:
    with Database(":memory:") as db:
        _seed_analytics_db(db)
        ai = compute_ai_analytics(db)
        assert ai.detector_version == "v1.0.0"
        assert ai.total_assessed == 8
        assert ai.overall_ai_share == pytest.approx(0.5)
        assert ai.overall_ai_share_excluding_uncertain == pytest.approx(4 / 7, abs=1e-4)
        assert ai.signal_coverage["visual_pct"] == 100.0
        assert ai.calibration is not None
        assert ai.calibration.sample_size == 7
        assert ai.calibration.accuracy == pytest.approx(6 / 7, abs=1e-4)
        assert ai.calibration.binary_precision == 1.0
        assert ai.calibration.binary_recall == pytest.approx(0.8)
        assert ai.calibration.specificity == 1.0
        assert ai.calibration.rogan_gladen_adjusted_prevalence is not None
        assert ai.calibration.confusion_matrix.shape == (5, 5)


def test_comparison_math_and_cohorts() -> None:
    ci = wilson_confidence_interval(50, 100)
    assert ci is not None
    assert 0.39 < ci[0] < 0.41
    assert 0.59 < ci[1] < 0.61
    assert wilson_confidence_interval(0, 0) is None

    z, p = two_proportion_z_test(80, 100, 20, 100)
    assert z is not None and z > 5.0
    assert p is not None and p < 0.001

    with Database(":memory:") as db:
        _seed_analytics_db(db)
        comp = compute_feed_vs_dm_comparison(db)
        assert comp.overlap_reel_count == 1
        # Feed cohort: F_AI1, F_AI2, F_SLIDE, F_HUM1, BOTH_HYB -> 4/5 = 0.8
        assert comp.feed_assessed_count == 5
        assert comp.feed_ai_count == 4
        assert comp.feed_ai_rate == pytest.approx(0.8)
        # DM cohort: BOTH_HYB, D_HUM1, D_HUM2, D_UNC -> 1/4 = 0.25
        assert comp.dm_assessed_count == 4
        assert comp.dm_ai_count == 1
        assert comp.dm_ai_rate == pytest.approx(0.25)
        assert comp.rate_delta_feed_minus_dm == pytest.approx(0.55)
        assert list(comp.shared_creators["author_handle"]) == ["shared_creator"]


def test_label_sample_stratification_and_csv_roundtrip(tmp_path: Path) -> None:
    label_mod = _load_label_script()
    with Database(":memory:") as db:
        _seed_analytics_db(db)
        # Only D_UNC is unlabeled and available (D_DEL is deleted, 7 others are labeled)
        sample = label_mod.select_sample_reels(db, count=5, strategy="stratified", seed=42)
        assert [r.reel_id for r in sample] == ["D_UNC"]

        csv_path = tmp_path / "manual_labels.csv"
        exported = label_mod.export_ground_truth_csv(db, csv_path)
        assert exported == 7
        assert csv_path.exists()

    # Re-import CSV into a fresh DB containing the same reels
    with Database(":memory:") as db2:
        _seed_analytics_db(db2)
        db2.conn.execute("DELETE FROM ground_truth")
        db2.conn.commit()
        imported = label_mod.import_ground_truth_csv(db2, csv_path)
        assert imported == 7
        assert len(db2.list_ground_truth()) == 7
