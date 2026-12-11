"""Unit tests for M1: SQLite storage idempotency, source merging, and resumability."""

from __future__ import annotations

from pathlib import Path

from reelscope.models import (
    AIDetectionResult,
    DMShareEvent,
    FeedSessionRecord,
    GroundTruthLabel,
    ReelRecord,
)
from reelscope.storage.db import Database


def test_init_schema_idempotent(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "reelscope.db"
    with Database(db_file) as db:
        db.init_schema()
        db.init_schema()
        status = db.get_pipeline_status()
        assert status["total_reels"] == 0
        assert status["dm_events"] == 0


def test_upsert_reel_source_promotion_and_coalesce() -> None:
    with Database(":memory:") as db:
        db.init_schema()

        dm_reel = ReelRecord(
            reel_id="REEL0001",
            url="https://www.instagram.com/reel/REEL0001/",
            source="dm",
            author_handle="creator_alpha",
            caption="DM caption",
            availability="unknown",
            captured_at="2026-01-01T10:00:00Z",
            updated_at="2026-01-01T10:00:00Z",
        )
        db.upsert_reel(dm_reel)

        # Upsert from feed with partial metadata: source must promote to 'both',
        # existing caption/author_handle/captured_at must be preserved.
        feed_reel = ReelRecord(
            reel_id="REEL0001",
            url="https://www.instagram.com/reel/REEL0001/",
            source="feed",
            author_handle=None,
            caption=None,
            duration_sec=14.5,
            ig_ai_label=True,
            availability="available",
            video_path="data/media/videos/REEL0001.mp4",
            captured_at="2026-02-01T12:00:00Z",
            updated_at="2026-02-01T12:00:00Z",
        )
        db.upsert_reel(feed_reel)

        merged = db.get_reel("REEL0001")
        assert merged is not None
        assert merged.source == "both"
        assert merged.author_handle == "creator_alpha"
        assert merged.caption == "DM caption"
        assert merged.duration_sec == 14.5
        assert merged.ig_ai_label is True
        assert merged.availability == "available"
        assert merged.video_path == "data/media/videos/REEL0001.mp4"
        assert merged.captured_at == "2026-01-01T10:00:00Z"


def test_dm_events_and_assessments_idempotency() -> None:
    with Database(":memory:") as db:
        db.init_schema()
        db.upsert_reel(
            ReelRecord(
                reel_id="REEL0002",
                url="https://www.instagram.com/reel/REEL0002/",
                source="dm",
                availability="available",
            )
        )

        event = DMShareEvent(
            event_id="evt_0001",
            reel_id="REEL0002",
            thread_id="thread_a",
            thread_name="Alex",
            sender="Alex",
            timestamp_ms=1700000000000,
            reaction_count=2,
            is_from_me=False,
        )
        assert db.insert_dm_event(event) is True
        assert db.insert_dm_event(event) is False
        assert len(db.list_dm_events()) == 1

        # Same (reel_id, detector_version) updates; different version keeps both rows.
        db.upsert_ai_assessment(
            AIDetectionResult(
                reel_id="REEL0002",
                detector_version="v1.0.0",
                final_label="uncertain",
                confidence=0.4,
                assessed_at="2026-01-01T00:00:00Z",
            )
        )
        db.upsert_ai_assessment(
            AIDetectionResult(
                reel_id="REEL0002",
                detector_version="v1.0.0",
                final_label="human",
                confidence=0.88,
                visual_score=0.12,
                assessed_at="2026-01-02T00:00:00Z",
            )
        )
        db.upsert_ai_assessment(
            AIDetectionResult(
                reel_id="REEL0002",
                detector_version="v1.1.0",
                final_label="ai_hybrid",
                confidence=0.75,
                assessed_at="2026-01-03T00:00:00Z",
            )
        )

        v10 = db.list_assessments("v1.0.0")
        assert len(v10) == 1
        assert v10[0].final_label == "human"
        assert db.get_latest_detector_version() == "v1.1.0"
        assert len(db.list_assessments()) == 1


def test_resumability_queries_and_pipeline_status() -> None:
    with Database(":memory:") as db:
        db.init_schema()
        reels = [
            ReelRecord(
                reel_id="DM_NEW",
                url="https://www.instagram.com/reel/DM_NEW/",
                source="dm",
                availability="unknown",
            ),
            ReelRecord(
                reel_id="DM_DELETED",
                url="https://www.instagram.com/reel/DM_DELETED/",
                source="dm",
                availability="deleted",
            ),
            ReelRecord(
                reel_id="DM_PRIVATE",
                url="https://www.instagram.com/reel/DM_PRIVATE/",
                source="dm",
                availability="private",
            ),
            ReelRecord(
                reel_id="FEED_VID",
                url="https://www.instagram.com/reel/FEED_VID/",
                source="feed",
                availability="available",
                video_path="data/media/videos/FEED_VID.mp4",
            ),
            ReelRecord(
                reel_id="FEED_PREPPED",
                url="https://www.instagram.com/reel/FEED_PREPPED/",
                source="feed",
                availability="available",
                video_path="data/media/videos/FEED_PREPPED.mp4",
                frames_dir="data/media/frames/FEED_PREPPED",
                audio_path="data/media/audio/FEED_PREPPED.wav",
            ),
        ]
        for r in reels:
            db.upsert_reel(r)

        assert [r.reel_id for r in db.get_reels_needing_download()] == ["DM_NEW"]
        assert len(db.get_reels_needing_download(force=True)) == 3

        assert [r.reel_id for r in db.get_reels_needing_media_prep()] == ["FEED_VID"]
        assert len(db.get_reels_needing_media_prep(force=True)) == 2

        needing_det = [r.reel_id for r in db.get_reels_needing_detection("v1.0.0")]
        assert set(needing_det) == {"DM_NEW", "FEED_VID", "FEED_PREPPED"}

        db.upsert_ai_assessment(
            AIDetectionResult(
                reel_id="FEED_PREPPED",
                detector_version="v1.0.0",
                final_label="ai_full_video",
                confidence=0.91,
            )
        )
        needing_det_after = [r.reel_id for r in db.get_reels_needing_detection("v1.0.0")]
        assert "FEED_PREPPED" not in needing_det_after
        assert len(db.get_reels_needing_detection("v1.0.0", force=True)) == 3

        db.upsert_ground_truth(
            GroundTruthLabel(reel_id="FEED_PREPPED", human_label="ai_full_video")
        )
        db.upsert_feed_session(
            FeedSessionRecord(session_id="s1", started_at="2026-01-01T00:00:00Z")
        )

        status = db.get_pipeline_status()
        assert status["total_reels"] == 5
        assert status["videos_downloaded"] == 2
        assert status["frames_extracted"] == 1
        assert status["audio_extracted"] == 1
        assert status["ground_truth_labels"] == 1
        assert status["feed_sessions"] == 1
        assert status["assessments_by_version"] == {"v1.0.0": 1}
