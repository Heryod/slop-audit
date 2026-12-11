"""Unit tests for M3: Playwright GraphQL payload extraction and DM->both promotion."""

from __future__ import annotations

import json
from pathlib import Path

from reelscope.collectors.feed_playwright import (
    extract_reels_from_payload,
    persist_extracted_feed_reel,
)
from reelscope.models import ReelRecord
from reelscope.storage.db import Database

FEED_FIXTURE = Path(__file__).parent / "fixtures" / "feed_graphql_sample.json"


def test_extract_reels_from_graphql_payload() -> None:
    payload = json.loads(FEED_FIXTURE.read_text(encoding="utf-8"))
    reels = extract_reels_from_payload(payload)

    # Duplicate FEEDAI001 in fixture should be deduplicated cleanly.
    assert [r.reel_id for r in reels] == ["FEEDHUM01", "FEEDAI001", "OVERLAP01"]

    hum, ai, overlap = reels
    assert hum.author_handle == "demo_human_vlogger"
    assert hum.caption == "Morning coffee walk in Gdansk"
    assert hum.duration_sec == 16.4
    assert hum.ig_ai_label is None
    assert hum.video_download_url == "https://cdn.example.invalid/feedhum01.mp4"

    assert ai.ig_ai_label is True
    assert ai.author_handle == "sora_demo_studio"

    assert overlap.reel_id == "OVERLAP01"


def test_persist_extracted_feed_reel_promotes_dm_to_both_and_skips_repeat() -> None:
    payload = json.loads(FEED_FIXTURE.read_text(encoding="utf-8"))
    reels = {r.reel_id: r for r in extract_reels_from_payload(payload)}

    with Database(":memory:") as db:
        db.init_schema()
        db.upsert_reel(
            ReelRecord(
                reel_id="OVERLAP01",
                url="https://www.instagram.com/reel/OVERLAP01/",
                source="dm",
                availability="unknown",
            )
        )

        # Persisting an overlap reel from feed must upgrade source to 'both' and count as new.
        assert persist_extracted_feed_reel(db, reels["OVERLAP01"]) is True
        merged = db.get_reel("OVERLAP01")
        assert merged is not None
        assert merged.source == "both"
        assert merged.availability == "available"
        assert merged.duration_sec == 22.0

        # Second time without force must skip because it's already in feed cohort.
        assert persist_extracted_feed_reel(db, reels["OVERLAP01"]) is False
        assert persist_extracted_feed_reel(db, reels["OVERLAP01"], force=True) is True
