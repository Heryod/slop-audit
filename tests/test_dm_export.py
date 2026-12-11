"""Unit tests for M2: Instagram DM export parser and mojibake repair."""

from __future__ import annotations

import json
from pathlib import Path

from reelscope.collectors.dm_export import ingest_dm_export
from reelscope.storage.db import Database

FIXTURE_EXPORT_DIR = Path(__file__).parent / "fixtures" / "ig_export_sample"


def test_ingest_dm_export_repairs_mojibake_and_is_idempotent() -> None:
    with Database(":memory:") as db:
        db.init_schema()

        summary1 = ingest_dm_export(db, FIXTURE_EXPORT_DIR, my_display_name="Alex Nowak")
        assert summary1.files_scanned == 2
        assert summary1.threads_processed == 2
        assert summary1.messages_scanned == 5
        assert summary1.dm_events_inserted == 4
        assert summary1.unique_reels_upserted == 3
        assert summary1.warnings == 0

        # Re-ingesting the same export must insert zero duplicate DM events.
        summary2 = ingest_dm_export(db, FIXTURE_EXPORT_DIR, my_display_name="Alex Nowak")
        assert summary2.dm_events_inserted == 0
        assert len(db.list_dm_events()) == 4

        reel1 = db.get_reel("DMREEL001")
        assert reel1 is not None
        assert reel1.url == "https://www.instagram.com/reel/DMREEL001/"
        assert reel1.author_handle == "demo_creator_alpha"
        assert reel1.caption == "Sprawdź ten filmik żółć 🔥"

        events = db.list_dm_events()
        first_event = events[0]
        assert first_event.thread_name == "Łukasz Testowy"
        assert first_event.sender == "Łukasz Testowy"
        assert first_event.is_from_me is False
        assert first_event.reaction_count == 1
        assert json.loads(first_event.reactions_json) == [{"actor": "Alex Nowak", "reaction": "🔥"}]

        # Sent by Alex Nowak -> is_from_me True
        sent_events = [e for e in events if e.is_from_me]
        assert len(sent_events) == 2
        assert {e.reel_id for e in sent_events} == {"DMREEL001", "DMREEL002"}


def test_ingest_dm_export_infers_owner_and_handles_malformed_json(tmp_path: Path) -> None:
    # Copy-free test: use fixture for owner inference without explicit display name
    with Database(":memory:") as db:
        db.init_schema()
        ingest_dm_export(db, FIXTURE_EXPORT_DIR, my_display_name=None)
        sent_events = [e for e in db.list_dm_events() if e.is_from_me]
        assert len(sent_events) == 2

    # Malformed JSON file logs warning without crashing
    bad_dir = tmp_path / "messages" / "inbox" / "broken_thread"
    bad_dir.mkdir(parents=True)
    (bad_dir / "message_1.json").write_text("{not valid json", encoding="utf-8")
    (bad_dir / "message_2.json").write_text(json.dumps({"title": "No messages"}), encoding="utf-8")

    with Database(":memory:") as db:
        db.init_schema()
        summary = ingest_dm_export(db, tmp_path)
        assert summary.files_scanned == 2
        assert summary.warnings == 2
        assert summary.dm_events_inserted == 0
