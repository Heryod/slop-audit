"""End-to-end offline CLI integration tests for M7."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reelscope.cli import main
from reelscope.collectors.feed_playwright import (
    extract_reels_from_payload,
    persist_extracted_feed_reel,
)
from reelscope.detectors.base import BaseDetector
from reelscope.detectors.metadata_rules import MetadataRulesDetector
from reelscope.models import DetectorSignal, MediaArtifacts, ReelRecord
from reelscope.storage.db import Database

FIXTURE_IG_EXPORT = Path(__file__).parent / "fixtures" / "ig_export_sample"
FIXTURE_FEED_JSON = Path(__file__).parent / "fixtures" / "feed_graphql_sample.json"


class _MockVisualDetector(BaseDetector):
    name = "mock_vlm"
    signal_source = "visual"

    def detect(self, reel: ReelRecord, artifacts: MediaArtifacts) -> DetectorSignal:
        is_ai = bool(reel.ig_ai_label) or "AI" in reel.reel_id
        return DetectorSignal(
            detector_name=self.name,
            signal_source=self.signal_source,
            available=True,
            score=0.90 if is_ai else 0.12,
            predicted_label="ai_full_video" if is_ai else "human",
            confidence=0.88,
            evidence=["deterministic mock VLM output"],
        )


def test_cli_full_offline_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "e2e.db"
    report_md = tmp_path / "reports" / "final_report.md"
    figures_dir = tmp_path / "reports" / "figures"

    # 1. init-db
    assert main(["init-db", "--db", str(db_path)]) == 0
    assert db_path.exists()

    # 2. ingest-dm
    rc = main(
        [
            "ingest-dm",
            "--db",
            str(db_path),
            "--export-dir",
            str(FIXTURE_IG_EXPORT),
            "--my-username",
            "Alex Nowak",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "events_inserted=4" in out

    # 3. Seed feed reels from anonymized GraphQL fixture (simulating capture-feed)
    payload = json.loads(FIXTURE_FEED_JSON.read_text(encoding="utf-8"))
    with Database(db_path) as db:
        for item in extract_reels_from_payload(payload):
            persist_extracted_feed_reel(db, item)

    # 4. detect --skip-prep using mocked VLM detector (zero network/API calls)
    monkeypatch.setattr(
        "reelscope.detectors.ensemble.build_default_detectors",
        lambda cfg: [MetadataRulesDetector(cfg.rubric), _MockVisualDetector()],
    )
    rc_det = main(["detect", "--db", str(db_path), "--skip-prep", "--batch-size", "20"])
    assert rc_det == 0
    det_out = capsys.readouterr().out
    assert "assessed=5" in det_out

    # 5. status
    rc_status = main(["status", "--db", str(db_path)])
    assert rc_status == 0
    status_out = capsys.readouterr().out
    assert "Total Reels:           5" in status_out
    assert "DM Share Events:       4" in status_out

    # 6. report --format both
    rc_rep = main(
        [
            "report",
            "--db",
            str(db_path),
            "--output",
            str(report_md),
            "--figures-dir",
            str(figures_dir),
            "--format",
            "both",
        ]
    )
    assert rc_rep == 0
    report_html = report_md.with_suffix(".html")
    assert report_md.exists()
    assert report_html.exists()
    assert (figures_dir / "feed_vs_dm_ai_share.png").exists()
    assert (figures_dir / "feed_vs_dm_ai_share.svg").exists()
    assert "ReelScope Audit Report" in report_md.read_text(encoding="utf-8")


def test_cli_returns_nonzero_on_missing_export_dir(tmp_path: Path) -> None:
    db_path = tmp_path / "err.db"
    rc = main(
        [
            "ingest-dm",
            "--db",
            str(db_path),
            "--export-dir",
            str(tmp_path / "does_not_exist"),
        ]
    )
    assert rc == 1
