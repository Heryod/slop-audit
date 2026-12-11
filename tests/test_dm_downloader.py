"""Unit tests for M2: yt-dlp DM downloader, availability classification, and resumability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reelscope.collectors.dm_downloader import classify_ytdlp_error, download_dm_reels
from reelscope.config import load_config
from reelscope.models import ReelRecord
from reelscope.storage.db import Database


class _FakeYTDLPFetcher:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.calls: list[str] = []

    def fetch(
        self,
        url: str,
        output_path: Path,
        download_video: bool,
        max_height: int,
        timeout_sec: int,
    ) -> dict[str, Any]:
        self.calls.append(url)
        outcome = self.responses[url]
        if isinstance(outcome, list):
            outcome = outcome.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if download_video:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"fake-mp4-bytes")
        return dict(outcome)


def test_classify_ytdlp_error() -> None:
    assert classify_ytdlp_error("ERROR: Video unavailable or removed") == "deleted"
    assert classify_ytdlp_error("HTTP Error 404: Not Found") == "deleted"
    assert classify_ytdlp_error("Private account: login required") == "private"
    assert classify_ytdlp_error("Connection timed out") is None


def test_download_dm_reels_statuses_retries_and_resumability(tmp_path: Path) -> None:
    cfg = load_config(load_env=False)
    cfg.paths.videos_dir = tmp_path / "videos"
    cfg.dm_downloader.delay_min_sec = 0.0
    cfg.dm_downloader.delay_max_sec = 0.0
    cfg.dm_downloader.max_retries = 1

    with Database(":memory:") as db:
        db.init_schema()
        for rid in ("OK00001", "DEL0001", "PRV0001", "RETRY01"):
            db.upsert_reel(
                ReelRecord(
                    reel_id=rid,
                    url=f"https://www.instagram.com/reel/{rid}/",
                    source="dm",
                    availability="unknown",
                )
            )

        fetcher = _FakeYTDLPFetcher(
            {
                "https://www.instagram.com/reel/OK00001/": {
                    "id": "OK00001",
                    "uploader_id": "creator_ok",
                    "description": "Nice reel",
                    "duration": 18.2,
                },
                "https://www.instagram.com/reel/DEL0001/": RuntimeError("Video unavailable"),
                "https://www.instagram.com/reel/PRV0001/": RuntimeError(
                    "Instagram sent an empty media response: private account / login required"
                ),
                "https://www.instagram.com/reel/RETRY01/": [
                    RuntimeError("Temporary 429 timeout"),
                    {
                        "id": "RETRY01",
                        "uploader": "creator_retry",
                        "title": "Recovered reel",
                        "duration": 9.0,
                    },
                ],
            }
        )

        summary = download_dm_reels(db, cfg, fetcher=fetcher, sleep_fn=lambda _: None)
        assert summary.attempted == 4
        assert summary.downloaded == 2
        assert summary.deleted == 1
        assert summary.private == 1
        assert summary.failed == 0

        ok_reel = db.get_reel("OK00001")
        assert ok_reel is not None
        assert ok_reel.availability == "available"
        assert ok_reel.author_handle == "creator_ok"
        assert ok_reel.duration_sec == 18.2
        assert ok_reel.video_path is not None
        assert Path(ok_reel.video_path).exists()

        del_reel = db.get_reel("DEL0001")
        assert del_reel is not None and del_reel.availability == "deleted"

        prv_reel = db.get_reel("PRV0001")
        assert prv_reel is not None and prv_reel.availability == "private"

        # Second run without --force skips everything already resolved.
        fetcher.calls.clear()
        summary2 = download_dm_reels(db, cfg, fetcher=fetcher, sleep_fn=lambda _: None)
        assert summary2.attempted == 0
        assert fetcher.calls == []
