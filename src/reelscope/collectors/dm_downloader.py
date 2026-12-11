"""Resumable yt-dlp metadata and video downloader for DM Reels."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from reelscope.config import AppConfig
from reelscope.models import DownloadSummary, ReelAvailability, ReelRecord
from reelscope.storage.db import Database
from reelscope.utils import json_dumps_canonical, sleep_with_jitter, utc_now_iso

logger = logging.getLogger(__name__)

_PRIVATE_ERROR_MARKERS: tuple[str, ...] = (
    "private account",
    "login required",
    "registered users",
    "cookies",
    "not available to you",
    "sign in",
    "authentication",
)

_DELETED_ERROR_MARKERS: tuple[str, ...] = (
    "video unavailable",
    "not found",
    "404",
    "removed",
    "deleted",
    "broken",
    "doesn't exist",
    "page isn't available",
)

_SAFE_INFO_KEYS: tuple[str, ...] = (
    "id",
    "uploader",
    "uploader_id",
    "channel",
    "description",
    "title",
    "duration",
    "timestamp",
    "view_count",
    "like_count",
    "comment_count",
    "tags",
    "extractor",
)


class YTDLPFetcher(Protocol):
    """Protocol abstracting yt-dlp invocation for offline unit testing."""

    def fetch(
        self,
        url: str,
        output_path: Path,
        download_video: bool,
        max_height: int,
        timeout_sec: int,
    ) -> dict[str, Any]: ...


class DefaultYTDLPFetcher:
    """Concrete yt-dlp fetcher using the yt_dlp Python API."""

    def fetch(
        self,
        url: str,
        output_path: Path,
        download_video: bool,
        max_height: int,
        timeout_sec: int,
    ) -> dict[str, Any]:
        import yt_dlp

        output_path.parent.mkdir(parents=True, exist_ok=True)
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "socket_timeout": timeout_sec,
            "outtmpl": str(output_path),
            "merge_output_format": "mp4",
            "format": (
                f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
                f"best[height<={max_height}][ext=mp4]/best[ext=mp4]/best"
            ),
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=download_video)
        return dict(info) if isinstance(info, dict) else {}


def classify_ytdlp_error(error_message: str) -> ReelAvailability | None:
    """Classify a yt-dlp error message as 'private', 'deleted', or None (transient)."""
    lowered = error_message.lower()
    if any(marker in lowered for marker in _PRIVATE_ERROR_MARKERS):
        return "private"
    if any(marker in lowered for marker in _DELETED_ERROR_MARKERS):
        return "deleted"
    return None


def _extract_safe_metadata(info: dict[str, Any]) -> dict[str, Any]:
    return {k: info[k] for k in _SAFE_INFO_KEYS if k in info and info[k] is not None}


def download_dm_reels(
    db: Database,
    config: AppConfig,
    limit: int | None = None,
    metadata_only: bool = False,
    force: bool = False,
    fetcher: YTDLPFetcher | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> DownloadSummary:
    """Fetch metadata and optional .mp4 videos for pending DM Reels with jitter and retries."""
    summary = DownloadSummary()
    dl_cfg = config.dm_downloader
    videos_dir = config.paths.videos_dir
    videos_dir.mkdir(parents=True, exist_ok=True)

    active_fetcher: YTDLPFetcher = fetcher or DefaultYTDLPFetcher()
    candidates = db.get_reels_needing_download(limit=limit, force=force)
    if not candidates:
        logger.info("No DM reels pending download.")
        return summary

    for idx, reel in enumerate(candidates):
        output_path = videos_dir / f"{reel.reel_id}.mp4"
        if not force and not metadata_only and output_path.exists() and reel.video_path:
            summary.skipped += 1
            continue

        summary.attempted += 1
        download_video = not metadata_only
        info: dict[str, Any] | None = None
        classified_status: ReelAvailability | None = None
        last_error: str | None = None

        for attempt in range(dl_cfg.max_retries + 1):
            try:
                info = active_fetcher.fetch(
                    url=reel.url,
                    output_path=output_path,
                    download_video=download_video,
                    max_height=dl_cfg.max_video_height,
                    timeout_sec=dl_cfg.socket_timeout_sec,
                )
                break
            except Exception as exc:
                last_error = str(exc)
                classified_status = classify_ytdlp_error(last_error)
                if classified_status is not None:
                    logger.info(
                        "Reel %s marked as %s (%s)",
                        reel.reel_id,
                        classified_status,
                        last_error,
                    )
                    break
                if attempt < dl_cfg.max_retries:
                    logger.warning(
                        "Transient yt-dlp failure for %s (attempt %d/%d): %s",
                        reel.reel_id,
                        attempt + 1,
                        dl_cfg.max_retries + 1,
                        last_error,
                    )
                    sleep_with_jitter(dl_cfg.delay_min_sec, dl_cfg.delay_max_sec, sleep_fn=sleep_fn)

        now = utc_now_iso()
        if info is not None:
            raw_author = info.get("uploader_id") or info.get("uploader") or info.get("channel")
            author_handle = str(raw_author).strip().lstrip("@") if raw_author else None
            raw_caption = info.get("description") or info.get("title")
            caption = str(raw_caption).strip() if raw_caption else None

            raw_duration = info.get("duration")
            duration_sec: float | None = None
            if isinstance(raw_duration, (int, float)):
                duration_sec = float(raw_duration)

            saved_video_path = (
                str(output_path) if download_video and output_path.exists() else reel.video_path
            )
            safe_meta = _extract_safe_metadata(info)

            db.upsert_reel(
                ReelRecord(
                    reel_id=reel.reel_id,
                    url=reel.url,
                    source=reel.source,
                    author_handle=author_handle,
                    caption=caption,
                    duration_sec=duration_sec,
                    ig_ai_label=reel.ig_ai_label,
                    availability="available",
                    video_path=saved_video_path,
                    frames_dir=reel.frames_dir,
                    audio_path=reel.audio_path,
                    raw_metadata_json=json_dumps_canonical(safe_meta),
                    captured_at=reel.captured_at or now,
                    updated_at=now,
                )
            )
            summary.downloaded += 1
        elif classified_status in ("deleted", "private"):
            db.upsert_reel(
                ReelRecord(
                    reel_id=reel.reel_id,
                    url=reel.url,
                    source=reel.source,
                    availability=classified_status,
                    captured_at=reel.captured_at or now,
                    updated_at=now,
                )
            )
            if classified_status == "deleted":
                summary.deleted += 1
            else:
                summary.private += 1
        else:
            logger.error("Failed downloading %s after retries: %s", reel.reel_id, last_error)
            summary.failed += 1

        if idx < len(candidates) - 1:
            sleep_with_jitter(dl_cfg.delay_min_sec, dl_cfg.delay_max_sec, sleep_fn=sleep_fn)

    logger.info(
        "DM download complete: attempted=%d downloaded=%d deleted=%d private=%d failed=%d",
        summary.attempted,
        summary.downloaded,
        summary.deleted,
        summary.private,
        summary.failed,
    )
    return summary
