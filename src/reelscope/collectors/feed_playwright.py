"""Mode A Feed capture via Playwright persistent context and GraphQL/API interception."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from reelscope.config import AppConfig
from reelscope.models import FeedCaptureSummary, FeedSessionRecord, ReelRecord
from reelscope.storage.db import Database
from reelscope.utils import json_dumps_canonical, sleep_with_jitter, utc_now_iso

logger = logging.getLogger(__name__)

_FEED_API_URL_PATTERNS: tuple[str, ...] = (
    "/graphql/query",
    "/api/v1/clips/",
    "/api/v1/feed/",
)


@dataclass(slots=True)
class ExtractedFeedReel:
    """Normalized Reel metadata extracted from an intercepted Instagram API payload."""

    reel_id: str
    url: str
    author_handle: str | None
    caption: str | None
    duration_sec: float | None
    ig_ai_label: bool | None
    video_download_url: str | None
    raw_item: dict[str, Any]


def _extract_caption(media: dict[str, Any]) -> str | None:
    caption = media.get("caption")
    if isinstance(caption, dict):
        text = caption.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    elif isinstance(caption, str) and caption.strip():
        return caption.strip()

    edge_caption = media.get("edge_media_to_caption")
    if isinstance(edge_caption, dict):
        edges = edge_caption.get("edges")
        if isinstance(edges, list) and edges:
            first = edges[0]
            if isinstance(first, dict):
                node = first.get("node")
                if isinstance(node, dict) and isinstance(node.get("text"), str):
                    text = node["text"].strip()
                    if text:
                        return text
    return None


def _extract_ig_ai_label(media: dict[str, Any]) -> bool | None:
    gen_ai = media.get("gen_ai_detection_method")
    if isinstance(gen_ai, dict):
        method = str(gen_ai.get("detection_method") or "").strip().upper()
        if method and method not in {"NONE", "UNKNOWN"}:
            return True

    for key in ("is_ai_generated", "has_ai_info"):
        val = media.get(key)
        if isinstance(val, bool):
            return val

    for key in ("gen_ai_transparency_info", "ai_info_label"):
        val = media.get(key)
        if val:
            return True

    clips_meta = media.get("clips_metadata")
    if isinstance(clips_meta, dict):
        for key in ("gen_ai_transparency_info", "ai_info_label"):
            if clips_meta.get(key):
                return True
    return None


def _extract_video_url(media: dict[str, Any]) -> str | None:
    versions = media.get("video_versions")
    if isinstance(versions, list):
        for version in versions:
            if isinstance(version, dict):
                url = version.get("url")
                if isinstance(url, str) and url.startswith("http"):
                    return url
    direct_url = media.get("video_url")
    if isinstance(direct_url, str) and direct_url.startswith("http"):
        return direct_url
    return None


def _is_reel_media_dict(obj: dict[str, Any]) -> bool:
    code = obj.get("code") or obj.get("shortcode")
    if not isinstance(code, str) or len(code.strip()) < 5:
        return False
    return (
        "video_versions" in obj
        or "video_duration" in obj
        or "clips_metadata" in obj
        or obj.get("media_type") == 2
        or bool(obj.get("is_video"))
    )


def extract_reels_from_payload(payload: Any) -> list[ExtractedFeedReel]:
    """Recursively extract deduplicated Reel objects from Instagram GraphQL/v1 JSON payloads."""
    seen: set[str] = set()
    extracted: list[ExtractedFeedReel] = []

    def _walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return

        if _is_reel_media_dict(node):
            reel_id = str(node.get("code") or node.get("shortcode")).strip()
            if reel_id and reel_id not in seen:
                seen.add(reel_id)
                user = node.get("user") if isinstance(node.get("user"), dict) else {}
                owner = node.get("owner") if isinstance(node.get("owner"), dict) else {}
                raw_handle = user.get("username") or owner.get("username")
                author_handle = (
                    str(raw_handle).strip().lstrip("@")
                    if isinstance(raw_handle, str) and raw_handle
                    else None
                )
                raw_dur = node.get("video_duration")
                duration_sec = float(raw_dur) if isinstance(raw_dur, (int, float)) else None

                safe_raw = {
                    k: node[k]
                    for k in (
                        "id",
                        "pk",
                        "code",
                        "shortcode",
                        "media_type",
                        "video_duration",
                        "play_count",
                        "like_count",
                        "comment_count",
                        "gen_ai_detection_method",
                        "is_ai_generated",
                        "has_ai_info",
                        "ai_info_label",
                    )
                    if k in node
                }

                extracted.append(
                    ExtractedFeedReel(
                        reel_id=reel_id,
                        url=f"https://www.instagram.com/reel/{reel_id}/",
                        author_handle=author_handle,
                        caption=_extract_caption(node),
                        duration_sec=duration_sec,
                        ig_ai_label=_extract_ig_ai_label(node),
                        video_download_url=_extract_video_url(node),
                        raw_item=safe_raw,
                    )
                )

        for value in node.values():
            if isinstance(value, (dict, list)):
                _walk(value)

    _walk(payload)
    return extracted


def persist_extracted_feed_reel(
    db: Database,
    item: ExtractedFeedReel,
    video_path: Path | None = None,
    force: bool = False,
) -> bool:
    """Persist an ExtractedFeedReel into SQLite.

    Returns True if the Reel was newly captured for the Feed cohort (including
    promoting an existing DM-only Reel to 'both'), or False if skipped as an
    already-captured Feed Reel.
    """
    existing = db.get_reel(item.reel_id)
    if existing is not None and not force and existing.source in ("feed", "both"):
        return False

    now = utc_now_iso()
    db.upsert_reel(
        ReelRecord(
            reel_id=item.reel_id,
            url=item.url,
            source="feed",
            author_handle=item.author_handle,
            caption=item.caption,
            duration_sec=item.duration_sec,
            ig_ai_label=item.ig_ai_label,
            availability="available",
            video_path=str(video_path) if video_path is not None else None,
            raw_metadata_json=json_dumps_canonical(item.raw_item),
            captured_at=now,
            updated_at=now,
        )
    )
    return True


def _is_target_feed_response(url: str, status: int, content_type: str) -> bool:
    if status != 200:
        return False
    if "json" not in content_type.lower():
        return False
    return any(pattern in url for pattern in _FEED_API_URL_PATTERNS)


def capture_feed_reels(
    db: Database,
    config: AppConfig,
    limit: int | None = None,
    download_videos: bool | None = None,
    headless: bool | None = None,
    force: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> FeedCaptureSummary:
    """Capture Reels from the user's feed using Playwright GraphQL/API interception."""
    from playwright.sync_api import sync_playwright

    fc = config.feed_capture
    target_limit = limit if limit is not None else fc.default_limit
    should_download = fc.download_videos if download_videos is None else download_videos
    run_headless = fc.headless if headless is None else headless

    session_id = f"feed_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
    config.paths.feed_sessions_dir.mkdir(parents=True, exist_ok=True)
    config.paths.videos_dir.mkdir(parents=True, exist_ok=True)
    config.ig_user_data_dir.mkdir(parents=True, exist_ok=True)

    raw_dump_path = config.paths.feed_sessions_dir / f"{session_id}.jsonl"
    session = FeedSessionRecord(
        session_id=session_id,
        started_at=utc_now_iso(),
        target_limit=target_limit,
        captured_count=0,
        status="running",
        raw_dump_path=str(raw_dump_path),
    )
    db.upsert_feed_session(session)

    summary = FeedCaptureSummary(
        session_id=session_id,
        status="running",
        raw_dump_path=str(raw_dump_path),
    )
    discovered: deque[ExtractedFeedReel] = deque()

    def _on_response(response: Any) -> None:
        try:
            headers = response.headers or {}
            content_type = headers.get("content-type", "")
            if not _is_target_feed_response(response.url, response.status, content_type):
                return
            payload = response.json()
        except Exception as exc:
            logger.debug(
                "Ignoring unparseable API response %s: %s", getattr(response, "url", "?"), exc
            )
            return

        try:
            with raw_dump_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"url": response.url, "payload": payload}, ensure_ascii=False))
                fh.write("\n")
        except OSError as exc:
            logger.warning("Failed writing raw feed dump: %s", exc)

        for item in extract_reels_from_payload(payload):
            discovered.append(item)

    consecutive_duplicates = 0
    try:
        with sync_playwright() as p:
            context = p.chromium.launch_persistent_context(
                user_data_dir=str(config.ig_user_data_dir),
                headless=run_headless,
            )
            try:
                page = context.pages[0] if context.pages else context.new_page()
                page.set_default_timeout(fc.page_timeout_ms)
                page.on("response", _on_response)

                logger.info("Navigating to %s (session=%s)", fc.reels_url, session_id)
                page.goto(fc.reels_url, wait_until="domcontentloaded")
                sleep_with_jitter(
                    fc.scroll_delay_min_sec, fc.scroll_delay_max_sec, sleep_fn=sleep_fn
                )

                if "/accounts/login" in page.url:
                    session.status = "failed"
                    session.finished_at = utc_now_iso()
                    db.upsert_feed_session(session)
                    raise RuntimeError(
                        "Instagram redirected to login. Run once with --no-headless and log in "
                        f"so your session is saved under IG_USER_DATA_DIR ({config.ig_user_data_dir})."
                    )

                while (
                    summary.captured < target_limit
                    and consecutive_duplicates < fc.max_consecutive_duplicates
                ):
                    while discovered and summary.captured < target_limit:
                        item = discovered.popleft()
                        existing = db.get_reel(item.reel_id)
                        if (
                            existing is not None
                            and not force
                            and existing.source in ("feed", "both")
                        ):
                            summary.skipped_existing += 1
                            consecutive_duplicates += 1
                            continue

                        saved_video_path: Path | None = None
                        if should_download and item.video_download_url:
                            candidate_path = config.paths.videos_dir / f"{item.reel_id}.mp4"
                            try:
                                resp = page.request.get(item.video_download_url)
                                if resp.ok:
                                    candidate_path.write_bytes(resp.body())
                                    saved_video_path = candidate_path
                                    summary.videos_downloaded += 1
                            except Exception as exc:
                                logger.warning(
                                    "Video download failed for feed reel %s: %s",
                                    item.reel_id,
                                    exc,
                                )

                        if persist_extracted_feed_reel(
                            db, item, video_path=saved_video_path, force=force
                        ):
                            summary.captured += 1
                            consecutive_duplicates = 0
                            session.captured_count = summary.captured
                            db.upsert_feed_session(session)

                    if summary.captured >= target_limit:
                        break

                    page.keyboard.press("ArrowDown")
                    sleep_with_jitter(
                        fc.scroll_delay_min_sec,
                        fc.scroll_delay_max_sec,
                        sleep_fn=sleep_fn,
                    )
                    if not discovered:
                        page.mouse.wheel(0, 900)
                        consecutive_duplicates += 1
            finally:
                context.close()
    except KeyboardInterrupt:
        logger.warning("Feed capture interrupted by user after %d reels.", summary.captured)
        session.status = "interrupted"
        session.finished_at = utc_now_iso()
        db.upsert_feed_session(session)
        summary.status = "interrupted"
        return summary
    except Exception:
        if session.status != "failed":
            session.status = "failed"
            session.finished_at = utc_now_iso()
            db.upsert_feed_session(session)
        raise

    session.status = "completed"
    session.finished_at = utc_now_iso()
    db.upsert_feed_session(session)
    summary.status = "completed"
    logger.info(
        "Feed capture complete: session=%s captured=%d skipped=%d videos=%d",
        session_id,
        summary.captured,
        summary.skipped_existing,
        summary.videos_downloaded,
    )
    return summary
