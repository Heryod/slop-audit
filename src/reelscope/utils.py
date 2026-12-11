"""Pure utility functions for encoding repair, URL canonicalization, hashing, and jitter."""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

_INSTAGRAM_HOSTS: frozenset[str] = frozenset(
    {
        "instagram.com",
        "www.instagram.com",
        "m.instagram.com",
        "instagr.am",
        "www.instagr.am",
    }
)

_REEL_PATH_RE = re.compile(
    r"^/(?:(?!(?:stories|explore|accounts|direct)/)[A-Za-z0-9._]+/)?"
    r"(?:reel|reels|p)/([A-Za-z0-9_-]{5,40})(?:/|$)"
)

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'\]\)]+")
_TRAILING_PUNCT = ".,;:!?\"'()[]{}"


def fix_ig_encoding(text: str) -> str:
    """Repair Meta JSON export mojibake where UTF-8 bytes were decoded as Latin-1."""
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def fix_ig_encoding_recursive(obj: Any) -> Any:
    """Recursively repair Meta JSON mojibake across nested dicts and lists."""
    if isinstance(obj, str):
        return fix_ig_encoding(obj)
    if isinstance(obj, list):
        return [fix_ig_encoding_recursive(item) for item in obj]
    if isinstance(obj, dict):
        return {
            (fix_ig_encoding(k) if isinstance(k, str) else k): fix_ig_encoding_recursive(v)
            for k, v in obj.items()
        }
    return obj


def canonicalize_reel_url(url: str) -> tuple[str, str] | None:
    """Normalize an Instagram Reel/Post URL into (reel_id, canonical_url).

    Returns None if the URL is not a valid Instagram /reel/, /reels/, or /p/ link.
    """
    if not url or not isinstance(url, str):
        return None
    cleaned = url.strip().rstrip(_TRAILING_PUNCT)
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if host not in _INSTAGRAM_HOSTS:
        return None

    match = _REEL_PATH_RE.match(parsed.path or "")
    if not match:
        return None

    reel_id = match.group(1)
    return reel_id, f"https://www.instagram.com/reel/{reel_id}/"


def extract_reel_urls_from_text(text: str) -> list[tuple[str, str]]:
    """Extract deduplicated canonical (reel_id, url) pairs from arbitrary message text."""
    if not text or not isinstance(text, str):
        return []
    seen: set[str] = set()
    results: list[tuple[str, str]] = []
    for raw_url in _URL_IN_TEXT_RE.findall(text):
        canonical = canonicalize_reel_url(raw_url)
        if canonical and canonical[0] not in seen:
            seen.add(canonical[0])
            results.append(canonical)
    return results


def deterministic_dm_event_id(
    thread_id: str,
    sender: str,
    timestamp_ms: int,
    reel_id: str,
) -> str:
    """Return a deterministic 24-hex-character ID for idempotent DM event ingestion."""
    payload = f"{thread_id}|{sender}|{timestamp_ms}|{reel_id}".encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string with Z suffix."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a floating-point value to the inclusive range [low, high]."""
    return max(low, min(high, float(value)))


def json_dumps_canonical(data: Any) -> str:
    """Serialize JSON deterministically preserving Unicode characters."""
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def sleep_with_jitter(
    min_sec: float,
    max_sec: float,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> float:
    """Sleep for a uniform random duration in [min_sec, max_sec] and return the delay."""
    if max_sec <= 0:
        return 0.0
    low = max(0.0, min(min_sec, max_sec))
    high = max(low, max_sec)
    delay = random.uniform(low, high)
    sleep_fn(delay)
    return delay
