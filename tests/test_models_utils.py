"""Unit tests for M0: domain models, utilities, and configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from reelscope.config import load_config
from reelscope.models import VALID_AI_LABELS, ReelRecord
from reelscope.utils import (
    canonicalize_reel_url,
    clamp,
    deterministic_dm_event_id,
    extract_reel_urls_from_text,
    fix_ig_encoding,
    fix_ig_encoding_recursive,
    sleep_with_jitter,
    utc_now_iso,
)


def test_fix_ig_encoding_repairs_polish_and_emoji() -> None:
    corrupted_polish = "Łukasz żółć".encode().decode("latin1")
    corrupted_emoji = "Ogien 🔥🎬".encode().decode("latin1")

    assert fix_ig_encoding(corrupted_polish) == "Łukasz żółć"
    assert fix_ig_encoding(corrupted_emoji) == "Ogien 🔥🎬"
    assert fix_ig_encoding("Already valid Łódź 🔥") == "Already valid Łódź 🔥"
    assert fix_ig_encoding("Plain ASCII text") == "Plain ASCII text"


def test_fix_ig_encoding_recursive_nested() -> None:
    corrupted_name = "Zażółć".encode().decode("latin1")
    corrupted_key = "klucz_ł".encode().decode("latin1")
    payload = {corrupted_key: [{"sender": corrupted_name, "count": 3}]}

    fixed = fix_ig_encoding_recursive(payload)
    assert fixed == {"klucz_ł": [{"sender": "Zażółć", "count": 3}]}


@pytest.mark.parametrize(
    ("raw_url", "expected_id"),
    [
        ("https://www.instagram.com/reel/ABC12345/", "ABC12345"),
        ("https://www.instagram.com/reels/XYZ_98765/?igsh=foo&utm_source=bar", "XYZ_98765"),
        ("https://instagram.com/p/PostId-1234/?utm_medium=copy_link", "PostId-1234"),
        ("https://m.instagram.com/demo_creator/reel/UserReel99/", "UserReel99"),
        ("https://instagr.am/reel/ShortHost123", "ShortHost123"),
        ("https://www.instagram.com/reel/TrailingDot12/.", "TrailingDot12"),
    ],
)
def test_canonicalize_reel_url_valid(raw_url: str, expected_id: str) -> None:
    result = canonicalize_reel_url(raw_url)
    assert result == (expected_id, f"https://www.instagram.com/reel/{expected_id}/")


@pytest.mark.parametrize(
    "raw_url",
    [
        "",
        "https://example.com/reel/ABC12345/",
        "https://www.instagram.com/stories/demo_user/1234567890/",
        "https://www.instagram.com/explore/tags/ai/",
        "https://www.instagram.com/reel/ab/",
        "not a url",
    ],
)
def test_canonicalize_reel_url_rejects_invalid(raw_url: str) -> None:
    assert canonicalize_reel_url(raw_url) is None


def test_extract_reel_urls_from_text_deduplicates() -> None:
    text = (
        "Check https://www.instagram.com/reel/AAA11111/?igsh=1 and also "
        "https://instagram.com/reels/AAA11111/ plus https://instagr.am/p/BBB22222/!"
    )
    extracted = extract_reel_urls_from_text(text)
    assert extracted == [
        ("AAA11111", "https://www.instagram.com/reel/AAA11111/"),
        ("BBB22222", "https://www.instagram.com/reel/BBB22222/"),
    ]


def test_deterministic_dm_event_id() -> None:
    e1 = deterministic_dm_event_id("thread_1", "Alex", 1700000000000, "ABC12345")
    e2 = deterministic_dm_event_id("thread_1", "Alex", 1700000000000, "ABC12345")
    e3 = deterministic_dm_event_id("thread_1", "Alex", 1700000000001, "ABC12345")

    assert e1 == e2
    assert len(e1) == 24
    assert e1 != e3


def test_misc_utils() -> None:
    assert clamp(1.5) == 1.0
    assert clamp(-0.2) == 0.0
    assert clamp(0.42) == 0.42
    assert utc_now_iso().endswith("Z")

    slept: list[float] = []
    delay = sleep_with_jitter(1.0, 2.0, sleep_fn=slept.append)
    assert 1.0 <= delay <= 2.0
    assert slept == [delay]


def test_load_config_and_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_db = tmp_path / "custom.db"
    monkeypatch.setenv("REELSCOPE_DB_PATH", str(custom_db))
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-key")
    monkeypatch.setenv("IG_DISPLAY_NAME", "Alex Nowak")

    cfg = load_config(load_env=False)
    assert cfg.paths.db_path == custom_db
    assert cfg.gemini_api_key == "test-fake-key"
    assert cfg.ig_display_name == "Alex Nowak"
    assert cfg.rubric.detector_version == "v1.0.0"
    assert set(cfg.rubric.taxonomy.keys()) == set(VALID_AI_LABELS)
    assert cfg.ensemble.weight_visual == pytest.approx(0.55)

    reel = ReelRecord(
        reel_id="ABC12345", url="https://www.instagram.com/reel/ABC12345/", source="dm"
    )
    assert reel.availability == "unknown"
