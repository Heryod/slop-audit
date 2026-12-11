# AGENTS.md — ReelScope Project Guidelines

> **Companion Documents:** Read [`agent/plan.md`](plan.md) for the exact, milestone-by-milestone technical specification, and [`agent/ROADMAP.md`](ROADMAP.md) for the high-level phased roadmap and architecture overview.

## 1. Project Overview
**ReelScope** is a local-first Python data pipeline and analytics toolkit with two primary tracks:
1. **DM Reels Analysis:** Ingests official Instagram Data Export JSON files to analyze Reels shared between the user and friends (volume, temporal patterns, reciprocity, top creators, and AI-content share).
2. **Feed AI-Content Audit:** Captures several hundred Reels from the user's Reels feed, extracts keyframes/audio/metadata, and runs a multi-signal classification pipeline to estimate the prevalence and types of AI-generated content ("AI slop", full AI video, AI voiceover hybrids, AI slideshows).
3. **Reporting:** Computes comparative statistics (DM vs. Feed), generates publication-ready charts, and compiles a structured report.

---

## 2. Architecture & Module Boundaries
Follow strict separation of concerns under `src/reelscope/`:
- `models.py`: Pure `@dataclass` domain models with strict type hints. No I/O or DB logic here.
- `storage/`: SQLite persistence only. Every write operation MUST be idempotent (`INSERT OR IGNORE` / `UPSERT`) so pipeline stages can be interrupted and resumed safely.
- `collectors/`: External data ingestion (DM JSON parsing, `yt-dlp` fetching, Playwright capture, `ffmpeg` frame/audio extraction). Collectors write raw artifacts to `data/` and structured records to SQLite.
- `detectors/`: All AI detectors inherit from `BaseDetector` (`detectors/base.py`) and return a structured `DetectorSignal`. Never couple a specific LLM vendor directly into CLI or analytics code.
- `analytics/`: Pure data transformations reading from SQLite and returning structured metrics/DataFrames. No plotting or file rendering here.
- `reporting/`: Consumes analytics outputs to generate charts (`charts.py`) and render Markdown/HTML reports (`builder.py`).
- `cli.py`: Thin command-line orchestration layer only.

---

## 3. Coding Standards & Conventions
- **Python Version:** 3.12+
- **Typing:** Full type annotations on all function signatures and class attributes (`from __future__ import annotations`). Prefer `@dataclass(slots=True)` for data structures.
- **Dependencies:** Prefer Python standard library (`sqlite3`, `pathlib`, `json`, `logging`, `dataclasses`) where reasonable. Do not introduce heavy frameworks without justification.
- **Logging:** Use standard `logging` module; never use raw `print()` inside library modules (`src/reelscope/`).
- **Secrets & Privacy:**
  - NEVER hardcode API keys, cookies, session tokens, or usernames. Read secrets exclusively from environment variables (`.env`).
  - NEVER commit anything inside `data/` (personal DMs, friend names, scraped videos).
  - Test fixtures in `tests/fixtures/` MUST be strictly anonymized.
- **Formatting & Linting:** Code must pass `ruff check`, `ruff format --check`, and `pytest`.

---

## 4. Critical Domain Gotchas (Read Carefully!)
1. **Instagram Export Mojibake Bug:** Meta's JSON exports encode UTF-8 text as escaped Latin-1 characters (e.g., Polish `"ł"` appears corrupted). Every string loaded from Instagram export JSONs MUST pass through a dedicated repair helper:
   ```python
   def fix_ig_encoding(text: str) -> str:
       try:
           return text.encode("latin1").decode("utf-8")
       except (UnicodeEncodeError, UnicodeDecodeError):
           return text
   ```
2. **Reel ID Canonicalization:** Normalize all Instagram Reel URLs (`/reel/<id>/`, `/reels/<id>/`, `/p/<id>/`, stripping query parameters like `?igsh=...`) into a canonical `reel_id` shortcode before storing or deduplicating.
3. **Resumability & Rate Limits:**
   - Network collectors (`feed_playwright.py`, `dm_downloader.py`) MUST check `storage/db.py` before fetching/processing a `reel_id` and skip already processed items unless `--force` is passed.
   - Always apply randomized human-like jitter between requests/scrolls (configurable via `configs/default.toml`).
4. **AI Detection Honesty:**
   - Never treat an AI classifier output as ground truth. Always store confidence, per-signal scores, and textual evidence.
   - Use the 5-class taxonomy defined in `configs/ai_rubric.yaml`: `human`, `ai_full_video`, `ai_hybrid`, `ai_slideshow`, `uncertain`.
   - Any change to detection prompts or thresholds must increment `detector_version` so old and new runs can be compared cleanly.
5. **Unavailable Media:** Reels shared in DMs months ago are frequently deleted or from private accounts. Log their status as `deleted` or `private` in `reels.availability` and continue without crashing the batch.

---

## 5. Development & Verification Commands
Run these before considering any task complete:

```bash
# Install / sync environment
uv sync

# Lint and format check
uv run ruff check src tests
uv run ruff format --check src tests

# Run test suite
uv run pytest -q
```

---

## 6. Agent Workflow Rules
- **Follow the master plan:** Execute milestones in order according to [`agent/plan.md`](plan.md) and update its milestone progress table as each milestone passes all verification gates.
- **Read before writing:** Always inspect `models.py`, `storage/schema.sql`, and `configs/default.toml` before modifying downstream modules.
- **Keep changes atomic:** Implement one module or pipeline stage at a time with corresponding unit tests in `tests/`.
- **No silent schema drift:** If you add or modify a field in `models.py`, update `storage/schema.sql`, `storage/db.py`, and related tests in the same change.
- **Mock external I/O in tests:** Unit tests MUST NOT hit Instagram, run Playwright against live pages, or spend paid VLM API credits. Mock network and model responses.
- **Document assumptions:** If an Instagram export JSON field format varies across export versions, handle missing keys defensively (`.get()`) and log a warning with the unexpected structure.
