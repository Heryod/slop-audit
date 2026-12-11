# ReelScope — Execution Plan & Architecture Contract

> **Detailed Implementation Blueprint:** For exact schemas, dataclass signatures, detector math, CLI flags, and milestone-by-milestone implementation steps, see [`agent/plan.md`](plan.md) and [`agent/AGENTS.md`](AGENTS.md).

## 1. Overview
**ReelScope** (working repo: `slop-audit`) is organized into two independent data-collection streams (**Collectors**) feeding a single SQLite database (`data/reelscope.db`), followed by a shared multi-signal **AI Detection** engine and **Analytics / Reporting** layer. This design lets us analyze both what the algorithm serves (**Feed**) and what actually circulates between friends (**DM**), and compare both datasets side by side.

---

## 2. Phased Roadmap

| Phase | Module | Goal & Method | Primary Output (Artifact) | Key Risks & Mitigations |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: DM Acquisition** | `collectors/dm_export.py` | Parse official Meta Accounts Center JSON exports (`messages/inbox/`). Extract Reel URLs, senders, recipients, timestamps, and reactions. | Normalized records in `reelscope.db` (`dm_events`, `reels`). | Meta JSON mojibake (UTF-8 decoded as Latin-1, breaking diacritics such as Polish characters) — apply dedicated encoding fixer on ingest. |
| **Phase 2: Feed Acquisition** | `collectors/feed_playwright.py` | Capture several hundred Reels from the feed. Mode A (Primary, v1): Playwright scrolling `https://www.instagram.com/reels/` while intercepting GraphQL/API responses (direct video URLs, metadata, AI flags) + optional video download. Mode B (Deferred to v2): Screen capture + frame-change detection / OCR. | Saved metadata + downloaded `.mp4` clips / sampled frames in `data/media/`. | Rate-limiting and bot detection — reuse an existing browser profile, add randomized human-like delays (3–12 s), cap sessions at 50–100 Reels with SQLite checkpointing for resumability. |
| **Phase 3: AI Detection** | `detectors/` | Multi-signal classification instead of single-model guessing: (1) IG metadata (*AI Info* label, C2PA, hashtags), (2) keyframe analysis (`ffmpeg` → Gemini VLM), (3) audio/transcription (optional `faster-whisper` → synthetic voiceover & AI-slop patterns + acoustic fallback). | Classification results (`final_label`, `confidence`, per-signal scores, `evidence_json`) in `reelscope.db`. | No 100% certainty — use a 5-class taxonomy (`human`, `ai_full_video`, `ai_hybrid`, `ai_slideshow`, `uncertain`) and manually label a validation sample (~50 Reels) to compute Precision/Recall. |
| **Phase 4: Analytics & Reporting** | `analytics/` + `reporting/` | Aggregate DM metrics (friend activity, peak hours, reciprocity, top creators) and Feed/AI stats (AI share in Feed vs. DM, AI categories, correlations with duration/views). Generate charts (`matplotlib`/`seaborn`) and compile the report (Markdown + HTML). | PNG/SVG charts in `reports/figures/` and compiled report (`reports/final_report.md` & `.html`). | Missing/deleted/private Reels in DM history vs. public Feed — track availability (`available`, `deleted`, `private`) rather than dropping records. |

---

## 3. Recommended Tech Stack
- **Language & Environment:** Python 3.12+, `uv` for dependency management, stdlib `argparse` for CLI.
- **State Store (Resumability):** `sqlite3` (zero-config, transactional, idempotent deduplication).
- **Data Collection & Media:** `playwright` (Feed capture), `yt-dlp` (DM Reel downloading), `ffmpeg` / `ffprobe` via `subprocess` (keyframe and audio extraction).
- **AI Detection:** Multimodal VLM via Google Gemini API (`google-genai`) with strict JSON schema output, optional `[audio]` extra with `faster-whisper` for audio/speech analysis (with stdlib `wave` acoustic fallback).
- **Analytics & Visualization:** `pandas`, `matplotlib`, `seaborn`, `jinja2` (Markdown + HTML report templates).

---

## 4. Data Contract (Core Schema)
Before downstream modules are implemented, both collection streams must conform to one unified data model defined in `src/reelscope/models.py` and `src/reelscope/storage/schema.sql`:

### `reels`
Unique by `reel_id` (canonical shortcode extracted from `/reel/<shortcode>/`, `/reels/<shortcode>/`, or `/p/<shortcode>/`):
- `reel_id` (PK)
- `url`
- `source` (`dm` | `feed` | `both`)
- `author_handle`
- `caption`
- `duration_sec`
- `ig_ai_label` (`bool` | `null`)
- `availability` (`available` | `deleted` | `private`)
- `captured_at`

### `dm_events`
- `event_id` (PK)
- `reel_id` (FK → `reels.reel_id`)
- `thread_name`
- `sender`
- `timestamp_ms`
- `reaction_count`
- `is_from_me`

### `ai_assessments`
- `reel_id` (FK → `reels.reel_id`)
- `detector_version`
- `final_label` (`human` | `ai_full_video` | `ai_hybrid` | `ai_slideshow` | `uncertain`)
- `confidence` (`0.0`–`1.0`)
- `visual_score`
- `audio_score`
- `metadata_flag`
- `evidence_json`
- `assessed_at`

---

## 5. Target Project Layout

```text
reelscope/
├── AGENTS.md                       # Minimal root pointer to agent/ documentation
├── README.md                       # Project overview and usage guide
├── pyproject.toml                  # Dependencies, ruff/pytest config
├── .env.example                    # Environment variable template (API keys, paths)
├── .gitignore                      # Ignores data/, .env, *.db, media/
│
├── agent/                          # AI-agent operational docs & master plan
│   ├── AGENTS.md                   # Primary operational instructions for AI agents
│   ├── ROADMAP.md                  # Phased roadmap, tech stack, and data contract
│   └── plan.md                     # Self-contained master implementation specification
│
├── configs/
│   ├── default.toml                # Session parameters (delays, frame count, thresholds)
│   └── ai_rubric.yaml              # VLM detector criteria + 5-class taxonomy
│
├── data/                           # (GITIGNORED) Raw & processed local data
│   ├── raw/
│   │   ├── ig_export/              # Extracted official Instagram JSON export
│   │   └── feed_sessions/          # Raw JSONL dumps from Playwright sessions
│   ├── media/
│   │   ├── videos/                 # Downloaded <reel_id>.mp4 files
│   │   ├── frames/                 # Extracted keyframes <reel_id>/f_01.jpg
│   │   └── audio/                  # Extracted audio tracks <reel_id>.wav
│   ├── ground_truth/
│   │   └── manual_labels.csv       # Manually labeled validation subset
│   └── reelscope.db                # Central SQLite database
│
├── src/
│   └── reelscope/
│       ├── __init__.py
│       ├── cli.py                  # CLI entry point (ingest-dm, capture-feed, detect, report)
│       ├── config.py               # Config and .env loading
│       ├── models.py               # Dataclasses: ReelRecord, DMShareEvent, AIDetectionResult
│       ├── utils.py                # Mojibake repair, URL canonicalization, hashing helpers
│       ├── storage/
│       │   ├── __init__.py
│       │   ├── db.py               # SQLite connection, schema migrations, repositories
│       │   └── schema.sql          # Tables and indexes
│       ├── collectors/
│       │   ├── __init__.py
│       │   ├── dm_export.py        # Meta JSON parser + mojibake encoding fixer
│       │   ├── dm_downloader.py    # Metadata/video fetcher for DM links (yt-dlp)
│       │   ├── feed_playwright.py  # Feed scrolling + API response interception
│       │   └── media_prep.py       # ffmpeg/ffprobe wrapper (keyframes + audio)
│       ├── detectors/
│       │   ├── __init__.py
│       │   ├── base.py             # BaseDetector interface
│       │   ├── metadata_rules.py   # Heuristics: IG flags, C2PA, hashtags, accounts
│       │   ├── vlm_detector.py     # Keyframe analysis via Gemini VLM with structured output
│       │   ├── audio_detector.py   # Optional Whisper transcription + acoustic heuristics
│       │   └── ensemble.py         # Signal fusion into final label + confidence
│       ├── analytics/
│       │   ├── __init__.py
│       │   ├── dm_stats.py         # Friend stats, hourly heatmaps, rankings
│       │   ├── ai_stats.py         # AI vs. Human distributions, ground_truth calibration
│       │   └── comparison.py       # Feed vs. DM comparison
│       └── reporting/
│           ├── __init__.py
│           ├── charts.py           # Visually consistent chart generation (PNG/SVG)
│           ├── builder.py          # Jinja2 report rendering
│           └── templates/
│               ├── report.md.j2    # Final Markdown report template
│               └── report.html.j2  # Final HTML report template
│
├── scripts/
│   └── label_sample.py             # CLI helper for manual ground-truth labeling
│
├── reports/
│   ├── figures/                    # Generated charts
│   └── final_report.md             # Generated report (plus .html)
│
└── tests/
    ├── fixtures/                   # Strictly anonymized IG export & GraphQL JSON samples
    ├── test_models_utils.py        # Model, mojibake, and URL canonicalization tests
    ├── test_storage.py             # SQLite idempotency & resumability tests
    ├── test_dm_export.py           # DM JSON parser tests
    ├── test_dm_downloader.py       # yt-dlp wrapper & availability status tests
    ├── test_feed_playwright.py     # GraphQL extractor & session checkpoint tests
    ├── test_media_prep.py          # ffmpeg/ffprobe mocked extraction tests
    ├── test_detectors.py           # Metadata, VLM, and audio detector tests
    ├── test_ensemble.py            # AI signal fusion tests
    ├── test_analytics.py           # DM, AI, calibration, and comparison tests
    ├── test_reporting.py           # Chart generation & Jinja2 report rendering tests
    └── test_cli_e2e.py             # End-to-end offline CLI pipeline test
```
