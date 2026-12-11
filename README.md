# ReelScope

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**ReelScope** is a local-first Python data pipeline and analytics toolkit for auditing Instagram Reels across two distinct sources:

1. **DM History Analysis:** Parses your official Instagram Data Export (JSON) to map Reels exchanged with friends—volume, peak hours, reciprocity, top creators, media availability, and how much AI content enters your social circle.
2. **Feed AI-Content Audit:** Captures a configurable sample of Reels from your feed via Playwright API interception, extracts keyframes and audio with FFmpeg, and runs a multi-signal classification pipeline to estimate the prevalence of AI-generated media.
3. **Comparative Reporting:** Aggregates both datasets in a single SQLite database, computes statistical comparisons (Wilson 95% confidence intervals, two-proportion z-test, and ground-truth calibration), generates PNG/SVG charts, and compiles both Markdown and HTML reports.

---

## Key Features

- **Official Meta Export Parser:** Automatically repairs Meta's UTF-8/Latin-1 mojibake encoding bug (e.g., Polish diacritics and emojis) and canonicalizes Reel shortcodes across `/reel/`, `/reels/`, and `/p/` URLs.
- **Resumable SQLite Pipeline:** Every ingestion, media download, FFmpeg extraction, and AI inference step is idempotent. Interrupt and resume large batches without duplicating work or re-paying API costs.
- **Multi-Signal AI Detection:** Combines platform metadata (Instagram's *AI Info* flags, C2PA/container markers, self-disclosure hashtags), visual keyframe analysis via Google Gemini (`google-genai`), and audio/speech heuristics (with optional `faster-whisper` transcription) inside a deterministic, versioned ensemble.
- **Calibrated Evaluation:** Includes a blind-review CLI utility (`scripts/label_sample.py`) for stratified manual labeling so you can compute confusion matrices, precision/recall/F1, Cohen's $\kappa$, and Rogan–Gladen calibration-adjusted prevalence estimates.

---

## Pipeline Architecture

```text
[IG JSON Export] ──► dm_export.py ──► dm_downloader.py ──┐
                                                         ├──► SQLite (reelscope.db) ──► detectors/ ──► analytics/ ──► reports/
[Reels Feed]     ──► feed_playwright.py ─────────────────┘          │                      ▲
                                                                    └──► media_prep.py (ffmpeg/ffprobe)
```

### AI Classification Taxonomy

Instead of a reductive binary guess, ReelScope classifies each Reel into five categories with an attached confidence score, per-signal scores, and textual evidence:

| Label | Description |
| :--- | :--- |
| `human` | Authentic live-action footage, standard edits, or human-created digital media. |
| `ai_full_video` | Predominantly generative AI video (e.g., Sora, Veo, Kling, Runway-style synthesis). |
| `ai_hybrid` | Real or stock footage combined with AI voiceovers, AI avatars, or synthetic overlays. |
| `ai_slideshow` | Static or Ken Burns-animated sequences of AI-generated images ("AI slop" carousels). |
| `uncertain` | Insufficient signal, low resolution, or conflicting visual/audio evidence. |

---

## Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** for fast virtual environment & dependency management
- **FFmpeg & FFprobe** installed and available in your system `PATH` (e.g., `brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Debian/Ubuntu)
- **Playwright Chromium** (installed via `uv run playwright install chromium`) for Feed capture
- **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey) for VLM keyframe analysis

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone https://github.com/Heryod/slop-audit.git
cd slop-audit

# Core pipeline dependencies
uv sync

# (Optional) Include faster-whisper for local speech-to-text audio analysis
uv sync --extra audio

# (Optional) Include dev tools (pytest, ruff)
uv sync --extra dev

# Install Chromium for Playwright feed capture
uv run playwright install chromium
```

> Without `--extra audio`, the audio detector gracefully falls back to lightweight acoustic-only heuristics using Python's standard library.

### 2. Configure your environment

```bash
cp .env.example .env
```

Open `.env` and configure your local settings:

| Variable | Required | Description |
| :--- | :---: | :--- |
| `GEMINI_API_KEY` | For `detect` | Google Gemini API key for multimodal VLM keyframe classification. |
| `IG_DISPLAY_NAME` | Recommended | Your exact Instagram display name as shown in DM JSON (`sender_name`) to compute sent vs. received reciprocity. |
| `IG_USER_DATA_DIR` | For `capture-feed` | Local directory for persistent Chromium login profile (default: `data/raw/playwright_profile`). |
| `REELSCOPE_DB_PATH` | Optional | Override SQLite database path (default: `data/reelscope.db`). |
| `REELSCOPE_LOG_LEVEL` | Optional | Logging verbosity: `DEBUG`, `INFO`, `WARNING`, or `ERROR`. |

Pipeline parameters (rate-limiting jitter, keyframe count, model name, ensemble thresholds) can be customized in [`configs/default.toml`](configs/default.toml) and [`configs/ai_rubric.yaml`](configs/ai_rubric.yaml).

### 3. Prepare your Instagram Data Export (for DM analysis)

1. Go to **Meta Accounts Center → Your information and permissions → Download your information**.
2. Select **Some of your information → Messages** and choose **JSON** format (Media quality can be set to **Low** to keep the archive small).
3. Extract the archive into `data/raw/ig_export/`.

---

## Usage

Run each pipeline stage independently via the `reelscope` CLI:

```bash
# 1. Initialize the SQLite database (idempotent)
uv run reelscope init-db

# 2. Parse DM export JSON files into SQLite
uv run reelscope ingest-dm --export-dir data/raw/ig_export

# 3. Fetch metadata and .mp4 clips for DM Reels (resumable, rate-limited)
uv run reelscope fetch-dm-media --limit 50

# 4. Capture a batch of Reels from your Feed (resumable)
#    On first run, use --no-headless and log in to Instagram once; the session is saved in IG_USER_DATA_DIR.
uv run reelscope capture-feed --no-headless --limit 100

# 5. Extract keyframes/audio and run multi-signal AI detection
uv run reelscope detect --batch-size 50

# 6. Check pipeline progress across all tables
uv run reelscope status

# 7. (Recommended) Blind-label a stratified validation sample to calibrate accuracy
uv run python scripts/label_sample.py --count 50

# 8. Generate PNG/SVG charts and compile Markdown + HTML reports
uv run reelscope report --output reports/final_report.md --format both
```

### CLI Reference

| Command | Purpose |
| :--- | :--- |
| `reelscope init-db` | Initialize SQLite schema (`data/reelscope.db`). |
| `reelscope ingest-dm` | Parse Meta DM JSON export files with mojibake repair and deduplication. |
| `reelscope fetch-dm-media` | Download metadata & optional videos (`--metadata-only`, `--limit`, `--force`) via `yt-dlp`. |
| `reelscope capture-feed` | Scroll Instagram Reels with Playwright, intercept API responses, and checkpoint sessions. |
| `reelscope prep-media` | Run `ffmpeg`/`ffprobe` independently to extract keyframes and 16 kHz mono WAV audio. |
| `reelscope detect` | Prepare pending media (unless `--skip-prep`) and run multi-signal AI classification. |
| `reelscope report` | Generate up to 7 publication-ready PNG/SVG charts and render `.md` and/or `.html` reports. |
| `reelscope status` | Print counts of indexed Reels, media artifacts, DM events, assessments, and ground-truth labels. |

Run `uv run reelscope <command> --help` to see all available flags.

---

## Project Structure

```text
slop-audit/
├── AGENTS.md                   # Entrypoint pointer for AI coding agents
├── agent/                      # Agent guidelines, roadmap, and master execution plan
├── configs/
│   ├── default.toml            # Pipeline parameters, rate limits, and ensemble weights
│   └── ai_rubric.yaml          # 5-class taxonomy, rule keywords, and VLM prompt rubric
├── data/                       # Local-only raw exports, media, and SQLite DB (gitignored)
├── src/reelscope/
│   ├── cli.py                  # Stdlib argparse CLI entrypoint
│   ├── config.py               # TOML, YAML rubric, and .env loader
│   ├── models.py               # Pure dataclass domain models
│   ├── utils.py                # Mojibake repair, URL canonicalization, hashing helpers
│   ├── storage/                # SQLite schema and idempotent DB repositories
│   ├── collectors/             # DM JSON parser, yt-dlp fetcher, Playwright capture, FFmpeg prep
│   ├── detectors/              # Metadata rules, Gemini VLM detector, audio analyzer, ensemble
│   ├── analytics/              # DM stats, AI calibration metrics, Feed vs. DM comparison
│   └── reporting/              # Matplotlib/Seaborn charts and Jinja2 Markdown/HTML templates
├── scripts/
│   └── label_sample.py         # Interactive stratified ground-truth labeling helper
├── reports/                    # Generated figures and compiled Markdown/HTML reports
└── tests/                      # Fully offline unit & E2E test suite with anonymized fixtures
```

---

## Development

All tests run 100% offline with mocked network/Playwright/FFmpeg/VLM I/O and strictly anonymized fixtures:

```bash
# Install dev dependencies
uv sync --extra dev

# Run linter and formatter checks
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts

# Run test suite
uv run pytest -v
```

---

## Privacy & Disclaimer

- **Keep Personal Data Local:** `data/`, `media/`, `.env`, and `*.db` are gitignored by default. Never commit your Instagram export, browser session profile, or `.env` file. If your repository is public, avoid committing generated reports under `reports/` that include real friend or thread names.
- **Personal Research Only:** ReelScope is built for personal data analysis and empirical research on your own account data. Respect platform Terms of Service, keep conservative rate limits during feed capture, and do not redistribute scraped third-party media.
- **Probabilistic Detection:** Automated AI detection is inherently probabilistic. Treat outputs as statistical estimates calibrated against your manual validation sample—not definitive proof for individual videos.

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.
