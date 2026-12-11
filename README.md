### W.I.P !


# ReelScope

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**ReelScope** is a local-first Python data pipeline and analytics toolkit for auditing Instagram Reels across two distinct sources:

1. **DM History Analysis:** Parses your official Instagram Data Export (JSON) to map Reels exchanged with friends—volume, peak hours, reciprocity, top creators, and how much AI content actually enters your social circle.
2. **Feed AI-Content Audit:** Captures a configurable sample of Reels from your feed, extracts keyframes, audio, and metadata, and runs a multi-signal classification pipeline to estimate the prevalence of AI-generated media.
3. **Comparative Reporting:** Aggregates both datasets in a single SQLite database, generates publication-ready charts, and compiles a structured Markdown/HTML report comparing what the algorithm serves you vs. what your friends share.

---

## Key Features

- **Official Meta Export Parser:** Automatically handles Meta's infamous UTF-8/Latin-1 mojibake encoding bug and canonicalizes Reel shortcodes across URL formats.
- **Resumable SQLite Pipeline:** Every ingestion, media download, and inference step is idempotent. Interrupt and resume large batches without duplicating work or re-paying API costs.
- **Multi-Signal AI Detection:** Combines platform metadata (Instagram's *AI Info* flags, C2PA markers), visual keyframe analysis via multimodal VLMs, and audio/speech heuristics rather than relying on a single brittle classifier.
- **Calibrated Evaluation:** Includes a lightweight CLI tool for manually labeling a ground-truth validation subset so you can measure detector precision and recall before trusting final charts.

---

## Pipeline Architecture

```text
[IG JSON Export] ──► dm_export.py ──────┐
                                        ├──► SQLite (reelscope.db) ──► detectors/ ──► analytics/ ──► reports/
[Reels Feed]     ──► feed_playwright.py ┘          │                      ▲
                                                   └──► ffmpeg (frames/audio)
```

### AI Classification Taxonomy

Instead of a reductive binary guess, ReelScope classifies each Reel into five categories with an attached confidence score and textual evidence:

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
- **[uv](https://docs.astral.sh/uv/)** (recommended for environment management)
- **FFmpeg** available in your system `PATH`
- **Playwright browsers** (for feed capture)
- A Vision-Language Model API key (e.g., Gemini API) configured in `.env`

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone [https://github.com/](https://github.com/)<your-username>/reelscope.git
cd reelscope
uv sync
uv run playwright install chromium
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and add your API key(s) and optional custom paths. Adjust rate-limiting, frame sampling intervals, and detection thresholds in `configs/default.toml`.

### 3. Prepare your Instagram Data Export (for DM analysis)

1. Go to **Meta Accounts Center → Your information and permissions → Download your information**.
2. Select **Messages** and choose **JSON** format (Media quality can be set to Low to keep the archive small).
3. Extract the archive into `data/raw/ig_export/`.

---

## Usage

Run each pipeline stage independently via the CLI:

```bash
# 1. Parse DM export JSON files into SQLite
uv run reelscope ingest-dm --export-dir data/raw/ig_export

# 2. Capture a batch of Reels from your feed (resumable)
uv run reelscope capture-feed --limit 200

# 3. Extract keyframes/audio and run multi-signal AI detection
uv run reelscope detect --batch-size 50

# 4. (Optional) Manually label a validation sample to check accuracy
uv run python scripts/label_sample.py --count 50

# 5. Generate charts and compile the final report
uv run reelscope report --output reports/final_report.md
```

---

## Project Structure

```text
reelscope/
├── configs/            # Pipeline parameters and AI classification rubric
├── data/               # Local-only raw exports, media, and SQLite DB (gitignored)
├── src/reelscope/
│   ├── collectors/     # DM JSON parser, yt-dlp fetcher, Playwright capture, FFmpeg prep
│   ├── detectors/      # Metadata rules, VLM vision analyzer, audio analyzer, ensemble
│   ├── storage/        # SQLite schema and idempotent DB repositories
│   ├── analytics/      # DM metrics, AI prevalence stats, Feed vs. DM comparisons
│   └── reporting/      # Chart generation and Jinja2 report compilation
├── scripts/            # Ground-truth labeling utilities
├── reports/            # Generated charts and final reports
└── tests/              # Unit tests with anonymized fixtures
```

---

## Development

```bash
# Run linter and formatter checks
uv run ruff check src tests
uv run ruff format --check src tests

# Run test suite (offline, mocked I/O)
uv run pytest -q
```

---

## Privacy & Disclaimer

- **Personal Research Only:** ReelScope is built for personal data analysis and empirical research on your own account data. Respect platform Terms of Service, apply conservative rate limits during feed capture, and do not redistribute scraped third-party media.
- **Probabilistic Detection:** Automated AI detection is inherently probabilistic. Treat outputs as statistical estimates calibrated against your manual validation sample—not definitive proof for individual videos.

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.
