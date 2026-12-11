# ReelScope — Master Implementation Specification (`agent/plan.md`)

> **Purpose:** This document is the single-source-of-truth engineering blueprint for building **ReelScope** (`slop-audit`) from an empty scaffold to a fully tested, production-ready local Python pipeline. An autonomous coding agent MUST be able to execute every milestone strictly from this file and [`agent/AGENTS.md`](AGENTS.md) without guessing schemas, function signatures, CLI flags, algorithms, or test expectations.

---

## 0. Milestone Progress Tracker

Update each milestone checkbox to `[x]` ONLY after all files, tests, and verification gates for that milestone pass.

| Milestone | Scope | Primary Deliverables | Status |
| :--- | :--- | :--- | :---: |
| **M0** | Scaffolding, Config, Models & Utils | `pyproject.toml`, `.env.example`, `configs/*`, `models.py`, `utils.py`, `config.py`, `tests/test_models_utils.py` | `[x]` |
| **M1** | SQLite Storage & Resumability Layer | `storage/schema.sql`, `storage/db.py`, `tests/test_storage.py` | `[x]` |
| **M2** | DM Export Ingestion & Media Downloader | `collectors/dm_export.py`, `collectors/dm_downloader.py`, anonymized fixtures, `tests/test_dm_export.py`, `tests/test_dm_downloader.py` | `[x]` |
| **M3** | Feed Playwright Capture & FFmpeg Media Prep | `collectors/feed_playwright.py`, `collectors/media_prep.py`, anonymized fixtures, `tests/test_feed_playwright.py`, `tests/test_media_prep.py` | `[x]` |
| **M4** | Multi-Signal AI Detection Engine | `detectors/{base,metadata_rules,vlm_detector,audio_detector,ensemble}.py`, `tests/test_detectors.py`, `tests/test_ensemble.py` | `[x]` |
| **M5** | Ground-Truth Labeling & Analytics Layer | `scripts/label_sample.py`, `analytics/{dm_stats,ai_stats,comparison}.py`, `tests/test_analytics.py` | `[x]` |
| **M6** | Visualization & Report Generation | `reporting/{charts,builder}.py`, `reporting/templates/report.{md,html}.j2`, `tests/test_reporting.py` | `[x]` |
| **M7** | CLI Orchestration & Offline E2E Pipeline Test | `cli.py`, `tests/test_cli_e2e.py`, final README/doc sync check | `[x]` |

---

## 1. Autonomous Agent Operating Protocol

### 1.1 Execution Loop (Strict Order)
Execute milestones **strictly in order (`M0` → `M7`)**. For each milestone:
1. Read the milestone section in this file and inspect any existing upstream files (`models.py`, `storage/schema.sql`, `configs/default.toml`).
2. Create or update ONLY the files specified for that milestone (plus corresponding `__init__.py` exports).
3. Write comprehensive offline unit tests with mocked external I/O (`yt-dlp`, Playwright, `ffmpeg`, Gemini API, `faster-whisper`).
4. Run the mandatory verification gate:
   ```bash
   uv sync --extra dev
   uv run ruff check src tests scripts
   uv run ruff format --check src tests scripts
   uv run pytest -q
   ```
5. Do NOT proceed to the next milestone until all checks exit with code `0`.
6. Mark the milestone `[x]` in Section 0 of this file.

### 1.2 Non-Negotiable Engineering Invariants
- **Python 3.12+** with `from __future__ import annotations` at the top of every `.py` file.
- **Strict typing** on every function parameter, return type, and dataclass field; prefer `@dataclass(slots=True)`.
- **Zero `print()` calls** inside `src/reelscope/` (except CLI stdout rendering in `cli.py` via `sys.stdout.write` / dedicated formatting helpers). Use `logger = logging.getLogger(__name__)` everywhere else.
- **Strict module boundaries:**
  - `models.py` & `utils.py`: pure logic/types only, zero DB or network I/O.
  - `storage/`: SQLite persistence only; every write is idempotent (`INSERT OR IGNORE` / `ON CONFLICT DO UPDATE`).
  - `collectors/`: writes raw media/session artifacts to `data/` and structured rows via `Database`.
  - `detectors/`: every detector subclasses `BaseDetector` and returns `DetectorSignal`; no vendor SDK imported in `cli.py` or `analytics/`.
  - `analytics/`: reads from `Database`, returns typed dataclasses / `pandas.DataFrame`s; zero plotting and zero file writes.
  - `reporting/`: consumes analytics dataclasses, writes PNG/SVG charts and rendered Markdown/HTML reports.
  - `cli.py`: thin `argparse` orchestration only.
- **No secrets or personal data in git:** never hardcode API keys, session cookies, usernames, or commit anything under `data/`. All test fixtures under `tests/fixtures/` must use fictional handles (`@demo_creator_1`, `Alex Nowak`, `Łukasz Testowy`).
- **Schema synchronization:** any field added to `models.py` MUST be reflected in `storage/schema.sql`, `storage/db.py`, and `tests/test_storage.py` in the same milestone.
- **Versioned AI assessments:** changing rubric criteria, VLM prompt, or ensemble thresholds MUST bump `detector_version` in `configs/ai_rubric.yaml`.
- **Deferred Scope:** Feed Capture Mode B (screen capture + OCR) and PDF rendering are explicitly **out of scope for v1** and MUST NOT be implemented unless requested in a future spec.

---

## 2. Packaging, Environment & Configuration Contracts

### 2.1 `pyproject.toml`
Create `pyproject.toml` at repo root with this exact specification:

```toml
[build-system]
requires = ["hatchling>=1.25.0"]
build-backend = "hatchling.build"

[project]
name = "reelscope"
version = "0.1.0"
description = "Local-first pipeline and analytics toolkit for auditing Instagram Reels across DMs and Feeds."
readme = "README.md"
license = { file = "LICENSE" }
requires-python = ">=3.12"
dependencies = [
    "google-genai>=1.0.0",
    "jinja2>=3.1.4",
    "matplotlib>=3.9.0",
    "pandas>=2.2.0",
    "pillow>=10.4.0",
    "playwright>=1.48.0",
    "python-dotenv>=1.0.1",
    "pyyaml>=6.0.2",
    "seaborn>=0.13.2",
    "yt-dlp>=2024.10.0",
]

[project.optional-dependencies]
audio = [
    "faster-whisper>=1.1.0",
]
dev = [
    "pytest>=8.3.0",
    "pytest-cov>=5.0.0",
    "ruff>=0.7.0",
]

[project.scripts]
reelscope = "reelscope.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["src/reelscope"]

[tool.ruff]
target-version = "py312"
line-length = 100
src = ["src", "tests", "scripts"]

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM", "RUF"]
ignore = ["E501"]

[tool.ruff.format]
quote-style = "double"
indent-style = "space"

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
```

### 2.2 `.env.example`
Create `.env.example` at repo root:

```dotenv
# Vision-Language Model API (Google Gemini)
GEMINI_API_KEY=your_gemini_api_key_here

# Optional path overrides (defaults are configured in configs/default.toml)
REELSCOPE_CONFIG_PATH=configs/default.toml
REELSCOPE_RUBRIC_PATH=configs/ai_rubric.yaml
REELSCOPE_DATA_DIR=data
REELSCOPE_DB_PATH=data/reelscope.db

# Optional Instagram account settings (NEVER commit real credentials or profiles)
# Display name as shown in Instagram DM export JSON ("sender_name") to compute is_from_me
IG_DISPLAY_NAME=
# Path to a persistent Playwright Chromium user-data directory for logged-in feed capture
IG_USER_DATA_DIR=data/raw/playwright_profile

# Logging level: DEBUG | INFO | WARNING | ERROR
REELSCOPE_LOG_LEVEL=INFO
```

### 2.3 `configs/default.toml`
Create `configs/default.toml` with these exact sections and keys:

```toml
[paths]
data_dir = "data"
db_path = "data/reelscope.db"
ig_export_dir = "data/raw/ig_export"
feed_sessions_dir = "data/raw/feed_sessions"
videos_dir = "data/media/videos"
frames_dir = "data/media/frames"
audio_dir = "data/media/audio"
ground_truth_csv = "data/ground_truth/manual_labels.csv"
reports_dir = "reports"
figures_dir = "reports/figures"
rubric_path = "configs/ai_rubric.yaml"

[dm_downloader]
delay_min_sec = 2.0
delay_max_sec = 6.0
max_retries = 2
socket_timeout_sec = 20
max_video_height = 720

[feed_capture]
reels_url = "https://www.instagram.com/reels/"
default_limit = 100
scroll_delay_min_sec = 3.0
scroll_delay_max_sec = 12.0
max_consecutive_duplicates = 15
download_videos = true
headless = false
page_timeout_ms = 30000

[media_prep]
frame_count = 6
frame_max_width = 768
frame_jpeg_quality = 85
edge_trim_ratio = 0.05
audio_sample_rate = 16000
audio_channels = 1

[detection]
vlm_model = "gemini-2.5-flash"
vlm_temperature = 0.1
vlm_max_retries = 3
vlm_retry_base_sec = 2.0
vlm_timeout_sec = 45.0
whisper_enabled = true
whisper_model = "base"
whisper_device = "cpu"
whisper_compute_type = "int8"
default_batch_size = 50

[ensemble]
weight_visual = 0.55
weight_audio = 0.25
weight_metadata = 0.20
ai_threshold = 0.60
human_threshold = 0.35
min_confidence = 0.45
conflict_delta = 0.55
metadata_floor_score = 0.80
hybrid_visual_max = 0.38
hybrid_audio_min = 0.70

[reporting]
chart_dpi = 300
chart_style = "whitegrid"
top_n_threads = 15
top_n_creators = 15
default_format = "both"
```

### 2.4 `configs/ai_rubric.yaml`
Create `configs/ai_rubric.yaml` with this exact structure:

```yaml
detector_version: "v1.0.0"

taxonomy:
  human:
    description: "Authentic live-action footage, standard human editing, screen recordings, or traditional human-made digital art/animation without generative AI synthesis."
  ai_full_video:
    description: "Predominantly generative AI video synthesis (e.g., Sora, Veo, Kling, Runway, Luma, Pika) with synthesized motion, morphing textures, or uncanny physics."
  ai_hybrid:
    description: "Real, stock, or gameplay footage combined with generative AI elements such as synthetic AI voiceovers, AI talking-head avatars, face swaps, or AI-generated visual inserts."
  ai_slideshow:
    description: "Static or Ken Burns-animated sequence of AI-generated images (often paired with captions or voiceover, characteristic of AI-slop carousels/storytimes)."
  uncertain:
    description: "Insufficient visual/audio evidence, heavy compression/obstruction, or genuinely conflicting signals preventing a reliable classification."

metadata_rules:
  ai_hashtags:
    - "#ai"
    - "#aiart"
    - "#aivideo"
    - "#aigenerated"
    - "#aislop"
    - "#sora"
    - "#soraai"
    - "#runway"
    - "#runwayml"
    - "#kling"
    - "#klingai"
    - "#veo"
    - "#veo2"
    - "#veo3"
    - "#midjourney"
    - "#lumadreammachine"
    - "#pikalabs"
    - "#hailuo"
    - "#heygen"
    - "#elevenlabs"
    - "#madewithai"
  ai_caption_phrases:
    - "made with ai"
    - "generated by ai"
    - "ai generated"
    - "created with sora"
    - "created with veo"
    - "created with kling"
    - "created with runway"
    - "ai animation"
    - "ai short film"
  c2pa_and_encoder_markers:
    - "c2pa"
    - "trainedalgorithmicmedia"
    - "compositewithtrainedalgorithmicmedia"
    - "openai"
    - "sora"
    - "runway"
    - "kling"
    - "midjourney"
    - "heygen"
    - "elevenlabs"
    - "luma"
    - "pika"
    - "google deepmind"
    - "veo"
  ai_handle_hints:
    - "aivideo"
    - "aiart"
    - "aislop"
    - "sora"
    - "midjourney"

audio_rules:
  slop_script_phrases:
    - "wait until the end"
    - "wait for the end"
    - "number one will shock you"
    - "you won't believe what happened next"
    - "scientists still can't explain"
    - "did you know that"
    - "here are three facts"
    - "follow for part two"
    - "like and subscribe for more"
    - "top 5 scariest"
    - "pov you wake up"
  min_words_for_transcript_scoring: 8

vlm_prompt:
  system: |
    You are an empirical media forensics analyst auditing Instagram Reels for generative AI content.
    Classify the Reel strictly using the 5-class taxonomy:
    - "human": Real camera footage, standard editing, human-made graphics/memes/screen recordings.
    - "ai_full_video": Predominantly generative AI video synthesis (unnatural temporal morphing, impossible physics, plastic skin/lighting, garbled background text/hands across frames).
    - "ai_hybrid": Real/stock/gameplay footage paired with AI talking-head avatar, deepfake face-swap, or obvious AI-generated overlay inserts.
    - "ai_slideshow": Sequence of still or slow-panning AI-generated images (hyper-glossy diffusion aesthetic, inconsistent character faces between frames, Ken Burns motion).
    - "uncertain": Too blurry, dark, abstract, or ambiguous to determine reliably.

    Be conservative and calibrated: do NOT over-classify heavily edited human videos, CGI games, or beauty filters as AI. Base your decision strictly on observable visual evidence across the supplied chronological keyframes and caption context.
    Respond ONLY with valid JSON matching the required schema.
  user_template: |
    Analyze these {frame_count} chronological keyframes extracted from an Instagram Reel.
    Caption: {caption}
    Author handle: {author_handle}
    Duration (sec): {duration_sec}

    Return JSON with:
    - label: one of ["human", "ai_full_video", "ai_hybrid", "ai_slideshow", "uncertain"]
    - ai_probability: float in [0.0, 1.0] estimating probability that this Reel contains substantial generative AI content (0.0 = definitely human, 1.0 = definitely generative AI)
    - confidence: float in [0.0, 1.0] representing your certainty in the chosen label
    - is_slideshow: boolean indicating whether frames depict static/Ken-Burns still images rather than continuous motion video
    - visual_artifacts: list of concise observed visual cues (max 6 strings)
    - reasoning: 1-3 sentence concise justification citing specific visual observations
```

---

## 3. Core Domain Models, Utilities & Config Loader

### 3.1 `src/reelscope/models.py`
Pure domain types (`from __future__ import annotations`, `@dataclass(slots=True)`, zero I/O).

#### Type Aliases
```python
ReelSource = Literal["dm", "feed", "both"]
ReelAvailability = Literal["available", "deleted", "private", "unknown"]
AILabel = Literal["human", "ai_full_video", "ai_hybrid", "ai_slideshow", "uncertain"]
SignalSource = Literal["metadata", "visual", "audio"]
FeedSessionStatus = Literal["running", "completed", "interrupted", "failed"]

VALID_AI_LABELS: tuple[AILabel, ...] = (
    "human",
    "ai_full_video",
    "ai_hybrid",
    "ai_slideshow",
    "uncertain",
)
AI_POSITIVE_LABELS: frozenset[AILabel] = frozenset(
    {"ai_full_video", "ai_hybrid", "ai_slideshow"}
)
```

#### Dataclasses
1. `ReelRecord`:
   - `reel_id: str`
   - `url: str`
   - `source: ReelSource`
   - `author_handle: str | None = None`
   - `caption: str | None = None`
   - `duration_sec: float | None = None`
   - `ig_ai_label: bool | None = None`
   - `availability: ReelAvailability = "unknown"`
   - `video_path: str | None = None`
   - `frames_dir: str | None = None`
   - `audio_path: str | None = None`
   - `raw_metadata_json: str | None = None`
   - `captured_at: str | None = None` (ISO-8601 UTC string)
   - `updated_at: str | None = None`
2. `DMShareEvent`:
   - `event_id: str`
   - `reel_id: str`
   - `thread_id: str`
   - `thread_name: str`
   - `sender: str`
   - `timestamp_ms: int`
   - `reaction_count: int = 0`
   - `reactions_json: str = "[]"`
   - `is_from_me: bool = False`
3. `MediaArtifacts`:
   - `reel_id: str`
   - `video_path: Path | None = None`
   - `frame_paths: tuple[Path, ...] = ()`
   - `audio_path: Path | None = None`
   - `container_tags: dict[str, str] = field(default_factory=dict)`
4. `DetectorSignal`:
   - `detector_name: str`
   - `signal_source: SignalSource`
   - `available: bool`
   - `score: float | None = None` (clamped `[0.0, 1.0]`, probability of generative AI)
   - `predicted_label: AILabel | None = None`
   - `confidence: float = 0.0` (clamped `[0.0, 1.0]`)
   - `flags: dict[str, Any] = field(default_factory=dict)`
   - `evidence: list[str] = field(default_factory=list)`
   - `error: str | None = None`
5. `AIDetectionResult`:
   - `reel_id: str`
   - `detector_version: str`
   - `final_label: AILabel`
   - `confidence: float`
   - `visual_score: float | None = None`
   - `audio_score: float | None = None`
   - `metadata_flag: bool = False`
   - `signals_json: str = "{}"`
   - `evidence_json: str = "[]"`
   - `assessed_at: str = ""`
6. `GroundTruthLabel`:
   - `reel_id: str`
   - `human_label: AILabel`
   - `notes: str = ""`
   - `labeled_at: str = ""`
7. `FeedSessionRecord`:
   - `session_id: str`
   - `started_at: str`
   - `finished_at: str | None = None`
   - `target_limit: int = 0`
   - `captured_count: int = 0`
   - `status: FeedSessionStatus = "running"`
   - `raw_dump_path: str | None = None`
8. Pipeline Stage Summary Dataclasses (returned by collectors/detectors and displayed by `cli.py`):
   - `DMIngestSummary(files_scanned: int, threads_processed: int, messages_scanned: int, dm_events_inserted: int, unique_reels_upserted: int, warnings: int)`
   - `DownloadSummary(attempted: int, downloaded: int, skipped: int, deleted: int, private: int, failed: int)`
   - `FeedCaptureSummary(session_id: str, captured: int, skipped_existing: int, videos_downloaded: int, status: FeedSessionStatus, raw_dump_path: str | None)`
   - `MediaPrepSummary(attempted: int, processed: int, skipped: int, failed: int)`
   - `DetectionSummary(detector_version: str, attempted: int, assessed: int, skipped: int, failed: int, label_counts: dict[str, int])`

### 3.2 `src/reelscope/utils.py`
Pure utility functions with 100% unit test coverage:

1. `fix_ig_encoding(text: str) -> str`:
   - Exact implementation from `agent/AGENTS.md`:
     ```python
     def fix_ig_encoding(text: str) -> str:
         try:
             return text.encode("latin1").decode("utf-8")
         except (UnicodeEncodeError, UnicodeDecodeError):
             return text
     ```
2. `fix_ig_encoding_recursive(obj: Any) -> Any`:
   - Recursively repairs all `str` values and dict keys in nested `dict`/`list` structures parsed from Meta JSON exports.
3. `canonicalize_reel_url(url: str) -> tuple[str, str] | None`:
   - Accepts any string (raw URL or URL with trailing punctuation).
   - Matches Instagram domains (`instagram.com`, `www.instagram.com`, `m.instagram.com`, `instagr.am`) with paths:
     - `/(?:[A-Za-z0-9._]+/)?(?:reel|reels|p)/([A-Za-z0-9_-]{5,40})(?:/|$|\?|#)`
   - Rejects non-Instagram domains, `/stories/`, `/explore/`, `/accounts/`, or shortcodes shorter than 5 chars.
   - Returns `(reel_id, f"https://www.instagram.com/reel/{reel_id}/")`.
4. `extract_reel_urls_from_text(text: str) -> list[tuple[str, str]]`:
   - Finds all HTTP(S) URLs in free-form message `content`, passes each through `canonicalize_reel_url`, and returns deduplicated `(reel_id, canonical_url)` pairs preserving order.
5. `deterministic_dm_event_id(thread_id: str, sender: str, timestamp_ms: int, reel_id: str) -> str`:
   - Computes `hashlib.sha256(f"{thread_id}|{sender}|{timestamp_ms}|{reel_id}".encode("utf-8")).hexdigest()[:24]`.
6. `utc_now_iso() -> str`:
   - `datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")`.
7. `clamp(value: float, low: float = 0.0, high: float = 1.0) -> float`.
8. `sleep_with_jitter(min_sec: float, max_sec: float, sleep_fn: Callable[[float], None] = time.sleep) -> float`:
   - Sleeps `random.uniform(min_sec, max_sec)` (if `max_sec > 0`) and returns actual delay; `sleep_fn` is injectable so unit tests run instantaneously.

### 3.3 `src/reelscope/config.py`
Loads configuration with explicit precedence:
**Explicit function/CLI arguments > Environment variables (`.env`) > `configs/default.toml` > Hardcoded defaults.**

- Dataclasses: `PathsConfig`, `DMDownloaderConfig`, `FeedCaptureConfig`, `MediaPrepConfig`, `DetectionConfig`, `EnsembleConfig`, `ReportingConfig`, `AIRubricConfig`, `AppConfig`.
- `load_config(config_path: Path | None = None, rubric_path: Path | None = None, load_env: bool = True) -> AppConfig`:
  - Calls `dotenv.load_dotenv()` when `load_env=True`.
  - Reads TOML via stdlib `tomllib`.
  - Applies env overrides: `REELSCOPE_DATA_DIR`, `REELSCOPE_DB_PATH`, `REELSCOPE_RUBRIC_PATH`, `GEMINI_API_KEY`, `IG_DISPLAY_NAME`, `IG_USER_DATA_DIR`, `REELSCOPE_LOG_LEVEL`.
  - Loads `AIRubricConfig` from `configs/ai_rubric.yaml` via `yaml.safe_load` and validates that `detector_version` is a non-empty string and all 5 taxonomy keys exist.
- `configure_logging(level: str = "INFO") -> None`: configures root `logging` handler to `sys.stderr` with timestamp + level + logger name.

---

## 4. SQLite Persistence Contract (`src/reelscope/storage/`)

### 4.1 `src/reelscope/storage/schema.sql`
Exact DDL (schema version `1`):

```sql
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reels (
    reel_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('dm', 'feed', 'both')),
    author_handle TEXT,
    caption TEXT,
    duration_sec REAL,
    ig_ai_label INTEGER CHECK (ig_ai_label IN (0, 1) OR ig_ai_label IS NULL),
    availability TEXT NOT NULL DEFAULT 'unknown'
        CHECK (availability IN ('available', 'deleted', 'private', 'unknown')),
    video_path TEXT,
    frames_dir TEXT,
    audio_path TEXT,
    raw_metadata_json TEXT,
    captured_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dm_events (
    event_id TEXT PRIMARY KEY,
    reel_id TEXT NOT NULL REFERENCES reels(reel_id) ON DELETE CASCADE,
    thread_id TEXT NOT NULL,
    thread_name TEXT NOT NULL,
    sender TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    reaction_count INTEGER NOT NULL DEFAULT 0,
    reactions_json TEXT NOT NULL DEFAULT '[]',
    is_from_me INTEGER NOT NULL DEFAULT 0 CHECK (is_from_me IN (0, 1))
);

CREATE TABLE IF NOT EXISTS ai_assessments (
    assessment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    reel_id TEXT NOT NULL REFERENCES reels(reel_id) ON DELETE CASCADE,
    detector_version TEXT NOT NULL,
    final_label TEXT NOT NULL
        CHECK (final_label IN ('human', 'ai_full_video', 'ai_hybrid', 'ai_slideshow', 'uncertain')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    visual_score REAL CHECK (visual_score IS NULL OR (visual_score >= 0.0 AND visual_score <= 1.0)),
    audio_score REAL CHECK (audio_score IS NULL OR (audio_score >= 0.0 AND audio_score <= 1.0)),
    metadata_flag INTEGER NOT NULL DEFAULT 0 CHECK (metadata_flag IN (0, 1)),
    signals_json TEXT NOT NULL DEFAULT '{}',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    assessed_at TEXT NOT NULL,
    UNIQUE (reel_id, detector_version)
);

CREATE TABLE IF NOT EXISTS feed_sessions (
    session_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    target_limit INTEGER NOT NULL DEFAULT 0,
    captured_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'interrupted', 'failed')),
    raw_dump_path TEXT
);

CREATE TABLE IF NOT EXISTS ground_truth (
    reel_id TEXT PRIMARY KEY REFERENCES reels(reel_id) ON DELETE CASCADE,
    human_label TEXT NOT NULL
        CHECK (human_label IN ('human', 'ai_full_video', 'ai_hybrid', 'ai_slideshow', 'uncertain')),
    notes TEXT NOT NULL DEFAULT '',
    labeled_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reels_source ON reels(source);
CREATE INDEX IF NOT EXISTS idx_reels_availability ON reels(availability);
CREATE INDEX IF NOT EXISTS idx_dm_events_reel_id ON dm_events(reel_id);
CREATE INDEX IF NOT EXISTS idx_dm_events_thread_id ON dm_events(thread_id);
CREATE INDEX IF NOT EXISTS idx_dm_events_timestamp_ms ON dm_events(timestamp_ms);
CREATE INDEX IF NOT EXISTS idx_ai_assessments_version_label
    ON ai_assessments(detector_version, final_label);
```

### 4.2 `src/reelscope/storage/db.py`
Class `Database`:
- `__init__(self, db_path: Path | str)`: creates parent directory if needed (unless `:memory:`), opens `sqlite3.Connection` with `row_factory = sqlite3.Row`, executes `PRAGMA journal_mode = WAL;` (skipped on `:memory:`), `PRAGMA foreign_keys = ON;`, `PRAGMA busy_timeout = 5000;`.
- Context manager (`__enter__`, `__exit__`) + `close()`.
- `init_schema(self) -> None`: executes bundled `schema.sql` (`importlib.resources` / `Path(__file__).with_name("schema.sql")`), inserts `(1, utc_now_iso())` into `schema_migrations` with `INSERT OR IGNORE`.

#### Exact Upsert & Merge Rules
1. `upsert_reel(self, reel: ReelRecord) -> None`:
   - `ON CONFLICT(reel_id) DO UPDATE SET`:
     - `source`:
       ```sql
       CASE
           WHEN reels.source = excluded.source THEN reels.source
           ELSE 'both'
       END
       ```
     - `author_handle = COALESCE(excluded.author_handle, reels.author_handle)`
     - `caption = COALESCE(excluded.caption, reels.caption)`
     - `duration_sec = COALESCE(excluded.duration_sec, reels.duration_sec)`
     - `ig_ai_label = COALESCE(excluded.ig_ai_label, reels.ig_ai_label)`
     - `availability`: if `excluded.availability != 'unknown'` use `excluded.availability`, else keep `reels.availability`.
     - `video_path = COALESCE(excluded.video_path, reels.video_path)`
     - `frames_dir = COALESCE(excluded.frames_dir, reels.frames_dir)`
     - `audio_path = COALESCE(excluded.audio_path, reels.audio_path)`
     - `raw_metadata_json = COALESCE(excluded.raw_metadata_json, reels.raw_metadata_json)`
     - `updated_at = excluded.updated_at`
   - Never overwrites an earlier `captured_at`.
2. `insert_dm_event(self, event: DMShareEvent) -> bool`:
   - Uses `INSERT OR IGNORE INTO dm_events ...`. Returns `True` if a new row was inserted (`cursor.rowcount == 1`), `False` if duplicate.
3. `upsert_ai_assessment(self, result: AIDetectionResult) -> None`:
   - `ON CONFLICT(reel_id, detector_version) DO UPDATE SET final_label=excluded.final_label, confidence=excluded.confidence, visual_score=excluded.visual_score, audio_score=excluded.audio_score, metadata_flag=excluded.metadata_flag, signals_json=excluded.signals_json, evidence_json=excluded.evidence_json, assessed_at=excluded.assessed_at`.
4. `upsert_feed_session(self, session: FeedSessionRecord) -> None`.
5. `upsert_ground_truth(self, label: GroundTruthLabel) -> None`.

#### Required Query Methods
- `get_reel(self, reel_id: str) -> ReelRecord | None`
- `reel_exists(self, reel_id: str) -> bool`
- `list_reels(self, source: ReelSource | Literal["all"] = "all", availability: ReelAvailability | None = None) -> list[ReelRecord]`
- `get_reels_needing_download(self, limit: int | None = None, force: bool = False) -> list[ReelRecord]`
  - Default (`force=False`): `source IN ('dm', 'both') AND availability = 'unknown' AND video_path IS NULL`.
  - When `force=True`: `source IN ('dm', 'both')`.
- `get_reels_needing_media_prep(self, source: ReelSource | Literal["all"] = "all", limit: int | None = None, force: bool = False) -> list[ReelRecord]`
  - Selects reels with `video_path IS NOT NULL` where `frames_dir IS NULL` (or all with `video_path IS NOT NULL` if `force=True`).
- `get_reels_needing_detection(self, detector_version: str, source: ReelSource | Literal["all"] = "all", limit: int | None = None, force: bool = False) -> list[ReelRecord]`
  - Selects reels with `availability != 'deleted' AND availability != 'private'` that have no row in `ai_assessments` for `detector_version` (or all matching reels if `force=True`).
- `list_dm_events(self) -> list[DMShareEvent]`
- `list_assessments(self, detector_version: str | None = None) -> list[AIDetectionResult]` (when `detector_version` is `None`, selects latest `detector_version` in `ai_assessments` ordered by `assessed_at DESC`).
- `list_ground_truth(self) -> list[GroundTruthLabel]`
- `get_latest_detector_version(self) -> str | None`
- `get_pipeline_status(self) -> dict[str, Any]` (counts of reels by source & availability, dm_events count, media-prepped count, assessments by version, ground_truth count, feed_sessions count).

---

## 5. Collectors Specification (`src/reelscope/collectors/`)

### 5.1 `src/reelscope/collectors/dm_export.py`
**Purpose:** Parse official Meta Accounts Center JSON exports into `reels` and `dm_events`.

#### Supported Export Directory Structures
Search recursively under `export_dir` for all `message_*.json` files matching any of:
- `<export_dir>/your_instagram_activity/messages/inbox/<thread_dir>/message_*.json`
- `<export_dir>/messages/inbox/<thread_dir>/message_*.json`
- `<export_dir>/inbox/<thread_dir>/message_*.json`
- Fallback: any `**/message_*.json` directly inside `export_dir` (logs info with matched count).

Sort discovered files deterministically by path so repeated runs are deterministic.

#### Parsing Logic per `message_*.json`
1. Load JSON with UTF-8, apply `fix_ig_encoding_recursive(data)`.
2. Extract:
   - `thread_id`: parent directory name (e.g., `alexnowak_1234567890`).
   - `thread_name`: `data.get("title") or thread_id`.
   - `messages`: `data.get("messages", [])` (if not a `list`, log warning and skip file).
3. Determine `my_name`:
   - Priority 1: explicit `my_username` CLI arg / `IG_DISPLAY_NAME` env var (case-insensitive trimmed match against `sender_name`).
   - Priority 2: if not provided, infer across all scanned threads by selecting the `participants[].name` appearing in the highest number of distinct threads (requires `>= 2` threads and strictly unique top participant); log a `WARNING` with the inferred name or warn that `is_from_me` defaults to `False` if ambiguous.
4. For each message `msg`:
   - `sender = str(msg.get("sender_name") or "unknown")`
   - `timestamp_ms = int(msg.get("timestamp_ms") or 0)`
   - Collect candidate Reel URLs from:
     - `msg.get("share", {}).get("link")` (if `share` is a dict)
     - `extract_reel_urls_from_text(msg.get("content", ""))` (if `content` is a str)
   - Deduplicate `(reel_id, canonical_url)` within the single message.
   - Extract optional metadata from `share`:
     - `author_handle`: `share.get("original_content_owner")` if non-empty string.
     - `caption`: `share.get("share_text")` if non-empty string.
   - Extract reactions: `reactions = msg.get("reactions") or []` (if list, normalize each item to `{"actor": ..., "reaction": ...}`, store `reaction_count = len(reactions)` and `reactions_json`).
   - For each `(reel_id, canonical_url)`:
     - Upsert `ReelRecord(reel_id=reel_id, url=canonical_url, source="dm", author_handle=author_handle, caption=caption, availability="unknown", captured_at=utc_now_iso())`.
     - Compute `event_id = deterministic_dm_event_id(thread_id, sender, timestamp_ms, reel_id)`.
     - Insert `DMShareEvent(...)` via `db.insert_dm_event`.
5. Wrap DB writes in a transaction per file for speed and crash safety.
6. Signature:
   ```python
   def ingest_dm_export(
       db: Database,
       export_dir: Path,
       my_display_name: str | None = None,
   ) -> DMIngestSummary
   ```

### 5.2 `src/reelscope/collectors/dm_downloader.py`
**Purpose:** Resumably fetch metadata and optionally `.mp4` videos for DM Reels via `yt-dlp`.

#### Injectable Fetcher Protocol (for 100% offline unit tests)
```python
class YTDLPFetcher(Protocol):
    def fetch(
        self,
        url: str,
        output_path: Path,
        download_video: bool,
        max_height: int,
        timeout_sec: int,
    ) -> dict[str, Any]: ...
```
Default concrete implementation `DefaultYTDLPFetcher` invokes `yt_dlp.YoutubeDL(opts).extract_info(url, download=download_video)` with `quiet=True`, `no_warnings=True`, `format=f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"`, `outtmpl=str(output_path)`.

#### Availability Classification from Error Messages
When `fetch()` raises an exception, inspect `str(exc).lower()`:
- **Private** (`availability = "private"`): matches any of `"private account"`, `"login required"`, `"registered users"`, `"cookies"`, `"not available to you"`, `"sign in"`, `"authentication"`.
- **Deleted** (`availability = "deleted"`): matches any of `"video unavailable"`, `"not found"`, `"404"`, `"removed"`, `"deleted"`, `"broken"`, `"doesn't exist"`, `"page isn't available"`.
- **Transient failure**: anything else (timeouts, 429, connection reset) — retry up to `max_retries` with jitter; if still failing, leave `availability = "unknown"` so a future run retries it, and increment `summary.failed`.

#### Metadata Mapping on Success
- `author_handle`: `info.get("uploader_id") or info.get("uploader") or info.get("channel")`
- `caption`: `info.get("description") or info.get("title")`
- `duration_sec`: `float(info["duration"])` if numeric else `None`
- `availability = "available"`
- `video_path`: `str(output_path)` if `download_video` and `output_path.exists()` else existing path
- `raw_metadata_json`: JSON dump of selected safe fields (`id`, `uploader`, `uploader_id`, `description`, `duration`, `timestamp`, `view_count`, `like_count`, `comment_count`, `tags`, `extractor`).
- Apply `sleep_with_jitter(cfg.delay_min_sec, cfg.delay_max_sec)` between network requests (not after the final item).

Signature:
```python
def download_dm_reels(
    db: Database,
    config: AppConfig,
    limit: int | None = None,
    metadata_only: bool = False,
    force: bool = False,
    fetcher: YTDLPFetcher | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> DownloadSummary
```

### 5.3 `src/reelscope/collectors/feed_playwright.py`
**Purpose:** Mode A Feed capture — Playwright persistent Chromium session scrolling `https://www.instagram.com/reels/` while intercepting GraphQL / REST API JSON responses. *(Mode B screen-capture/OCR is deferred to v2.)*

#### Core Pure Extractor (independently unit-tested on fixture JSON!)
```python
@dataclass(slots=True)
class ExtractedFeedReel:
    reel_id: str
    url: str
    author_handle: str | None
    caption: str | None
    duration_sec: float | None
    ig_ai_label: bool | None
    video_download_url: str | None
    raw_item: dict[str, Any]

def extract_reels_from_payload(payload: Any) -> list[ExtractedFeedReel]: ...
```
Recursive extraction rules:
- Walk all nested dicts/lists in `payload`.
- Detect a Reel media dict when it contains a non-empty string `code` (or `shortcode`) AND at least one of (`video_versions`, `video_duration`, `media_type == 2`, `clips_metadata`).
- Extract:
  - `reel_id = media.get("code") or media.get("shortcode")`
  - `url = f"https://www.instagram.com/reel/{reel_id}/"`
  - `author_handle = (media.get("user") or {}).get("username") or (media.get("owner") or {}).get("username")`
  - `caption`: handle both dict shape `media.get("caption", {}).get("text")` and GraphQL `edge_media_to_caption.edges[0].node.text`.
  - `duration_sec`: `float(media["video_duration"])` if present.
  - `ig_ai_label`: inspect known Meta AI fields:
    - `gen_ai_detection_method.detection_method` (non-empty and not `"NONE"` / `"UNKNOWN"` → `True`)
    - `is_ai_generated` / `has_ai_info` boolean → `True` / `False`
    - `clips_metadata.content_appreciation_info` / `gen_ai_transparency_info` / `ai_info_label` truthy → `True`
    - Otherwise `None` (never fabricate `False` unless explicitly negative).
  - `video_download_url`: first valid `url` in `video_versions` (list of dicts) or `video_url` string.
- Deduplicate by `reel_id` within the payload.

#### Session Lifecycle (`capture_feed_reels`)
1. Generate `session_id = f"feed_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"`.
2. Open `raw_dump_path = config.paths.feed_sessions_dir / f"{session_id}.jsonl"`.
3. Insert initial `FeedSessionRecord(status="running", ...)` into `feed_sessions`.
4. Launch `playwright.sync_api.sync_playwright()` with `chromium.launch_persistent_context(user_data_dir=..., headless=...)`.
5. Attach `page.on("response", handler)`:
   - Filter responses where `response.status == 200`, content-type contains `json`, and URL matches `/graphql/query` or `/api/v1/clips/` or `/api/v1/feed/`.
   - Parse JSON defensively; append raw payload line to `raw_dump_path`; pass to `extract_reels_from_payload`; enqueue discovered `ExtractedFeedReel` items.
6. Navigate to `config.feed_capture.reels_url`. If redirected to `/accounts/login/`, update session status to `"failed"`, log clear instructions telling the user to log in once with `--no-headless` using `IG_USER_DATA_DIR`, and raise `RuntimeError`.
7. Loop until `captured >= limit` or `consecutive_duplicates >= max_consecutive_duplicates`:
   - Drain discovered queue:
     - If `db.reel_exists(item.reel_id)` and not `force`: if existing reel already has `source in ("feed", "both")`, increment `skipped_existing` and `consecutive_duplicates`; if existing reel has `source == "dm"`, upsert it so `source` upgrades to `"both"` and count it as captured!
     - Otherwise optionally download video from `item.video_download_url` to `data/media/videos/<reel_id>.mp4` via `page.request.get(...)` (resilient to failure — logs warning, keeps metadata).
     - Upsert `ReelRecord(..., source="feed", availability="available", ...)`.
     - Reset `consecutive_duplicates = 0`, increment `captured`, update `feed_sessions.captured_count`.
   - Advance feed via `page.keyboard.press("ArrowDown")` (with occasional wheel scroll fallback) and `sleep_with_jitter(scroll_delay_min_sec, scroll_delay_max_sec)`.
8. On `KeyboardInterrupt`: mark `feed_sessions.status = "interrupted"` cleanly and return partial `FeedCaptureSummary` (preserving all checkpointed records!).
9. On clean completion: mark `feed_sessions.status = "completed"`.

Signature:
```python
def capture_feed_reels(
    db: Database,
    config: AppConfig,
    limit: int | None = None,
    download_videos: bool | None = None,
    headless: bool | None = None,
    force: bool = False,
) -> FeedCaptureSummary
```

### 5.4 `src/reelscope/collectors/media_prep.py`
**Purpose:** Extract evenly spaced keyframes and 16 kHz mono `.wav` audio from downloaded `.mp4` files using `ffmpeg` / `ffprobe` subprocesses.

#### Dataclass & Injectable Runner
```python
@dataclass(slots=True)
class VideoProbeInfo:
    duration_sec: float | None
    width: int | None
    height: int | None
    has_audio: bool
    container_tags: dict[str, str]
```
Injectable `runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run` and `which_fn: Callable[[str], str | None] = shutil.which` so all tests run without requiring system `ffmpeg` installed.

#### Operations
1. `check_ffmpeg_available(which_fn=shutil.which) -> tuple[str, str]`:
   - Returns `(ffmpeg_path, ffprobe_path)` or raises `RuntimeError("ffmpeg and ffprobe must be installed and available in PATH.")`.
2. `probe_video(video_path: Path, ...) -> VideoProbeInfo`:
   - Runs `ffprobe -v quiet -print_format json -show_format -show_streams <video_path>`.
   - Parses duration, video stream width/height, `has_audio = any(s.get("codec_type") == "audio" for s in streams)`, and merges lowercase `format.tags` + stream `tags` into `container_tags`.
3. `compute_sample_timestamps(duration_sec: float, frame_count: int, edge_trim_ratio: float = 0.05) -> list[float]`:
   - Pure helper: for `duration_sec <= 0` returns `[0.0]`; for `frame_count == 1` returns `[duration_sec / 2.0]`; otherwise linearly spaces `frame_count` timestamps between `start = duration_sec * edge_trim_ratio` and `end = duration_sec * (1.0 - edge_trim_ratio)`.
4. `extract_keyframes(video_path: Path, output_dir: Path, duration_sec: float | None, frame_count: int, max_width: int, jpeg_quality: int, ...) -> list[Path]`:
   - Creates `output_dir`.
   - For each timestamp `idx, ts`, runs:
     `ffmpeg -y -ss <ts:.3f> -i <video_path> -frames:v 1 -vf scale='min(<max_width>,iw)':-2 -q:v <qscale> <output_dir>/f_{idx:02d}.jpg`
     (maps JPEG quality `1..100` to ffmpeg `-q:v` `2..31`).
   - Returns sorted list of created `.jpg` paths.
5. `extract_audio(video_path: Path, output_wav: Path, sample_rate: int = 16000, channels: int = 1, ...) -> Path | None`:
   - Runs `ffmpeg -y -i <video_path> -vn -acodec pcm_s16le -ar <sample_rate> -ac <channels> <output_wav>`.
   - Returns `output_wav` if created, else `None`.
6. `prepare_media_batch(db: Database, config: AppConfig, source: ReelSource | Literal["all"] = "all", limit: int | None = None, force: bool = False, ...) -> MediaPrepSummary`:
   - Queries `db.get_reels_needing_media_prep(...)`.
   - Probes each video, extracts keyframes & audio (skipping audio cleanly if `not probe.has_audio`), merges `container_tags` into `raw_metadata_json["container_tags"]`, updates `reels` row (`frames_dir`, `audio_path`, `duration_sec`, `raw_metadata_json`).

---

## 6. Multi-Signal AI Detection Engine (`src/reelscope/detectors/`)

### 6.1 `src/reelscope/detectors/base.py`
```python
class BaseDetector(ABC):
    name: str
    signal_source: SignalSource

    @abstractmethod
    def detect(self, reel: ReelRecord, artifacts: MediaArtifacts) -> DetectorSignal:
        """Analyze a Reel and its extracted media artifacts, returning a DetectorSignal."""
```
Helper function `load_media_artifacts(reel: ReelRecord) -> MediaArtifacts`:
- Resolves `video_path`, sorted `*.jpg` frames under `frames_dir`, `audio_path` (verifying `.exists()`), and extracts `container_tags` from `reel.raw_metadata_json` if present.

### 6.2 `src/reelscope/detectors/metadata_rules.py`
Class `MetadataRulesDetector(BaseDetector)`:
- `name = "metadata_rules"`, `signal_source = "metadata"`.
- Takes `rubric: AIRubricConfig`.
- Deterministic scoring:
  1. **Platform AI Flag:** If `reel.ig_ai_label is True`: `metadata_flag = True`, `score = 0.95`, `confidence = 0.95`, append `"Instagram platform AI Info label present"`.
  2. **C2PA / Container Tags:** Lowercase-join all values in `artifacts.container_tags`; check against `rubric.metadata_rules.c2pa_and_encoder_markers`. If matched: `metadata_flag = True`, `score = max(score, 0.90)`, `confidence = max(confidence, 0.90)`, append `"Container metadata matched AI marker: <markers>"`.
  3. **Caption Hashtags & Phrases:** Scan lowercased `reel.caption` for `rubric.metadata_rules.ai_hashtags` (word/hashtag boundary match) and `ai_caption_phrases`.
     - If `hits > 0`: `caption_score = min(0.85, 0.45 + 0.15 * hits)`, `score = max(score, caption_score)`, `confidence = max(confidence, min(0.80, 0.50 + 0.10 * hits))`, append `"Caption matched AI indicators: <hits>"`.
     - If `hits >= 2` or explicit phrase match (e.g. `"made with ai"`): set `flags["self_disclosed_ai"] = True`.
  4. **Author Handle Hints:** Scan lowercased `reel.author_handle` for `ai_handle_hints`; if matched, `score = max(score, 0.55)`, `confidence = max(confidence, 0.40)`, append `"Author handle contains AI hint: <hint>"`.
  5. **No positive hits:** `score = 0.10`, `confidence = 0.25`, `metadata_flag = False`, `predicted_label = None`, append `"No AI metadata flags or caption markers detected"`.
- Always returns `available = True` with `flags["metadata_flag"] = metadata_flag`.

### 6.3 `src/reelscope/detectors/vlm_detector.py`
Class `VLMDetector(BaseDetector)`:
- `name = "gemini_vlm"`, `signal_source = "visual"`.
- Decoupled client protocol so unit tests never touch network or `google-genai`:
  ```python
  class VLMClient(Protocol):
      def analyze_frames(
          self,
          system_prompt: str,
          user_prompt: str,
          frame_paths: tuple[Path, ...],
      ) -> dict[str, Any]: ...
  ```
- Concrete `GeminiVLMClient`:
  - Lazily imports `from google import genai` and `from google.genai import types`.
  - Reads `api_key` from `AppConfig.gemini_api_key` (raises `RuntimeError` if missing when actually invoked).
  - Loads each frame path as `types.Part.from_bytes(data=path.read_bytes(), mime_type="image/jpeg")`.
  - Calls `client.models.generate_content(model=..., contents=[*image_parts, user_prompt], config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=..., response_mime_type="application/json", response_schema=VLM_RESPONSE_SCHEMA))`.
  - Retries up to `vlm_max_retries` on transient HTTP/API errors with exponential backoff `base * (2 ** attempt)`.
- `VLMDetector.detect(reel, artifacts)`:
  - If `not artifacts.frame_paths`: returns `DetectorSignal(..., available=False, error="No keyframes available")`.
  - Builds user prompt from `rubric.vlm_prompt.user_template`.
  - Calls `client.analyze_frames(...)`.
  - Validates JSON fields (`label` in `VALID_AI_LABELS` else `"uncertain"`, clamps `ai_probability` and `confidence` to `[0.0, 1.0]`, reads `is_slideshow: bool`, `visual_artifacts: list[str]`, `reasoning: str`).
  - Returns `DetectorSignal(detector_name=self.name, signal_source="visual", available=True, score=ai_probability, predicted_label=label, confidence=confidence, flags={"is_slideshow": is_slideshow, "model": self.model_name}, evidence=[reasoning, *visual_artifacts])`.
  - On exception: logs warning and returns `DetectorSignal(..., available=False, error=str(exc))` — never crashes the batch.

### 6.4 `src/reelscope/detectors/audio_detector.py`
Class `AudioDetector(BaseDetector)`:
- `name = "audio_analyzer"`, `signal_source = "audio"`.
- Injectable transcriber protocol:
  ```python
  class AudioTranscriber(Protocol):
      def transcribe(self, audio_path: Path) -> str: ...
  ```
- Concrete `FasterWhisperTranscriber`:
  - Lazily imports `faster_whisper.WhisperModel`. If `ImportError`, returns `None` from factory and logs once at `INFO`: `"faster-whisper not installed (install optional extra 'audio' to enable transcription); falling back to acoustic heuristics."`
- **Stage A — Stdlib Acoustic Analysis (`analyze_wav_acoustics(audio_path: Path) -> dict[str, float]`):**
  - Uses stdlib `wave` + `array("h")` (PCM 16-bit).
  - Splits audio into 0.25 s windows; computes:
    - `duration_sec`
    - `rms_mean` (normalized `0.0..1.0`)
    - `rms_cv` (coefficient of variation of non-silent window RMS — very low variance on sustained speech can correlate with flat TTS compression)
    - `silence_ratio` (fraction of windows below `0.015` RMS)
    - `speech_like_ratio` (fraction of non-silent windows)
- **Stage B — Transcript & AI-Slop Script Heuristics (when transcriber available):**
  - Transcribes `.wav` to text; counts words (`word_count`), speaking rate (`words_per_sec = word_count / max(duration_sec, 1.0)`), phrase hits against `rubric.audio_rules.slop_script_phrases`, and bigram repetition ratio.
  - Scoring when `word_count >= min_words_for_transcript_scoring`:
    - Base score `0.20`
    - `+0.25` per matched slop phrase (capped at `+0.50`)
    - `+0.15` if `rms_cv < 0.28` and `silence_ratio < 0.12` (unusually compressed continuous narration typical of TTS voiceovers)
    - `+0.10` if `words_per_sec > 3.6` (rapid TikTok/Reels TTS cadence)
    - Clamp `score` to `[0.0, 1.0]`, `confidence = 0.65` if phrase hit else `0.40`.
    - `predicted_label = "ai_hybrid"` if `score >= 0.65` else `"human"` if `score <= 0.30` else `None`.
  - When transcriber unavailable or `word_count < min_words`:
    - Acoustic-only fallback: `score = 0.50` (neutral), `confidence = 0.15`, `predicted_label = None`, `flags["whisper_used"] = False`, `evidence = ["Acoustic analysis only (no speech transcript available)"]`.
- If `artifacts.audio_path is None`: returns `DetectorSignal(..., available=False, error="No audio track available")`.

### 6.5 `src/reelscope/detectors/ensemble.py`
Class `EnsembleClassifier`:
- Takes `config: EnsembleConfig`, `detector_version: str`.
- Method `fuse(self, reel: ReelRecord, signals: list[DetectorSignal]) -> AIDetectionResult`:

#### Exact Deterministic Fusion Algorithm
1. Group signals by `signal_source`: `visual`, `audio`, `metadata`.
2. Extract scalar convenience values:
   - `visual_score = visual.score if (visual and visual.available) else None`
   - `audio_score = audio.score if (audio and audio.available) else None`
   - `metadata_flag = bool(metadata and metadata.available and metadata.flags.get("metadata_flag", False))`
3. Collect usable signals: `usable = [s for s in signals if s.available and s.score is not None]`.
   - **No-signal guard:** If neither `visual` nor `audio` is usable AND not `metadata_flag` AND (metadata score is `<= 0.35`): return `final_label = "uncertain"`, `confidence = 0.0`, evidence `["Insufficient media/metadata signals for classification"]`.
4. Compute renormalized weights over `usable`:
   - Base weight map: `{"visual": w_v, "audio": w_a, "metadata": w_m}`.
   - Modulate each usable signal's effective weight by `eff_w_i = base_w_i * max(s.confidence, 0.10)`.
   - Normalize `norm_w_i = eff_w_i / sum(eff_w)`.
   - `fused_score = sum(norm_w_i * s.score for s in usable)`
   - `fused_conf = sum(norm_w_i * s.confidence for s in usable)`
5. **Platform Provenance Floor:**
   - If `metadata_flag` is `True`:
     - `fused_score = max(fused_score, config.metadata_floor_score)` (default `0.80`)
     - `fused_conf = max(fused_conf, 0.85)`
6. **Hybrid Speech+Real-Video Pattern Check:**
   - If `visual` is usable (`visual.score <= config.hybrid_visual_max`) AND `audio` is usable (`audio.score >= config.hybrid_audio_min` and `audio.confidence >= 0.55`):
     - `final_label = "ai_hybrid"`
     - `confidence = clamp((visual.confidence + audio.confidence) / 2.0)`
     - Append `"Real/low-AI visuals combined with high-AI audio/voiceover signal -> ai_hybrid"`.
7. **Unresolved High-Confidence Conflict Check** (when Step 6 didn't fire):
   - If `visual` and `audio` are both usable, both have `confidence >= 0.65`, `abs(visual.score - audio.score) >= config.conflict_delta`, and `not metadata_flag`:
     - `final_label = "uncertain"`
     - `confidence = clamp(min(fused_conf, 0.40))`
     - Append `"Strong conflict between visual and audio signals -> uncertain"`.
8. **Standard 5-Class Classification** (when Steps 6 & 7 didn't fire):
   - If `fused_conf < config.min_confidence`:
     - `final_label = "uncertain"`
   - Else if `fused_score >= config.ai_threshold`:
     - Subtype selection:
       1. If `visual` is usable and `visual.flags.get("is_slideshow") is True` or `visual.predicted_label == "ai_slideshow"`: `final_label = "ai_slideshow"`
       2. Else if `visual` is usable and `visual.predicted_label == "ai_hybrid"`: `final_label = "ai_hybrid"`
       3. Else if `visual` is usable and `visual.predicted_label == "ai_full_video"`: `final_label = "ai_full_video"`
       4. Else if `audio` is usable and `audio.predicted_label == "ai_hybrid"`: `final_label = "ai_hybrid"`
       5. Else: `final_label = "ai_full_video"`
   - Else if `fused_score <= config.human_threshold`:
     - `final_label = "human"`
   - Else (dead zone between `human_threshold` and `ai_threshold`):
     - `final_label = "uncertain"`
     - `confidence = clamp(min(fused_conf, 0.49))`
9. Serialize:
   - `signals_json`: JSON dict keyed by `signal.detector_name` containing `{signal_source, available, score, predicted_label, confidence, flags, error}`.
   - `evidence_json`: JSON list of aggregated evidence strings prefixed by `[<detector_name>]` plus ensemble rationale.
   - Return `AIDetectionResult(...)` with `assessed_at = utc_now_iso()`.

### 6.6 Batch Runner (`run_detection_pipeline` in `ensemble.py`)
```python
def run_detection_pipeline(
    db: Database,
    config: AppConfig,
    detectors: Sequence[BaseDetector] | None = None,
    source: ReelSource | Literal["all"] = "all",
    batch_size: int | None = None,
    force: bool = False,
) -> DetectionSummary
```
- Instantiates default detectors (`MetadataRulesDetector`, `VLMDetector`, `AudioDetector`) if `detectors` is `None`.
- Queries `db.get_reels_needing_detection(detector_version=config.rubric.detector_version, source=source, limit=batch_size, force=force)`.
- Runs all detectors per Reel, fuses via `EnsembleClassifier`, persists via `db.upsert_ai_assessment`, returns `DetectionSummary`.

---

## 7. Ground-Truth Labeling Utility (`scripts/label_sample.py`)

Interactive CLI script runnable via `uv run python scripts/label_sample.py`:

- **CLI flags:**
  - `--count N` (default `50`)
  - `--db PATH` (default from `configs/default.toml`)
  - `--csv PATH` (default `data/ground_truth/manual_labels.csv`)
  - `--detector-version STR` (optional; defaults to latest in DB)
  - `--strategy stratified|random` (default `stratified`)
  - `--seed INT` (default `42`)
- **Stratified Sampling Algorithm (`select_sample_reels` — pure & unit-testable!):**
  - Excludes reels already present in `ground_truth` table or CSV.
  - Groups remaining assessed (or available) reels by `(source, final_label or "unassessed")`.
  - Round-robin draws from shuffled buckets using `random.Random(seed)` until `count` reels are selected (ensures minority AI classes are sampled proportionally rather than swamped by `human`).
- **Interactive Loop:**
  - Displays: `reel_id`, `source`, `url`, `author_handle`, `caption` (truncated 160 chars), local `video_path` & `frames_dir` (so user can inspect locally without leaking model bias — do NOT display `final_label` before the user votes to prevent anchoring bias!).
  - Prompts: `[1] human  [2] ai_full_video  [3] ai_hybrid  [4] ai_slideshow  [5] uncertain  [s] skip  [q] quit`.
  - Optional one-line note prompt.
  - Immediately persists each label to both SQLite (`db.upsert_ground_truth`) and CSV (`reel_id,human_label,notes,labeled_at`, rewriting/appending atomically) so interrupting with `q` or `Ctrl+C` never loses progress.
- Also provide `--import-csv PATH` mode to load an externally edited `manual_labels.csv` into SQLite `ground_truth`.

---

## 8. Analytics Layer (`src/reelscope/analytics/`)

**Strict Rule:** Pure data transformations only. Every function accepts `db: Database` (and optional filters) and returns typed dataclasses containing scalars and `pandas.DataFrame`s. Zero plotting, zero file writing.

### 8.1 `src/reelscope/analytics/dm_stats.py`
Dataclass `DMAnalyticsResult`:
- `total_events: int`
- `unique_reels: int`
- `unique_threads: int`
- `date_min_utc: str | None`
- `date_max_utc: str | None`
- `sent_by_me_count: int`
- `received_count: int`
- `avg_reactions_per_event: float`
- `availability_counts: dict[str, int]` (`available`, `deleted`, `private`, `unknown`)
- `top_threads: pd.DataFrame` — columns: `["thread_id", "thread_name", "total_events", "sent_by_me", "received", "reciprocity_ratio", "avg_reactions"]`
  - `reciprocity_ratio = sent_by_me / total_events` (`0.5` = perfectly balanced)
- `hourly_weekday_matrix: pd.DataFrame` — index `[0..6]` (`Mon..Sun`), columns `[0..23]` (UTC or local configurable hour), integer event counts.
- `monthly_volume: pd.DataFrame` — columns: `["year_month", "total_events", "sent_by_me", "received", "unique_reels"]` sorted ascending.
- `top_creators: pd.DataFrame` — columns: `["author_handle", "dm_shares", "unique_reels", "avg_reactions"]` (excludes null handles).

Function: `compute_dm_analytics(db: Database, top_n_threads: int = 15, top_n_creators: int = 15) -> DMAnalyticsResult`.

### 8.2 `src/reelscope/analytics/ai_stats.py`
Dataclasses:
- `CalibrationMetrics`:
  - `sample_size: int`
  - `accuracy: float`
  - `macro_f1: float`
  - `cohens_kappa: float`
  - `binary_precision: float` (AI-positive `{ai_full_video, ai_hybrid, ai_slideshow}` vs `human`, excluding `uncertain` ground truth)
  - `binary_recall: float`
  - `binary_f1: float`
  - `specificity: float` (true negative rate on `human`)
  - `rogan_gladen_adjusted_prevalence: float | None` — computed as `(apparent_rate + specificity - 1) / (sensitivity + specificity - 1)` clamped to `[0.0, 1.0]` when `sensitivity + specificity > 1.05`, else `None`.
  - `per_class_metrics: pd.DataFrame` — columns: `["label", "support", "precision", "recall", "f1"]`
  - `confusion_matrix: pd.DataFrame` — 5×5 matrix indexed by true label, columns by predicted label.
- `AIAnalyticsResult`:
  - `detector_version: str | None`
  - `total_assessed: int`
  - `overall_ai_share: float` (AI-positive / total assessed)
  - `overall_ai_share_excluding_uncertain: float | None`
  - `label_distribution: pd.DataFrame` — columns: `["final_label", "count", "pct", "mean_confidence"]`
  - `by_source_distribution: pd.DataFrame` — columns: `["source", "final_label", "count", "pct_within_source"]`
  - `confidence_by_label: pd.DataFrame` — columns: `["final_label", "confidence", "source"]` (raw rows for distribution plots)
  - `signal_coverage: dict[str, float]` (`visual_pct`, `audio_pct`, `metadata_flag_pct`)
  - `calibration: CalibrationMetrics | None` (populated whenever `ground_truth` overlaps assessed reels).

Function: `compute_ai_analytics(db: Database, detector_version: str | None = None) -> AIAnalyticsResult`.

### 8.3 `src/reelscope/analytics/comparison.py`
Dataclass `FeedVsDMComparison`:
- `feed_assessed_count: int`
- `dm_assessed_count: int`
- `overlap_reel_count: int` (reels with `source == "both"`)
- `feed_ai_count: int`
- `dm_ai_count: int`
- `feed_ai_rate: float | None`
- `dm_ai_rate: float | None`
- `feed_ci_95: tuple[float, float] | None` (Wilson score interval)
- `dm_ci_95: tuple[float, float] | None` (Wilson score interval)
- `rate_delta_feed_minus_dm: float | None`
- `z_statistic: float | None`
- `p_value: float | None` (two-sided two-proportion z-test via `math.erfc(abs(z) / math.sqrt(2.0))`, zero `scipy` dependency)
- `statistically_significant_05: bool | None`
- `category_comparison: pd.DataFrame` — columns: `["final_label", "feed_count", "feed_pct", "dm_count", "dm_pct", "delta_pct"]`
- `duration_summary: pd.DataFrame` — columns: `["source", "is_ai", "count", "mean_sec", "median_sec"]`
- `shared_creators: pd.DataFrame` — columns: `["author_handle", "feed_reels", "dm_reels"]`

Pure math helpers (unit-tested directly):
- `wilson_confidence_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float] | None`
- `two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float | None, float | None]`

Note on `source == "both"`: for Feed vs. DM comparisons, a Reel with `source == "both"` belongs to **both** the Feed cohort (`source IN ('feed', 'both')`) AND the DM cohort (`source IN ('dm', 'both')`), and is also explicitly reported in `overlap_reel_count`.

Function: `compute_feed_vs_dm_comparison(db: Database, detector_version: str | None = None) -> FeedVsDMComparison`.

---

## 9. Reporting & Visualization Layer (`src/reelscope/reporting/`)

### 9.1 `src/reelscope/reporting/charts.py`
- Always set `matplotlib.use("Agg")` before importing `pyplot` so headless CI/macOS/Linux runs never open GUI windows.
- Consistent publication palette (`human`: `#2A9D8F`, `ai_full_video`: `#E76F51`, `ai_hybrid`: `#F4A261`, `ai_slideshow`: `#9B5DE5`, `uncertain`: `#8D99AE`).
- Dataclass `ChartArtifact(chart_id: str, title: str, png_path: Path, svg_path: Path, caption: str)`.
- Function `generate_all_charts(dm_stats: DMAnalyticsResult, ai_stats: AIAnalyticsResult, comparison: FeedVsDMComparison, figures_dir: Path, dpi: int = 300, style: str = "whitegrid") -> list[ChartArtifact]`:
  Generates each chart as `<figures_dir>/<chart_id>.png` (300 DPI) and `<figures_dir>/<chart_id>.svg`, skipping gracefully (with `INFO` log) if its input DataFrame/count is empty:

| `chart_id` | Chart Type | Condition to Generate |
| :--- | :--- | :--- |
| `dm_activity_heatmap` | 7×24 Seaborn heatmap (Mon–Sun × 00–23h) | `dm_stats.total_events > 0` |
| `dm_monthly_volume` | Line/area chart (total, sent, received over time) | `len(dm_stats.monthly_volume) > 0` |
| `dm_top_threads_reciprocity` | Horizontal stacked bar chart (sent vs received) | `len(dm_stats.top_threads) > 0` |
| `ai_class_distribution` | Grouped bar chart of 5 AI classes across sources | `ai_stats.total_assessed > 0` |
| `ai_confidence_distribution` | Box/strip or stacked histogram of confidence by label | `len(ai_stats.confidence_by_label) > 0` |
| `feed_vs_dm_ai_share` | Comparative bar chart with 95% Wilson CI error bars + p-value annotation | `comparison.feed_assessed_count > 0 or comparison.dm_assessed_count > 0` |
| `calibration_confusion_matrix` | Annotated 5×5 heatmap of Ground Truth vs Predicted | `ai_stats.calibration is not None and ai_stats.calibration.sample_size > 0` |

- Always call `plt.close(fig)` in a `finally` block to prevent memory leaks.

### 9.2 `src/reelscope/reporting/builder.py` & Templates
- Dataclass `ReportContext`:
  - `generated_at: str`
  - `detector_version: str`
  - `pipeline_status: dict[str, Any]`
  - `dm_stats: DMAnalyticsResult`
  - `ai_stats: AIAnalyticsResult`
  - `comparison: FeedVsDMComparison`
  - `charts: dict[str, ChartArtifact]` (keyed by `chart_id`)
  - `relative_figures_prefix: str` (computed via `os.path.relpath(figures_dir, output_path.parent)`)
- Templates in `src/reelscope/reporting/templates/`:
  - `report.md.j2`: Clean GitHub-Flavored Markdown with executive summary bullets, KPI tables, embedded relative PNG chart links, statistical comparison, calibration table (with explicit caveat if ground truth has not been labeled yet), and reproducibility footer.
  - `report.html.j2`: Self-contained styled HTML5 report (inline clean CSS, responsive layout, KPI summary cards, styled tables, embedded relative `<img src="...">` pointing to SVG/PNG charts, dark-text/light-card academic report aesthetic).
- Function:
  ```python
  def build_report(
      db: Database,
      config: AppConfig,
      output_path: Path,
      report_format: Literal["md", "html", "both"] = "both",
      figures_dir: Path | None = None,
      detector_version: str | None = None,
  ) -> list[Path]
  ```
  - When `report_format == "both"`: writes `<stem>.md` AND `<stem>.html` (e.g., `reports/final_report.md` and `reports/final_report.html`).
  - Returns list of generated report file paths.

---

## 10. Thin CLI Orchestration (`src/reelscope/cli.py`)

Uses stdlib `argparse` exclusively. Entrypoint: `def main(argv: Sequence[str] | None = None) -> int`.

### Subcommand Contract
Global optional flags available before or on every subcommand:
- `--config PATH` (default `configs/default.toml`)
- `--db PATH` (overrides `config.paths.db_path`)
- `--log-level DEBUG|INFO|WARNING|ERROR`

| Subcommand | Flags & Defaults | Action |
| :--- | :--- | :--- |
| `init-db` | *(global flags only)* | Initializes SQLite schema idempotently and logs DB path. |
| `ingest-dm` | `--export-dir PATH` (default from config), `--my-username STR` (optional display name) | Runs `ingest_dm_export`, prints summary. |
| `fetch-dm-media` | `--limit INT`, `--metadata-only` (flag), `--force` (flag) | Runs `download_dm_reels`, prints summary. |
| `capture-feed` | `--limit INT` (default from config), `--download-video` / `--no-download-video` (`BooleanOptionalAction`), `--headless` / `--no-headless`, `--force` | Runs `capture_feed_reels`, prints summary. |
| `prep-media` | `--limit INT`, `--source dm\|feed\|all` (default `all`), `--force` | Runs `prepare_media_batch`, prints summary. |
| `detect` | `--batch-size INT` (default from config), `--source dm\|feed\|all` (default `all`), `--skip-prep` (flag), `--force` | Unless `--skip-prep`, runs `prepare_media_batch` first for pending downloaded videos, then runs `run_detection_pipeline`, prints summary. |
| `report` | `--output PATH` (default `reports/final_report.md`), `--format md\|html\|both` (default `both`), `--figures-dir PATH` (default `reports/figures`), `--detector-version STR` | Runs `build_report`, prints generated report paths. |
| `status` | *(global flags only)* | Queries `db.get_pipeline_status()` and prints a formatted summary table of counts across all tables. |

- Exit codes: `0` on success, `1` on expected runtime/config error (logged cleanly without ugly tracebacks unless `DEBUG`), `2` on invalid CLI arguments.

---

## 11. Detailed Milestone Breakdown & Test Matrix

### Milestone M0 — Project Scaffolding, Config, Models & Utils
- **Create:**
  - `pyproject.toml`, `.env.example`
  - `configs/default.toml`, `configs/ai_rubric.yaml`
  - `src/reelscope/__init__.py`, `src/reelscope/models.py`, `src/reelscope/utils.py`, `src/reelscope/config.py`
  - `tests/__init__.py`, `tests/test_models_utils.py`
- **Remove stale `.gitkeep` files** in directories once real files are added there.
- **Tests (`tests/test_models_utils.py`):**
  - `fix_ig_encoding`: repairs Polish (`"Å\u0081ukasz"` → `"Łukasz"`, `"Å¼Ã³Å\u0082Ä\u0087"` → `"żółć"`), emojis (`"\u00f0\u009f\u0094\u00a5"` → `"🔥"`), leaves already-valid UTF-8 unchanged, handles ASCII cleanly.
  - `canonicalize_reel_url`: `/reel/ABC12345/`, `/reels/ABC12345/?igsh=xyz`, `/p/ABC12345/?utm_source=ig`, `/someuser/reel/ABC12345/`, `m.instagram.com`, `instagr.am`, rejects non-IG URLs and `/stories/` URLs.
  - `deterministic_dm_event_id`: stable across repeated calls, distinct when any input changes.
  - `load_config`: loads `configs/default.toml` + `configs/ai_rubric.yaml`, verifies env var overrides (`monkeypatch.setenv`), verifies all 5 taxonomy keys present.

### Milestone M1 — SQLite Storage & Resumability Layer
- **Create:**
  - `src/reelscope/storage/__init__.py`, `src/reelscope/storage/schema.sql`, `src/reelscope/storage/db.py`
  - `tests/test_storage.py`
- **Tests (`tests/test_storage.py`):**
  - Schema initialization is idempotent (calling `init_schema()` twice succeeds).
  - `upsert_reel`: re-upserting same `reel_id` with `source="dm"` then `source="feed"` promotes `source` to `"both"`, preserves non-null fields (`COALESCE`), and keeps original `captured_at`.
  - `insert_dm_event`: inserting duplicate `event_id` returns `False` and does not duplicate rows.
  - `upsert_ai_assessment`: same `(reel_id, detector_version)` updates in place; different `detector_version` keeps both rows cleanly.
  - Resumability queries (`get_reels_needing_download`, `get_reels_needing_media_prep`, `get_reels_needing_detection`) respect `force=False` vs `force=True` and exclude `deleted`/`private` reels from detection.
  - `get_pipeline_status()` returns accurate counts.

### Milestone M2 — DM Export Parser & Media Downloader
- **Create:**
  - `src/reelscope/collectors/__init__.py`, `src/reelscope/collectors/dm_export.py`, `src/reelscope/collectors/dm_downloader.py`
  - Anonymized fixtures:
    - `tests/fixtures/ig_export_sample/messages/inbox/friend_alpha_101/message_1.json` (contains mojibake Polish name `"Å\u0081ukasz Testowy"`, mojibake emoji reactions, `share.link` `/reel/...`, embedded URL in `content`, non-reel message, malformed extra keys)
    - `tests/fixtures/ig_export_sample/messages/inbox/friend_beta_202/message_1.json` (overlapping shared Reel shortcode + second thread for `is_from_me` inference test)
  - `tests/test_dm_export.py`, `tests/test_dm_downloader.py`
- **Tests:**
  - `test_dm_export.py`: verifies mojibake repair on thread title, sender, caption, and emoji reactions; URL canonicalization; `is_from_me` via explicit username AND inferred heuristic; idempotency (running `ingest_dm_export` twice yields `dm_events_inserted == 0` on second run); missing/malformed JSON keys log warnings without crashing.
  - `test_dm_downloader.py`: mocks `YTDLPFetcher` & `sleep_fn`; tests successful download updating metadata & `video_path`, `deleted` error classification, `private` error classification, transient retry behavior, and resumability (skips already-downloaded/deleted/private unless `force=True`).

### Milestone M3 — Feed Playwright Capture & FFmpeg Media Prep
- **Create:**
  - `src/reelscope/collectors/feed_playwright.py`, `src/reelscope/collectors/media_prep.py`
  - Anonymized fixture: `tests/fixtures/feed_graphql_sample.json` (contains 3 fictional Reels: one normal human Reel, one with `gen_ai_detection_method` AI label, one duplicate shortcode matching DM fixture to test `dm -> both` promotion)
  - `tests/test_feed_playwright.py`, `tests/test_media_prep.py`
- **Tests:**
  - `test_feed_playwright.py`: tests `extract_reels_from_payload` on GraphQL and v1 clips JSON structures, `ig_ai_label` extraction, deduplication, and `dm -> both` promotion when persisting extracted feed reels into SQLite (no live Playwright browser launched).
  - `test_media_prep.py`: mocks `subprocess.run` and `shutil.which`; tests `probe_video` parsing JSON with/without audio stream and container tags; tests `compute_sample_timestamps` edge cases (`duration=0`, `frame_count=1`, `frame_count=6`); tests `prepare_media_batch` updating DB `frames_dir`, `audio_path`, and skipping audio cleanly for silent clips; tests clear error when `ffmpeg` missing.

### Milestone M4 — Multi-Signal AI Detection Engine
- **Create:**
  - `src/reelscope/detectors/__init__.py`
  - `src/reelscope/detectors/base.py`, `metadata_rules.py`, `vlm_detector.py`, `audio_detector.py`, `ensemble.py`
  - `tests/test_detectors.py`, `tests/test_ensemble.py`
- **Tests:**
  - `test_detectors.py`:
    - `MetadataRulesDetector`: tests `ig_ai_label=True`, C2PA container tag hit, caption hashtag/phrase hits, clean human caption.
    - `VLMDetector`: mocks `VLMClient`; tests valid JSON parsing, missing keyframes returning `available=False`, invalid label clamping to `"uncertain"`, API error returning `available=False` without crashing.
    - `AudioDetector`: generates a tiny temporary PCM16 `.wav` using stdlib `wave`; tests acoustic-only fallback when Whisper is disabled/unavailable AND tests mocked `AudioTranscriber` detecting AI-slop phrases vs natural speech.
  - `test_ensemble.py`: tests all 5 output classes (`human`, `ai_full_video`, `ai_hybrid`, `ai_slideshow`, `uncertain`), platform `ig_ai_label` floor override, real-video + AI-voiceover `ai_hybrid` rule, strong visual-vs-audio conflict → `uncertain`, zero-signal → `uncertain`, `detector_version` storage via `run_detection_pipeline`.

### Milestone M5 — Ground-Truth Labeling & Analytics Layer
- **Create:**
  - `scripts/label_sample.py`
  - `src/reelscope/analytics/__init__.py`, `dm_stats.py`, `ai_stats.py`, `comparison.py`
  - `tests/test_analytics.py`
- **Tests (`tests/test_analytics.py`):**
  - Seeds an in-memory/tmp SQLite DB with realistic anonymized DM events, Feed reels, `both` overlap reels, AI assessments across all 5 classes, and ground-truth labels.
  - Verifies `compute_dm_analytics` (reciprocity ratio, 7×24 matrix totals, monthly counts, availability counts, top creators).
  - Verifies `compute_ai_analytics` (overall & per-source shares, confusion matrix, precision/recall/F1, Cohen's kappa, Rogan-Gladen adjusted prevalence).
  - Verifies `compute_feed_vs_dm_comparison` (`wilson_confidence_interval`, `two_proportion_z_test` p-value bounds, overlap count, empty-cohort graceful handling).
  - Verifies `scripts/label_sample.py`'s `select_sample_reels` stratification, exclusion of already-labeled reels, and `--import-csv` round-trip.

### Milestone M6 — Reporting & Visualization Layer
- **Create:**
  - `src/reelscope/reporting/__init__.py`, `charts.py`, `builder.py`
  - `src/reelscope/reporting/templates/report.md.j2`, `src/reelscope/reporting/templates/report.html.j2`
  - `tests/test_reporting.py`
- **Tests (`tests/test_reporting.py`):**
  - Runs `generate_all_charts` into `tmp_path` and verifies all 7 `.png` and `.svg` files are created and non-empty when full data exists, and gracefully skipped when DM or ground-truth data is empty.
  - Runs `build_report(..., report_format="both")` and verifies both `.md` and `.html` files exist, contain key metrics, detector version, relative chart paths, and valid HTML structure.

### Milestone M7 — CLI Orchestration & End-to-End Offline Integration
- **Create:**
  - `src/reelscope/cli.py`
  - `tests/test_cli_e2e.py`
- **Tests (`tests/test_cli_e2e.py`):**
  - Runs CLI `main([...])` through a complete offline pipeline on `tmp_path`:
    1. `init-db`
    2. `ingest-dm` (using anonymized fixture)
    3. Seed mock feed reels + mocked `detect` (monkeypatching `VLMDetector` client to deterministic mock)
    4. `status` (verifies exit code `0` and stdout output)
    5. `report --format both` (verifies generated `.md`, `.html`, and charts in `tmp_path`)
- **Final Release Verification Gate:**
  ```bash
  uv run ruff check src tests scripts
  uv run ruff format --check src tests scripts
  uv run pytest -v
  ```
  All checks must pass with zero warnings/errors and zero untracked files under `data/`.
