"""Configuration, AI rubric, and environment variable loading."""

from __future__ import annotations

import logging
import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from reelscope.models import VALID_AI_LABELS

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("configs/default.toml")
DEFAULT_RUBRIC_PATH = Path("configs/ai_rubric.yaml")


@dataclass(slots=True)
class PathsConfig:
    data_dir: Path = Path("data")
    db_path: Path = Path("data/reelscope.db")
    ig_export_dir: Path = Path("data/raw/ig_export")
    feed_sessions_dir: Path = Path("data/raw/feed_sessions")
    videos_dir: Path = Path("data/media/videos")
    frames_dir: Path = Path("data/media/frames")
    audio_dir: Path = Path("data/media/audio")
    ground_truth_csv: Path = Path("data/ground_truth/manual_labels.csv")
    reports_dir: Path = Path("reports")
    figures_dir: Path = Path("reports/figures")
    rubric_path: Path = DEFAULT_RUBRIC_PATH


@dataclass(slots=True)
class DMDownloaderConfig:
    delay_min_sec: float = 2.0
    delay_max_sec: float = 6.0
    max_retries: int = 2
    socket_timeout_sec: int = 20
    max_video_height: int = 720


@dataclass(slots=True)
class FeedCaptureConfig:
    reels_url: str = "https://www.instagram.com/reels/"
    default_limit: int = 100
    scroll_delay_min_sec: float = 3.0
    scroll_delay_max_sec: float = 12.0
    max_consecutive_duplicates: int = 15
    download_videos: bool = True
    headless: bool = False
    page_timeout_ms: int = 30000


@dataclass(slots=True)
class MediaPrepConfig:
    frame_count: int = 6
    frame_max_width: int = 768
    frame_jpeg_quality: int = 85
    edge_trim_ratio: float = 0.05
    audio_sample_rate: int = 16000
    audio_channels: int = 1


@dataclass(slots=True)
class DetectionConfig:
    vlm_model: str = "gemini-2.5-flash"
    vlm_temperature: float = 0.1
    vlm_max_retries: int = 3
    vlm_retry_base_sec: float = 2.0
    vlm_timeout_sec: float = 45.0
    whisper_enabled: bool = True
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    default_batch_size: int = 50


@dataclass(slots=True)
class EnsembleConfig:
    weight_visual: float = 0.55
    weight_audio: float = 0.25
    weight_metadata: float = 0.20
    ai_threshold: float = 0.60
    human_threshold: float = 0.35
    min_confidence: float = 0.45
    conflict_delta: float = 0.55
    metadata_floor_score: float = 0.80
    hybrid_visual_max: float = 0.38
    hybrid_audio_min: float = 0.70


@dataclass(slots=True)
class ReportingConfig:
    chart_dpi: int = 300
    chart_style: str = "whitegrid"
    top_n_threads: int = 15
    top_n_creators: int = 15
    default_format: str = "both"


@dataclass(slots=True)
class MetadataRulesRubric:
    ai_hashtags: tuple[str, ...] = ()
    ai_caption_phrases: tuple[str, ...] = ()
    c2pa_and_encoder_markers: tuple[str, ...] = ()
    ai_handle_hints: tuple[str, ...] = ()


@dataclass(slots=True)
class AudioRulesRubric:
    slop_script_phrases: tuple[str, ...] = ()
    min_words_for_transcript_scoring: int = 8


@dataclass(slots=True)
class VLMPromptRubric:
    system: str = ""
    user_template: str = ""


@dataclass(slots=True)
class AIRubricConfig:
    detector_version: str = "v1.0.0"
    taxonomy: dict[str, str] = field(default_factory=dict)
    metadata_rules: MetadataRulesRubric = field(default_factory=MetadataRulesRubric)
    audio_rules: AudioRulesRubric = field(default_factory=AudioRulesRubric)
    vlm_prompt: VLMPromptRubric = field(default_factory=VLMPromptRubric)


@dataclass(slots=True)
class AppConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    dm_downloader: DMDownloaderConfig = field(default_factory=DMDownloaderConfig)
    feed_capture: FeedCaptureConfig = field(default_factory=FeedCaptureConfig)
    media_prep: MediaPrepConfig = field(default_factory=MediaPrepConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    rubric: AIRubricConfig = field(default_factory=AIRubricConfig)
    gemini_api_key: str | None = None
    ig_display_name: str | None = None
    ig_user_data_dir: Path = Path("data/raw/playwright_profile")
    log_level: str = "INFO"


def load_rubric(rubric_path: Path) -> AIRubricConfig:
    """Load and validate the YAML AI classification rubric."""
    if not rubric_path.exists():
        raise FileNotFoundError(f"AI rubric file not found: {rubric_path}")

    raw: Any = yaml.safe_load(rubric_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"AI rubric must be a YAML mapping: {rubric_path}")

    detector_version = str(raw.get("detector_version") or "").strip()
    if not detector_version:
        raise ValueError("AI rubric is missing non-empty 'detector_version'.")

    raw_taxonomy = raw.get("taxonomy")
    if not isinstance(raw_taxonomy, dict):
        raise ValueError("AI rubric is missing 'taxonomy' mapping.")

    taxonomy: dict[str, str] = {}
    for label in VALID_AI_LABELS:
        entry = raw_taxonomy.get(label)
        if not isinstance(entry, dict) or not entry.get("description"):
            raise ValueError(f"AI rubric taxonomy missing description for '{label}'.")
        taxonomy[label] = str(entry["description"])

    meta = raw.get("metadata_rules") or {}
    audio = raw.get("audio_rules") or {}
    vlm = raw.get("vlm_prompt") or {}

    return AIRubricConfig(
        detector_version=detector_version,
        taxonomy=taxonomy,
        metadata_rules=MetadataRulesRubric(
            ai_hashtags=tuple(str(x).lower() for x in meta.get("ai_hashtags", [])),
            ai_caption_phrases=tuple(str(x).lower() for x in meta.get("ai_caption_phrases", [])),
            c2pa_and_encoder_markers=tuple(
                str(x).lower() for x in meta.get("c2pa_and_encoder_markers", [])
            ),
            ai_handle_hints=tuple(str(x).lower() for x in meta.get("ai_handle_hints", [])),
        ),
        audio_rules=AudioRulesRubric(
            slop_script_phrases=tuple(str(x).lower() for x in audio.get("slop_script_phrases", [])),
            min_words_for_transcript_scoring=int(audio.get("min_words_for_transcript_scoring", 8)),
        ),
        vlm_prompt=VLMPromptRubric(
            system=str(vlm.get("system", "")),
            user_template=str(vlm.get("user_template", "")),
        ),
    )


def load_config(
    config_path: Path | None = None,
    rubric_path: Path | None = None,
    load_env: bool = True,
) -> AppConfig:
    """Load AppConfig from default.toml, ai_rubric.yaml, and environment overrides."""
    if load_env:
        load_dotenv()

    env_config_path = os.getenv("REELSCOPE_CONFIG_PATH")
    resolved_config_path = (
        Path(config_path)
        if config_path is not None
        else Path(env_config_path)
        if env_config_path
        else DEFAULT_CONFIG_PATH
    )

    toml_data: dict[str, Any] = {}
    if resolved_config_path.exists():
        with resolved_config_path.open("rb") as fh:
            toml_data = tomllib.load(fh)
    elif config_path is not None:
        raise FileNotFoundError(f"Config file not found: {resolved_config_path}")

    paths_raw = toml_data.get("paths", {})
    data_dir = Path(os.getenv("REELSCOPE_DATA_DIR") or paths_raw.get("data_dir", "data"))
    db_path = Path(
        os.getenv("REELSCOPE_DB_PATH") or paths_raw.get("db_path", str(data_dir / "reelscope.db"))
    )

    env_rubric_path = os.getenv("REELSCOPE_RUBRIC_PATH")
    resolved_rubric_path = (
        Path(rubric_path)
        if rubric_path is not None
        else Path(env_rubric_path)
        if env_rubric_path
        else Path(paths_raw.get("rubric_path", str(DEFAULT_RUBRIC_PATH)))
    )

    paths_cfg = PathsConfig(
        data_dir=data_dir,
        db_path=db_path,
        ig_export_dir=Path(paths_raw.get("ig_export_dir", str(data_dir / "raw/ig_export"))),
        feed_sessions_dir=Path(
            paths_raw.get("feed_sessions_dir", str(data_dir / "raw/feed_sessions"))
        ),
        videos_dir=Path(paths_raw.get("videos_dir", str(data_dir / "media/videos"))),
        frames_dir=Path(paths_raw.get("frames_dir", str(data_dir / "media/frames"))),
        audio_dir=Path(paths_raw.get("audio_dir", str(data_dir / "media/audio"))),
        ground_truth_csv=Path(
            paths_raw.get("ground_truth_csv", str(data_dir / "ground_truth/manual_labels.csv"))
        ),
        reports_dir=Path(paths_raw.get("reports_dir", "reports")),
        figures_dir=Path(paths_raw.get("figures_dir", "reports/figures")),
        rubric_path=resolved_rubric_path,
    )

    dl_raw = toml_data.get("dm_downloader", {})
    fc_raw = toml_data.get("feed_capture", {})
    mp_raw = toml_data.get("media_prep", {})
    det_raw = toml_data.get("detection", {})
    ens_raw = toml_data.get("ensemble", {})
    rep_raw = toml_data.get("reporting", {})

    rubric = load_rubric(resolved_rubric_path)

    ig_display = os.getenv("IG_DISPLAY_NAME")
    ig_user_data = Path(os.getenv("IG_USER_DATA_DIR") or str(data_dir / "raw/playwright_profile"))
    log_level = (os.getenv("REELSCOPE_LOG_LEVEL") or "INFO").upper()

    return AppConfig(
        paths=paths_cfg,
        dm_downloader=DMDownloaderConfig(**dl_raw),
        feed_capture=FeedCaptureConfig(**fc_raw),
        media_prep=MediaPrepConfig(**mp_raw),
        detection=DetectionConfig(**det_raw),
        ensemble=EnsembleConfig(**ens_raw),
        reporting=ReportingConfig(**rep_raw),
        rubric=rubric,
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        ig_display_name=ig_display.strip() if ig_display and ig_display.strip() else None,
        ig_user_data_dir=ig_user_data,
        log_level=log_level,
    )


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging cleanly to stderr."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
        force=True,
    )
