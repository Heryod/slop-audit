"""Core domain dataclasses and type aliases for ReelScope.

Pure domain models only: no database, filesystem, or network I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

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
AI_POSITIVE_LABELS: frozenset[AILabel] = frozenset({"ai_full_video", "ai_hybrid", "ai_slideshow"})


@dataclass(slots=True)
class ReelRecord:
    """Canonical representation of an Instagram Reel across DM and Feed sources."""

    reel_id: str
    url: str
    source: ReelSource
    author_handle: str | None = None
    caption: str | None = None
    duration_sec: float | None = None
    ig_ai_label: bool | None = None
    availability: ReelAvailability = "unknown"
    video_path: str | None = None
    frames_dir: str | None = None
    audio_path: str | None = None
    raw_metadata_json: str | None = None
    captured_at: str | None = None
    updated_at: str | None = None


@dataclass(slots=True)
class DMShareEvent:
    """Single occurrence of a Reel shared inside an Instagram DM thread."""

    event_id: str
    reel_id: str
    thread_id: str
    thread_name: str
    sender: str
    timestamp_ms: int
    reaction_count: int = 0
    reactions_json: str = "[]"
    is_from_me: bool = False


@dataclass(slots=True)
class MediaArtifacts:
    """Resolved local media paths and container metadata for AI detection."""

    reel_id: str
    video_path: Path | None = None
    frame_paths: tuple[Path, ...] = ()
    audio_path: Path | None = None
    container_tags: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class DetectorSignal:
    """Standardized output returned by every BaseDetector implementation."""

    detector_name: str
    signal_source: SignalSource
    available: bool
    score: float | None = None
    predicted_label: AILabel | None = None
    confidence: float = 0.0
    flags: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass(slots=True)
class AIDetectionResult:
    """Fused multi-signal AI assessment stored in SQLite."""

    reel_id: str
    detector_version: str
    final_label: AILabel
    confidence: float
    visual_score: float | None = None
    audio_score: float | None = None
    metadata_flag: bool = False
    signals_json: str = "{}"
    evidence_json: str = "[]"
    assessed_at: str = ""


@dataclass(slots=True)
class GroundTruthLabel:
    """Manual human validation label used to calibrate automated detectors."""

    reel_id: str
    human_label: AILabel
    notes: str = ""
    labeled_at: str = ""


@dataclass(slots=True)
class FeedSessionRecord:
    """Checkpoint record for a Playwright feed capture session."""

    session_id: str
    started_at: str
    finished_at: str | None = None
    target_limit: int = 0
    captured_count: int = 0
    status: FeedSessionStatus = "running"
    raw_dump_path: str | None = None


@dataclass(slots=True)
class DMIngestSummary:
    """Execution summary for DM JSON export ingestion."""

    files_scanned: int = 0
    threads_processed: int = 0
    messages_scanned: int = 0
    dm_events_inserted: int = 0
    unique_reels_upserted: int = 0
    warnings: int = 0


@dataclass(slots=True)
class DownloadSummary:
    """Execution summary for yt-dlp DM media/metadata fetching."""

    attempted: int = 0
    downloaded: int = 0
    skipped: int = 0
    deleted: int = 0
    private: int = 0
    failed: int = 0


@dataclass(slots=True)
class FeedCaptureSummary:
    """Execution summary for Playwright feed capture."""

    session_id: str
    captured: int = 0
    skipped_existing: int = 0
    videos_downloaded: int = 0
    status: FeedSessionStatus = "completed"
    raw_dump_path: str | None = None


@dataclass(slots=True)
class MediaPrepSummary:
    """Execution summary for FFmpeg keyframe/audio extraction."""

    attempted: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0


@dataclass(slots=True)
class DetectionSummary:
    """Execution summary for multi-signal AI detection batch."""

    detector_version: str
    attempted: int = 0
    assessed: int = 0
    skipped: int = 0
    failed: int = 0
    label_counts: dict[str, int] = field(default_factory=dict)
