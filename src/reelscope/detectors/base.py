"""BaseDetector interface and MediaArtifacts loader."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path

from reelscope.models import DetectorSignal, MediaArtifacts, ReelRecord, SignalSource

logger = logging.getLogger(__name__)


class BaseDetector(ABC):
    """Abstract base class for every ReelScope AI detection signal."""

    name: str
    signal_source: SignalSource

    @abstractmethod
    def detect(self, reel: ReelRecord, artifacts: MediaArtifacts) -> DetectorSignal:
        """Analyze a Reel and its extracted media artifacts, returning a DetectorSignal."""


def load_media_artifacts(reel: ReelRecord) -> MediaArtifacts:
    """Resolve local media files and container metadata tags for a ReelRecord."""
    video_path: Path | None = None
    if reel.video_path:
        candidate = Path(reel.video_path)
        if candidate.exists():
            video_path = candidate

    frame_paths: tuple[Path, ...] = ()
    if reel.frames_dir:
        fdir = Path(reel.frames_dir)
        if fdir.is_dir():
            frame_paths = tuple(sorted(p for p in fdir.glob("*.jpg") if p.is_file()))

    audio_path: Path | None = None
    if reel.audio_path:
        candidate = Path(reel.audio_path)
        if candidate.exists():
            audio_path = candidate

    container_tags: dict[str, str] = {}
    if reel.raw_metadata_json:
        try:
            raw = json.loads(reel.raw_metadata_json)
            if isinstance(raw, dict) and isinstance(raw.get("container_tags"), dict):
                container_tags = {
                    str(k).lower(): str(v)
                    for k, v in raw["container_tags"].items()
                    if v is not None
                }
        except json.JSONDecodeError:
            logger.debug("Ignoring malformed raw_metadata_json for %s", reel.reel_id)

    return MediaArtifacts(
        reel_id=reel.reel_id,
        video_path=video_path,
        frame_paths=frame_paths,
        audio_path=audio_path,
        container_tags=container_tags,
    )
