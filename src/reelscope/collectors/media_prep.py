"""FFmpeg/FFprobe subprocess wrapper for keyframe and 16kHz mono WAV extraction."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from reelscope.config import AppConfig
from reelscope.models import MediaPrepSummary, ReelRecord, ReelSource
from reelscope.storage.db import Database
from reelscope.utils import json_dumps_canonical, utc_now_iso

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VideoProbeInfo:
    """Structured metadata returned by ffprobe for a local video file."""

    duration_sec: float | None = None
    width: int | None = None
    height: int | None = None
    has_audio: bool = False
    container_tags: dict[str, str] = field(default_factory=dict)


def check_ffmpeg_available(
    which_fn: Callable[[str], str | None] = shutil.which,
) -> tuple[str, str]:
    """Verify both ffmpeg and ffprobe binaries exist on PATH."""
    ffmpeg_bin = which_fn("ffmpeg")
    ffprobe_bin = which_fn("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError(
            "ffmpeg and ffprobe must be installed and available in PATH to prepare media."
        )
    return ffmpeg_bin, ffprobe_bin


def compute_sample_timestamps(
    duration_sec: float | None,
    frame_count: int,
    edge_trim_ratio: float = 0.05,
) -> list[float]:
    """Compute linearly spaced frame timestamps trimming fade-in/out edges."""
    if frame_count <= 0:
        return []
    if duration_sec is None or duration_sec <= 0:
        return [0.0]
    if frame_count == 1:
        return [round(duration_sec / 2.0, 3)]

    trim = max(0.0, min(0.45, edge_trim_ratio))
    start = duration_sec * trim
    end = duration_sec * (1.0 - trim)
    if end <= start:
        return [round(duration_sec / 2.0, 3)]

    step = (end - start) / (frame_count - 1)
    return [round(start + i * step, 3) for i in range(frame_count)]


def _jpeg_quality_to_qscale(quality: int) -> int:
    """Map JPEG quality (1-100, higher=better) to ffmpeg -q:v scale (2-31, lower=better)."""
    clamped = max(1, min(100, quality))
    return max(2, min(31, round(31 - ((clamped - 1) / 99) * 29)))


def probe_video(
    video_path: Path,
    ffprobe_bin: str = "ffprobe",
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> VideoProbeInfo:
    """Run ffprobe to inspect duration, dimensions, audio presence, and container tags."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = runner(cmd, capture_output=True, text=True, check=True)
    data: dict[str, Any] = json.loads(proc.stdout or "{}")

    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    streams = data.get("streams") if isinstance(data.get("streams"), list) else []

    duration_sec: float | None = None
    if fmt.get("duration") is not None:
        try:
            duration_sec = float(fmt["duration"])
        except (TypeError, ValueError):
            duration_sec = None

    width: int | None = None
    height: int | None = None
    has_audio = False
    container_tags: dict[str, str] = {}

    fmt_tags = fmt.get("tags")
    if isinstance(fmt_tags, dict):
        for k, v in fmt_tags.items():
            if v is not None:
                container_tags[str(k).lower()] = str(v)

    for stream in streams:
        if not isinstance(stream, dict):
            continue
        codec_type = stream.get("codec_type")
        if codec_type == "video" and width is None:
            if isinstance(stream.get("width"), int):
                width = stream["width"]
            if isinstance(stream.get("height"), int):
                height = stream["height"]
        elif codec_type == "audio":
            has_audio = True

        stream_tags = stream.get("tags")
        if isinstance(stream_tags, dict):
            for k, v in stream_tags.items():
                if v is not None:
                    container_tags[str(k).lower()] = str(v)

    return VideoProbeInfo(
        duration_sec=duration_sec,
        width=width,
        height=height,
        has_audio=has_audio,
        container_tags=container_tags,
    )


def extract_keyframes(
    video_path: Path,
    output_dir: Path,
    duration_sec: float | None,
    frame_count: int = 6,
    max_width: int = 768,
    jpeg_quality: int = 85,
    edge_trim_ratio: float = 0.05,
    ffmpeg_bin: str = "ffmpeg",
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[Path]:
    """Extract evenly spaced JPEG keyframes from a video file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamps = compute_sample_timestamps(duration_sec, frame_count, edge_trim_ratio)
    qscale = _jpeg_quality_to_qscale(jpeg_quality)

    created: list[Path] = []
    for idx, ts in enumerate(timestamps, start=1):
        out_file = output_dir / f"f_{idx:02d}.jpg"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale='min({max_width},iw)':-2",
            "-q:v",
            str(qscale),
            str(out_file),
        ]
        runner(cmd, capture_output=True, text=True, check=True)
        if out_file.exists():
            created.append(out_file)

    return sorted(created)


def extract_audio(
    video_path: Path,
    output_wav: Path,
    sample_rate: int = 16000,
    channels: int = 1,
    ffmpeg_bin: str = "ffmpeg",
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Path | None:
    """Extract a PCM16 mono WAV audio track from a video file."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav),
    ]
    runner(cmd, capture_output=True, text=True, check=True)
    return output_wav if output_wav.exists() else None


def _merge_container_tags(raw_metadata_json: str | None, tags: dict[str, str]) -> str:
    payload: dict[str, Any] = {}
    if raw_metadata_json:
        try:
            loaded = json.loads(raw_metadata_json)
            if isinstance(loaded, dict):
                payload = loaded
        except json.JSONDecodeError:
            payload = {}
    if tags:
        payload["container_tags"] = tags
    return json_dumps_canonical(payload)


def prepare_media_batch(
    db: Database,
    config: AppConfig,
    source: ReelSource | Literal["all"] = "all",
    limit: int | None = None,
    force: bool = False,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> MediaPrepSummary:
    """Extract keyframes and audio tracks for all downloaded Reels pending media prep."""
    summary = MediaPrepSummary()
    candidates = db.get_reels_needing_media_prep(source=source, limit=limit, force=force)
    if not candidates:
        logger.info("No downloaded reels pending media preparation.")
        return summary

    ffmpeg_bin, ffprobe_bin = check_ffmpeg_available(which_fn=which_fn)
    mp = config.media_prep

    for reel in candidates:
        if not reel.video_path:
            summary.skipped += 1
            continue
        video_path = Path(reel.video_path)
        if not video_path.exists():
            logger.warning("Video file missing for %s at %s", reel.reel_id, video_path)
            summary.failed += 1
            continue

        summary.attempted += 1
        try:
            probe = probe_video(video_path, ffprobe_bin=ffprobe_bin, runner=runner)
            duration_sec = (
                probe.duration_sec if probe.duration_sec is not None else reel.duration_sec
            )

            reel_frames_dir = config.paths.frames_dir / reel.reel_id
            frames = extract_keyframes(
                video_path=video_path,
                output_dir=reel_frames_dir,
                duration_sec=duration_sec,
                frame_count=mp.frame_count,
                max_width=mp.frame_max_width,
                jpeg_quality=mp.frame_jpeg_quality,
                edge_trim_ratio=mp.edge_trim_ratio,
                ffmpeg_bin=ffmpeg_bin,
                runner=runner,
            )

            audio_out: Path | None = None
            if probe.has_audio:
                audio_out = extract_audio(
                    video_path=video_path,
                    output_wav=config.paths.audio_dir / f"{reel.reel_id}.wav",
                    sample_rate=mp.audio_sample_rate,
                    channels=mp.audio_channels,
                    ffmpeg_bin=ffmpeg_bin,
                    runner=runner,
                )

            merged_raw = _merge_container_tags(reel.raw_metadata_json, probe.container_tags)
            now = utc_now_iso()
            db.upsert_reel(
                ReelRecord(
                    reel_id=reel.reel_id,
                    url=reel.url,
                    source=reel.source,
                    author_handle=reel.author_handle,
                    caption=reel.caption,
                    duration_sec=duration_sec,
                    ig_ai_label=reel.ig_ai_label,
                    availability=reel.availability,
                    video_path=reel.video_path,
                    frames_dir=str(reel_frames_dir) if frames else reel.frames_dir,
                    audio_path=str(audio_out) if audio_out is not None else reel.audio_path,
                    raw_metadata_json=merged_raw,
                    captured_at=reel.captured_at or now,
                    updated_at=now,
                )
            )
            summary.processed += 1
        except Exception as exc:
            logger.error("Media prep failed for %s: %s", reel.reel_id, exc)
            summary.failed += 1

    logger.info(
        "Media prep complete: attempted=%d processed=%d skipped=%d failed=%d",
        summary.attempted,
        summary.processed,
        summary.skipped,
        summary.failed,
    )
    return summary
