"""Data collection modules for ReelScope (DM exports, yt-dlp, Playwright, FFmpeg)."""

from __future__ import annotations

from reelscope.collectors.dm_downloader import DefaultYTDLPFetcher, YTDLPFetcher, download_dm_reels
from reelscope.collectors.dm_export import ingest_dm_export
from reelscope.collectors.feed_playwright import (
    ExtractedFeedReel,
    capture_feed_reels,
    extract_reels_from_payload,
)
from reelscope.collectors.media_prep import (
    VideoProbeInfo,
    check_ffmpeg_available,
    compute_sample_timestamps,
    extract_audio,
    extract_keyframes,
    prepare_media_batch,
    probe_video,
)

__all__ = [
    "DefaultYTDLPFetcher",
    "ExtractedFeedReel",
    "VideoProbeInfo",
    "YTDLPFetcher",
    "capture_feed_reels",
    "check_ffmpeg_available",
    "compute_sample_timestamps",
    "download_dm_reels",
    "extract_audio",
    "extract_keyframes",
    "extract_reels_from_payload",
    "ingest_dm_export",
    "prepare_media_batch",
    "probe_video",
]
