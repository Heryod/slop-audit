"""Unit tests for M3: FFmpeg/FFprobe media preparation with mocked subprocesses."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from reelscope.collectors.media_prep import (
    check_ffmpeg_available,
    compute_sample_timestamps,
    prepare_media_batch,
    probe_video,
)
from reelscope.config import load_config
from reelscope.models import ReelRecord
from reelscope.storage.db import Database


def test_compute_sample_timestamps_edge_cases() -> None:
    assert compute_sample_timestamps(0.0, 6) == [0.0]
    assert compute_sample_timestamps(None, 6) == [0.0]
    assert compute_sample_timestamps(10.0, 1) == [5.0]
    ts = compute_sample_timestamps(20.0, 5, edge_trim_ratio=0.05)
    assert ts == [1.0, 5.5, 10.0, 14.5, 19.0]


def test_check_ffmpeg_available_raises_when_missing() -> None:
    with pytest.raises(RuntimeError, match="ffmpeg and ffprobe"):
        check_ffmpeg_available(which_fn=lambda _: None)


def test_probe_video_parses_streams_and_tags(tmp_path: Path) -> None:
    ffprobe_output = json.dumps(
        {
            "format": {
                "duration": "12.5",
                "tags": {"encoder": "Lavf60.3.100", "comment": "Created with Sora C2PA"},
            },
            "streams": [
                {"codec_type": "video", "width": 720, "height": 1280},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        }
    )

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout=ffprobe_output, stderr="")

    info = probe_video(tmp_path / "demo.mp4", runner=_fake_runner)
    assert info.duration_sec == 12.5
    assert info.width == 720
    assert info.height == 1280
    assert info.has_audio is True
    assert info.container_tags["comment"] == "Created with Sora C2PA"


def test_prepare_media_batch_extracts_frames_and_handles_silent_video(tmp_path: Path) -> None:
    cfg = load_config(load_env=False)
    cfg.paths.frames_dir = tmp_path / "frames"
    cfg.paths.audio_dir = tmp_path / "audio"
    cfg.media_prep.frame_count = 3

    vid_with_audio = tmp_path / "WITHAUD01.mp4"
    vid_silent = tmp_path / "SILENT001.mp4"
    vid_with_audio.write_bytes(b"fake-video-1")
    vid_silent.write_bytes(b"fake-video-2")

    def _fake_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        exe = Path(cmd[0]).name
        if exe == "ffprobe":
            target = Path(cmd[-1]).name
            has_audio = target == "WITHAUD01.mp4"
            streams: list[dict[str, Any]] = [{"codec_type": "video", "width": 720, "height": 1280}]
            if has_audio:
                streams.append({"codec_type": "audio", "codec_name": "aac"})
            payload = {
                "format": {"duration": "10.0", "tags": {"encoder": "DemoEncoder"}},
                "streams": streams,
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        # ffmpeg creates output file at cmd[-1]
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-output")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with Database(":memory:") as db:
        db.init_schema()
        db.upsert_reel(
            ReelRecord(
                reel_id="WITHAUD01",
                url="https://www.instagram.com/reel/WITHAUD01/",
                source="feed",
                availability="available",
                video_path=str(vid_with_audio),
            )
        )
        db.upsert_reel(
            ReelRecord(
                reel_id="SILENT001",
                url="https://www.instagram.com/reel/SILENT001/",
                source="dm",
                availability="available",
                video_path=str(vid_silent),
            )
        )

        summary = prepare_media_batch(
            db,
            cfg,
            runner=_fake_runner,
            which_fn=lambda name: f"/usr/bin/{name}",
        )
        assert summary.attempted == 2
        assert summary.processed == 2
        assert summary.failed == 0

        r1 = db.get_reel("WITHAUD01")
        assert r1 is not None
        assert r1.frames_dir is not None
        assert len(list(Path(r1.frames_dir).glob("*.jpg"))) == 3
        assert r1.audio_path is not None and Path(r1.audio_path).exists()
        assert (
            json.loads(r1.raw_metadata_json or "{}")["container_tags"]["encoder"] == "DemoEncoder"
        )

        r2 = db.get_reel("SILENT001")
        assert r2 is not None
        assert r2.frames_dir is not None
        assert r2.audio_path is None
