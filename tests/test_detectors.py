"""Unit tests for M4: MetadataRulesDetector, VLMDetector, and AudioDetector."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any

from reelscope.config import load_config
from reelscope.detectors.audio_detector import AudioDetector, analyze_wav_acoustics
from reelscope.detectors.metadata_rules import MetadataRulesDetector
from reelscope.detectors.vlm_detector import VLMDetector
from reelscope.models import MediaArtifacts, ReelRecord


def _write_test_wav(path: Path, duration_sec: float = 2.0, amplitude: int = 8000) -> Path:
    sample_rate = 16000
    n_samples = int(sample_rate * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path


def test_metadata_rules_detector_signals() -> None:
    cfg = load_config(load_env=False)
    det = MetadataRulesDetector(cfg.rubric)

    # 1. Platform AI flag
    r_ig = ReelRecord(
        reel_id="M1",
        url="https://www.instagram.com/reel/M1/",
        source="feed",
        ig_ai_label=True,
    )
    sig_ig = det.detect(r_ig, MediaArtifacts(reel_id="M1"))
    assert sig_ig.available is True
    assert sig_ig.flags["metadata_flag"] is True
    assert sig_ig.score is not None and sig_ig.score >= 0.90

    # 2. C2PA container tag
    r_c2pa = ReelRecord(reel_id="M2", url="https://www.instagram.com/reel/M2/", source="feed")
    sig_c2pa = det.detect(
        r_c2pa,
        MediaArtifacts(reel_id="M2", container_tags={"comment": "c2pa trainedAlgorithmicMedia"}),
    )
    assert sig_c2pa.flags["metadata_flag"] is True
    assert sig_c2pa.score is not None and sig_c2pa.score >= 0.85

    # 3. Caption hashtags & phrases (ensure #airpods does NOT falsely match #ai)
    r_cap = ReelRecord(
        reel_id="M3",
        url="https://www.instagram.com/reel/M3/",
        source="dm",
        caption="Made with AI using #sora #aivideo",
    )
    sig_cap = det.detect(r_cap, MediaArtifacts(reel_id="M3"))
    assert sig_cap.flags["self_disclosed_ai"] is True
    assert sig_cap.score is not None and sig_cap.score >= 0.70

    # 4. Clean human caption with #airpods
    r_clean = ReelRecord(
        reel_id="M4",
        url="https://www.instagram.com/reel/M4/",
        source="dm",
        author_handle="regular_vlogger",
        caption="Reviewing my new #airpods on a sunny walk",
    )
    sig_clean = det.detect(r_clean, MediaArtifacts(reel_id="M4"))
    assert sig_clean.flags["metadata_flag"] is False
    assert sig_clean.score == 0.10


class _FakeVLMClient:
    def __init__(self, response: dict[str, Any] | Exception) -> None:
        self._response = response

    def analyze_frames(
        self,
        system_prompt: str,
        user_prompt: str,
        frame_paths: tuple[Path, ...],
    ) -> dict[str, Any]:
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def test_vlm_detector_parsing_missing_frames_and_errors(tmp_path: Path) -> None:
    cfg = load_config(load_env=False)
    reel = ReelRecord(reel_id="V1", url="https://www.instagram.com/reel/V1/", source="feed")

    # Missing keyframes -> available=False
    det_ok = VLMDetector(
        cfg,
        client=_FakeVLMClient(
            {
                "label": "ai_slideshow",
                "ai_probability": 0.92,
                "confidence": 0.88,
                "is_slideshow": True,
                "visual_artifacts": ["glossy diffusion faces", "Ken Burns zoom"],
                "reasoning": "Static sequence of AI-generated portraits.",
            }
        ),
    )
    sig_missing = det_ok.detect(reel, MediaArtifacts(reel_id="V1"))
    assert sig_missing.available is False

    # Valid frames -> parsed cleanly
    f1 = tmp_path / "f_01.jpg"
    f1.write_bytes(b"\xff\xd8\xff\xd9")
    sig_ok = det_ok.detect(reel, MediaArtifacts(reel_id="V1", frame_paths=(f1,)))
    assert sig_ok.available is True
    assert sig_ok.predicted_label == "ai_slideshow"
    assert sig_ok.flags["is_slideshow"] is True
    assert sig_ok.score == 0.92

    # Invalid label -> coerced to 'uncertain'
    det_bad_label = VLMDetector(
        cfg,
        client=_FakeVLMClient(
            {
                "label": "totally_invalid",
                "ai_probability": 1.4,
                "confidence": -0.5,
                "is_slideshow": False,
                "visual_artifacts": [],
                "reasoning": "",
            }
        ),
    )
    sig_clamped = det_bad_label.detect(reel, MediaArtifacts(reel_id="V1", frame_paths=(f1,)))
    assert sig_clamped.predicted_label == "uncertain"
    assert sig_clamped.score == 1.0
    assert sig_clamped.confidence == 0.0

    # API error -> graceful available=False
    det_err = VLMDetector(cfg, client=_FakeVLMClient(RuntimeError("HTTP 503")))
    sig_err = det_err.detect(reel, MediaArtifacts(reel_id="V1", frame_paths=(f1,)))
    assert sig_err.available is False
    assert "503" in (sig_err.error or "")


class _FakeTranscriber:
    def __init__(self, text: str) -> None:
        self._text = text

    def transcribe(self, audio_path: Path) -> str:
        return self._text


def test_audio_detector_acoustics_fallback_and_slop_transcript(tmp_path: Path) -> None:
    cfg = load_config(load_env=False)
    wav_path = _write_test_wav(tmp_path / "sample.wav", duration_sec=2.0)

    acoustics = analyze_wav_acoustics(wav_path)
    assert acoustics["duration_sec"] == 2.0
    assert acoustics["rms_mean"] > 0.1
    assert acoustics["silence_ratio"] == 0.0

    reel = ReelRecord(reel_id="A1", url="https://www.instagram.com/reel/A1/", source="feed")
    artifacts = MediaArtifacts(reel_id="A1", audio_path=wav_path)

    # Acoustic-only fallback (no transcriber)
    det_no_whisper = AudioDetector(cfg, transcriber=None, auto_init_whisper=False)
    sig_fallback = det_no_whisper.detect(reel, artifacts)
    assert sig_fallback.available is True
    assert sig_fallback.flags["whisper_used"] is False
    assert sig_fallback.confidence == 0.15

    # Slop narration transcript -> high score & ai_hybrid hint
    slop_text = "Wait until the end because number one will shock you and scientists still can't explain this"
    det_slop = AudioDetector(cfg, transcriber=_FakeTranscriber(slop_text))
    sig_slop = det_slop.detect(reel, artifacts)
    assert sig_slop.available is True
    assert sig_slop.score is not None and sig_slop.score >= 0.70
    assert sig_slop.predicted_label == "ai_hybrid"

    # Natural speech -> low score
    natural_text = "Today we walked around the old town harbor and grabbed two coffees before rain"
    det_human = AudioDetector(cfg, transcriber=_FakeTranscriber(natural_text))
    sig_human = det_human.detect(reel, artifacts)
    assert sig_human.score is not None and sig_human.score <= 0.45
