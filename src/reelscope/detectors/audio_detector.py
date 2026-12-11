"""Audio acoustic & optional faster-whisper AI-slop script detector."""

from __future__ import annotations

import logging
import math
import statistics
import wave
from array import array
from pathlib import Path
from typing import Any, Protocol

from reelscope.config import AppConfig
from reelscope.detectors.base import BaseDetector
from reelscope.models import AILabel, DetectorSignal, MediaArtifacts, ReelRecord
from reelscope.utils import clamp

logger = logging.getLogger(__name__)

_WHISPER_MISSING_LOGGED = False


class AudioTranscriber(Protocol):
    """Protocol abstracting speech-to-text transcription for offline unit testing."""

    def transcribe(self, audio_path: Path) -> str: ...


class FasterWhisperTranscriber:
    """Optional faster-whisper transcriber loaded lazily."""

    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model_name, device=device, compute_type=compute_type)

    def transcribe(self, audio_path: Path) -> str:
        segments, _info = self._model.transcribe(str(audio_path), beam_size=1)
        return " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip())


def create_whisper_transcriber(config: AppConfig) -> AudioTranscriber | None:
    """Create FasterWhisperTranscriber if enabled and installed, else return None cleanly."""
    global _WHISPER_MISSING_LOGGED
    if not config.detection.whisper_enabled:
        return None
    try:
        return FasterWhisperTranscriber(
            model_name=config.detection.whisper_model,
            device=config.detection.whisper_device,
            compute_type=config.detection.whisper_compute_type,
        )
    except ImportError:
        if not _WHISPER_MISSING_LOGGED:
            logger.info(
                "faster-whisper not installed (install optional extra 'audio' to enable "
                "transcription); falling back to acoustic heuristics."
            )
            _WHISPER_MISSING_LOGGED = True
        return None
    except Exception as exc:
        logger.warning("Failed initializing faster-whisper; falling back to acoustics: %s", exc)
        return None


def analyze_wav_acoustics(audio_path: Path) -> dict[str, float]:
    """Compute lightweight PCM16 acoustic statistics using only the Python standard library."""
    with wave.open(str(audio_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sample_rate <= 0 or n_frames <= 0:
        return {
            "duration_sec": 0.0,
            "rms_mean": 0.0,
            "rms_cv": 1.0,
            "silence_ratio": 1.0,
            "speech_like_ratio": 0.0,
        }

    duration_sec = n_frames / float(sample_rate)
    if sampwidth != 2:
        return {
            "duration_sec": duration_sec,
            "rms_mean": 0.0,
            "rms_cv": 1.0,
            "silence_ratio": 1.0,
            "speech_like_ratio": 0.0,
        }

    samples = array("h")
    samples.frombytes(raw_bytes)
    if n_channels > 1:
        # Downmix by taking channel 0 stride for lightweight heuristic estimation
        samples = samples[::n_channels]

    window_size = max(1, int(sample_rate * 0.25))
    window_rms: list[float] = []
    for start in range(0, len(samples), window_size):
        chunk = samples[start : start + window_size]
        if not chunk:
            continue
        mean_sq = sum(s * s for s in chunk) / float(len(chunk))
        window_rms.append(math.sqrt(mean_sq) / 32768.0)

    if not window_rms:
        return {
            "duration_sec": duration_sec,
            "rms_mean": 0.0,
            "rms_cv": 1.0,
            "silence_ratio": 1.0,
            "speech_like_ratio": 0.0,
        }

    silence_threshold = 0.015
    non_silent = [r for r in window_rms if r >= silence_threshold]
    silence_ratio = (len(window_rms) - len(non_silent)) / float(len(window_rms))
    rms_mean = statistics.fmean(window_rms)
    if len(non_silent) >= 2:
        ns_mean = statistics.fmean(non_silent)
        rms_cv = statistics.pstdev(non_silent) / ns_mean if ns_mean > 1e-6 else 1.0
    else:
        rms_cv = 1.0

    return {
        "duration_sec": round(duration_sec, 3),
        "rms_mean": round(rms_mean, 4),
        "rms_cv": round(rms_cv, 4),
        "silence_ratio": round(silence_ratio, 4),
        "speech_like_ratio": round(1.0 - silence_ratio, 4),
    }


class AudioDetector(BaseDetector):
    """Combines stdlib WAV acoustic heuristics with optional Whisper transcript rules."""

    name = "audio_analyzer"
    signal_source = "audio"

    def __init__(
        self,
        config: AppConfig,
        transcriber: AudioTranscriber | None = None,
        auto_init_whisper: bool = True,
    ) -> None:
        self._rules = config.rubric.audio_rules
        self._transcriber: AudioTranscriber | None = (
            transcriber
            if transcriber is not None
            else (create_whisper_transcriber(config) if auto_init_whisper else None)
        )

    def detect(self, reel: ReelRecord, artifacts: MediaArtifacts) -> DetectorSignal:
        if artifacts.audio_path is None:
            return DetectorSignal(
                detector_name=self.name,
                signal_source=self.signal_source,
                available=False,
                error="No audio track available",
            )

        try:
            acoustics = analyze_wav_acoustics(artifacts.audio_path)
        except Exception as exc:
            logger.warning("Failed analyzing WAV acoustics for %s: %s", reel.reel_id, exc)
            return DetectorSignal(
                detector_name=self.name,
                signal_source=self.signal_source,
                available=False,
                error=str(exc),
            )

        transcript = ""
        whisper_used = False
        if self._transcriber is not None:
            try:
                transcript = self._transcriber.transcribe(artifacts.audio_path).strip()
                whisper_used = True
            except Exception as exc:
                logger.warning("Audio transcription failed for %s: %s", reel.reel_id, exc)

        words = transcript.split() if transcript else []
        word_count = len(words)
        duration = max(acoustics["duration_sec"], 1.0)
        words_per_sec = word_count / duration

        flags: dict[str, Any] = {
            "whisper_used": whisper_used,
            "word_count": word_count,
            "words_per_sec": round(words_per_sec, 2),
            "acoustics": acoustics,
        }

        if not whisper_used or word_count < self._rules.min_words_for_transcript_scoring:
            return DetectorSignal(
                detector_name=self.name,
                signal_source=self.signal_source,
                available=True,
                score=0.50,
                predicted_label=None,
                confidence=0.15,
                flags=flags,
                evidence=["Acoustic analysis only (no speech transcript available)"],
            )

        lower_transcript = transcript.lower()
        matched_phrases = [
            phrase for phrase in self._rules.slop_script_phrases if phrase in lower_transcript
        ]
        flags["matched_slop_phrases"] = matched_phrases
        flags["transcript_excerpt"] = transcript[:200]

        score = 0.20
        evidence: list[str] = []
        if matched_phrases:
            score += min(0.50, 0.25 * len(matched_phrases))
            evidence.append(f"Transcript matched AI-slop phrase(s): {', '.join(matched_phrases)}")

        if acoustics["rms_cv"] < 0.28 and acoustics["silence_ratio"] < 0.12:
            score += 0.15
            evidence.append(
                f"Low acoustic dynamic variance (rms_cv={acoustics['rms_cv']:.2f}) consistent with flat TTS compression"
            )

        if words_per_sec > 3.6:
            score += 0.10
            evidence.append(f"Rapid narration cadence ({words_per_sec:.2f} words/sec)")

        clamped_score = clamp(score)
        confidence = 0.65 if matched_phrases else 0.40
        predicted_label: AILabel | None = (
            "ai_hybrid" if clamped_score >= 0.65 else "human" if clamped_score <= 0.30 else None
        )

        if not evidence:
            evidence.append(
                f"Natural speech transcript ({word_count} words, {words_per_sec:.1f} w/s) with no slop script markers"
            )

        return DetectorSignal(
            detector_name=self.name,
            signal_source=self.signal_source,
            available=True,
            score=clamped_score,
            predicted_label=predicted_label,
            confidence=clamp(confidence),
            flags=flags,
            evidence=evidence,
        )
