"""Multi-signal AI detection engine for ReelScope."""

from __future__ import annotations

from reelscope.detectors.audio_detector import (
    AudioDetector,
    AudioTranscriber,
    analyze_wav_acoustics,
)
from reelscope.detectors.base import BaseDetector, load_media_artifacts
from reelscope.detectors.ensemble import EnsembleClassifier, run_detection_pipeline
from reelscope.detectors.metadata_rules import MetadataRulesDetector
from reelscope.detectors.vlm_detector import GeminiVLMClient, VLMClient, VLMDetector

__all__ = [
    "AudioDetector",
    "AudioTranscriber",
    "BaseDetector",
    "EnsembleClassifier",
    "GeminiVLMClient",
    "MetadataRulesDetector",
    "VLMClient",
    "VLMDetector",
    "analyze_wav_acoustics",
    "load_media_artifacts",
    "run_detection_pipeline",
]
