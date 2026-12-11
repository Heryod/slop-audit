"""Deterministic metadata and provenance rules detector."""

from __future__ import annotations

import re

from reelscope.config import AIRubricConfig
from reelscope.detectors.base import BaseDetector
from reelscope.models import DetectorSignal, MediaArtifacts, ReelRecord
from reelscope.utils import clamp

_HASHTAG_RE = re.compile(r"#[a-z0-9_]+")


class MetadataRulesDetector(BaseDetector):
    """Evaluates platform AI flags, C2PA/container tags, caption markers, and handle hints."""

    name = "metadata_rules"
    signal_source = "metadata"

    def __init__(self, rubric: AIRubricConfig) -> None:
        self._rules = rubric.metadata_rules

    def detect(self, reel: ReelRecord, artifacts: MediaArtifacts) -> DetectorSignal:
        score = 0.0
        confidence = 0.0
        metadata_flag = False
        self_disclosed_ai = False
        evidence: list[str] = []
        matched_tags: list[str] = []
        matched_caption_hits: list[str] = []
        matched_handle_hints: list[str] = []

        # 1. Platform AI Info flag
        if reel.ig_ai_label is True:
            metadata_flag = True
            score = max(score, 0.95)
            confidence = max(confidence, 0.95)
            evidence.append("Instagram platform AI Info label present")

        # 2. C2PA / container encoder tags
        if artifacts.container_tags:
            joined_tags = " ".join(f"{k} {v}".lower() for k, v in artifacts.container_tags.items())
            for marker in self._rules.c2pa_and_encoder_markers:
                if marker and marker in joined_tags:
                    matched_tags.append(marker)
            if matched_tags:
                metadata_flag = True
                score = max(score, 0.90)
                confidence = max(confidence, 0.90)
                evidence.append(
                    f"Container metadata matched AI marker(s): {', '.join(sorted(set(matched_tags)))}"
                )

        # 3. Caption hashtags & phrases
        if reel.caption:
            lower_caption = reel.caption.lower()
            found_hashtags = set(_HASHTAG_RE.findall(lower_caption))
            for tag in self._rules.ai_hashtags:
                if tag in found_hashtags:
                    matched_caption_hits.append(tag)

            phrase_hit = False
            for phrase in self._rules.ai_caption_phrases:
                if phrase and phrase in lower_caption:
                    matched_caption_hits.append(phrase)
                    phrase_hit = True

            if matched_caption_hits:
                unique_hits = sorted(set(matched_caption_hits))
                hit_count = len(unique_hits)
                caption_score = min(0.85, 0.45 + 0.15 * hit_count)
                caption_conf = min(0.80, 0.50 + 0.10 * hit_count)
                score = max(score, caption_score)
                confidence = max(confidence, caption_conf)
                if hit_count >= 2 or phrase_hit:
                    self_disclosed_ai = True
                evidence.append(f"Caption matched AI indicators: {', '.join(unique_hits)}")

        # 4. Author handle hints
        if reel.author_handle:
            lower_handle = reel.author_handle.lower()
            for hint in self._rules.ai_handle_hints:
                if hint and hint in lower_handle:
                    matched_handle_hints.append(hint)
            if matched_handle_hints:
                score = max(score, 0.55)
                confidence = max(confidence, 0.40)
                evidence.append(
                    f"Author handle contains AI hint(s): {', '.join(sorted(set(matched_handle_hints)))}"
                )

        # 5. Baseline when zero indicators matched
        if not evidence:
            score = 0.10
            confidence = 0.25
            evidence.append("No AI metadata flags or caption markers detected")

        return DetectorSignal(
            detector_name=self.name,
            signal_source=self.signal_source,
            available=True,
            score=clamp(score),
            predicted_label=None,
            confidence=clamp(confidence),
            flags={
                "metadata_flag": metadata_flag,
                "ig_ai_label": reel.ig_ai_label,
                "self_disclosed_ai": self_disclosed_ai,
                "c2pa_markers": sorted(set(matched_tags)),
                "caption_hits": sorted(set(matched_caption_hits)),
                "handle_hints": sorted(set(matched_handle_hints)),
            },
            evidence=evidence,
        )
