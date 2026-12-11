"""Multimodal VLM keyframe detector backed by Google Gemini API."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from reelscope.config import AppConfig
from reelscope.detectors.base import BaseDetector
from reelscope.models import VALID_AI_LABELS, AILabel, DetectorSignal, MediaArtifacts, ReelRecord
from reelscope.utils import clamp

logger = logging.getLogger(__name__)

VLM_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(VALID_AI_LABELS)},
        "ai_probability": {"type": "number"},
        "confidence": {"type": "number"},
        "is_slideshow": {"type": "boolean"},
        "visual_artifacts": {"type": "array", "items": {"type": "string"}},
        "reasoning": {"type": "string"},
    },
    "required": [
        "label",
        "ai_probability",
        "confidence",
        "is_slideshow",
        "visual_artifacts",
        "reasoning",
    ],
}


class VLMClient(Protocol):
    """Protocol decoupling visual VLM inference from concrete vendor SDKs."""

    def analyze_frames(
        self,
        system_prompt: str,
        user_prompt: str,
        frame_paths: tuple[Path, ...],
    ) -> dict[str, Any]: ...


class GeminiVLMClient:
    """Google Gemini API VLM client using google-genai with structured JSON output."""

    def __init__(
        self,
        api_key: str | None,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.1,
        max_retries: int = 3,
        retry_base_sec: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self._temperature = temperature
        self._max_retries = max(1, max_retries)
        self._retry_base_sec = max(0.0, retry_base_sec)
        self._sleep_fn = sleep_fn
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set it in .env to run VLM detection."
            )
        from google import genai

        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def analyze_frames(
        self,
        system_prompt: str,
        user_prompt: str,
        frame_paths: tuple[Path, ...],
    ) -> dict[str, Any]:
        from google.genai import types

        client = self._get_client()
        contents: list[Any] = [
            types.Part.from_bytes(data=path.read_bytes(), mime_type="image/jpeg")
            for path in frame_paths
        ]
        contents.append(user_prompt)

        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self._temperature,
            response_mime_type="application/json",
            response_schema=VLM_RESPONSE_SCHEMA,
        )

        last_exc: Exception | None = None
        for attempt in range(self._max_retries):
            try:
                response = client.models.generate_content(
                    model=self._model_name,
                    contents=contents,
                    config=gen_config,
                )
                text = getattr(response, "text", None)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Empty response text from Gemini API.")
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise ValueError("Gemini JSON response was not an object.")
                return parsed
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries - 1:
                    delay = self._retry_base_sec * (2**attempt)
                    logger.warning(
                        "Gemini VLM attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt + 1,
                        self._max_retries,
                        exc,
                        delay,
                    )
                    self._sleep_fn(delay)

        assert last_exc is not None
        raise last_exc


class VLMDetector(BaseDetector):
    """Keyframe-based visual AI detector powered by a pluggable VLMClient."""

    name = "gemini_vlm"
    signal_source = "visual"

    def __init__(self, config: AppConfig, client: VLMClient | None = None) -> None:
        self._config = config
        self._rubric = config.rubric
        self._model_name = config.detection.vlm_model
        self._client: VLMClient = client or GeminiVLMClient(
            api_key=config.gemini_api_key,
            model_name=config.detection.vlm_model,
            temperature=config.detection.vlm_temperature,
            max_retries=config.detection.vlm_max_retries,
            retry_base_sec=config.detection.vlm_retry_base_sec,
        )

    def detect(self, reel: ReelRecord, artifacts: MediaArtifacts) -> DetectorSignal:
        if not artifacts.frame_paths:
            return DetectorSignal(
                detector_name=self.name,
                signal_source=self.signal_source,
                available=False,
                error="No keyframes available",
            )

        selected_frames = artifacts.frame_paths[: self._config.media_prep.frame_count]
        user_prompt = self._rubric.vlm_prompt.user_template.format(
            frame_count=len(selected_frames),
            caption=(reel.caption or "N/A")[:500],
            author_handle=reel.author_handle or "unknown",
            duration_sec=f"{reel.duration_sec:.1f}" if reel.duration_sec is not None else "unknown",
        )

        try:
            raw = self._client.analyze_frames(
                system_prompt=self._rubric.vlm_prompt.system,
                user_prompt=user_prompt,
                frame_paths=selected_frames,
            )
        except Exception as exc:
            logger.warning("VLM detection failed for %s: %s", reel.reel_id, exc)
            return DetectorSignal(
                detector_name=self.name,
                signal_source=self.signal_source,
                available=False,
                error=str(exc),
            )

        raw_label = str(raw.get("label") or "uncertain").strip()
        predicted_label: AILabel = (
            raw_label if raw_label in VALID_AI_LABELS else "uncertain"  # type: ignore[assignment]
        )

        try:
            ai_prob = clamp(float(raw.get("ai_probability", 0.5)))
        except (TypeError, ValueError):
            ai_prob = 0.5

        try:
            confidence = clamp(float(raw.get("confidence", 0.5)))
        except (TypeError, ValueError):
            confidence = 0.5

        is_slideshow = bool(raw.get("is_slideshow", False))
        reasoning = str(raw.get("reasoning") or "").strip()
        raw_artifacts = raw.get("visual_artifacts")
        visual_artifacts = (
            [str(item).strip() for item in raw_artifacts if str(item).strip()][:6]
            if isinstance(raw_artifacts, list)
            else []
        )

        evidence: list[str] = []
        if reasoning:
            evidence.append(reasoning)
        evidence.extend(visual_artifacts)
        if not evidence:
            evidence.append(f"VLM predicted '{predicted_label}' (p_ai={ai_prob:.2f})")

        return DetectorSignal(
            detector_name=self.name,
            signal_source=self.signal_source,
            available=True,
            score=ai_prob,
            predicted_label=predicted_label,
            confidence=confidence,
            flags={
                "is_slideshow": is_slideshow,
                "model": self._model_name,
                "frames_analyzed": len(selected_frames),
            },
            evidence=evidence,
        )
