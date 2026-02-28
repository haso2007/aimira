from __future__ import annotations

import asyncio
import base64
from typing import Any

import httpx

from app.config import Settings
from app.models import TTSResult, VisionSignals
from app.providers.base import AIProvider, ProviderError


def _fmt_score(name: str, value: float) -> str:
    return f"{name}={value:.2f}"


class QwenProvider(AIProvider):
    name = "qwen"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        try:
            from openai import AsyncOpenAI  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - runtime dependency issue
            raise ProviderError(
                "openai package is required for Qwen provider; install dependencies first"
            ) from exc
        self.client = AsyncOpenAI(api_key=settings.qwen_api_key, base_url=settings.qwen_base_url)

    async def is_ready(self) -> bool:
        if not self.settings.qwen_api_key:
            return False
        endpoint = self.settings.qwen_base_url.rstrip("/") + "/models"
        headers = {"Authorization": f"Bearer {self.settings.qwen_api_key}"}
        try:
            async with httpx.AsyncClient(timeout=self.settings.cloud_timeout_sec) as client:
                response = await client.get(endpoint, headers=headers)
            return response.status_code < 400
        except httpx.HTTPError:
            return False

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "query.wav",
        content_type: str = "audio/wav",
    ) -> str:
        if not audio_bytes:
            raise ProviderError("empty audio payload")
        try:
            response = await self.client.audio.transcriptions.create(
                model=self.settings.qwen_asr_model,
                file=(filename, audio_bytes, content_type),
            )
            text = getattr(response, "text", None)
            if not text:
                raise ProviderError("asr returned empty text")
            return str(text).strip()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"qwen asr failed: {exc}") from exc

    async def chat(
        self,
        *,
        session_id: str,
        transcript: str,
        latest_vision: VisionSignals,
    ) -> str:
        prompt = (
            "你是化妆智能镜助手。请使用简洁中文给出下一步化妆建议，"
            "语气专业直接，不涉及医疗结论。\n"
            f"当前视觉指标：{_fmt_score('lighting', latest_vision.lighting_score)}, "
            f"{_fmt_score('pose', latest_vision.pose_score)}, "
            f"{_fmt_score('base_even', latest_vision.base_evenness_score)}, "
            f"{_fmt_score('brow_sym', latest_vision.brow_symmetry_score)}, "
            f"{_fmt_score('lip_edge', latest_vision.lip_overflow_score)}, "
            f"{_fmt_score('confidence', latest_vision.confidence)}。\n"
            f"用户问题：{transcript}"
        )
        try:
            response = await self.client.chat.completions.create(
                model=self.settings.qwen_model,
                temperature=0.3,
                max_tokens=280,
                messages=[
                    {
                        "role": "system",
                        "content": "你是镜前化妆助手，只给化妆步骤和纠偏建议。",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            reply = response.choices[0].message.content
            if not reply:
                raise ProviderError("llm returned empty reply")
            return str(reply).strip()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"qwen llm failed: {exc}") from exc

    async def synthesize(self, text: str) -> TTSResult:
        # DashScope-compatible endpoints may not expose a stable TTS route in all regions.
        # We keep TTS best-effort; on failure, frontend falls back to Web Speech API.
        try:
            response = await self.client.audio.speech.create(
                model=self.settings.qwen_tts_model,
                voice=self.settings.qwen_tts_voice,
                input=text,
            )
            audio_bytes = await _read_binary_response(response)
            return TTSResult(
                text=text,
                audio_base64=base64.b64encode(audio_bytes).decode("ascii"),
                mime_type="audio/mpeg",
                provider=self.name,
            )
        except Exception:  # noqa: BLE001
            return TTSResult(text=text, provider=self.name)


async def _read_binary_response(response: Any) -> bytes:
    if hasattr(response, "read"):
        maybe = response.read()
        if asyncio.iscoroutine(maybe):
            return await maybe
        return bytes(maybe)
    if hasattr(response, "aread"):
        return await response.aread()
    raise ProviderError("tts response has no binary reader")
