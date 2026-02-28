from __future__ import annotations

from abc import ABC, abstractmethod

from app.models import TTSResult, VisionSignals


class ProviderError(RuntimeError):
    pass


class AIProvider(ABC):
    name: str = "base"

    @abstractmethod
    async def is_ready(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "query.wav",
        content_type: str = "audio/wav",
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    async def chat(
        self,
        *,
        session_id: str,
        transcript: str,
        latest_vision: VisionSignals,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    async def synthesize(self, text: str) -> TTSResult:
        raise NotImplementedError

