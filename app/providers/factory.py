from __future__ import annotations

from app.config import Settings
from app.providers.base import AIProvider
from app.providers.mock_provider import MockProvider


def build_provider(settings: Settings) -> AIProvider:
    if settings.use_mock_ai or not settings.qwen_api_key:
        return MockProvider()
    from app.providers.qwen_provider import QwenProvider

    return QwenProvider(settings)
