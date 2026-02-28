from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _env_bool(key: str, default: bool) -> bool:
    value = os.getenv(key)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float(key: str, default: float) -> float:
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(key: str, default: int) -> int:
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "Aimira Smart Mirror"))
    app_host: str = field(default_factory=lambda: os.getenv("APP_HOST", "0.0.0.0"))
    app_port: int = field(default_factory=lambda: _env_int("APP_PORT", 8000))
    camera_index: int = field(default_factory=lambda: _env_int("CAMERA_INDEX", 0))
    camera_width: int = field(default_factory=lambda: _env_int("CAMERA_WIDTH", 1280))
    camera_height: int = field(default_factory=lambda: _env_int("CAMERA_HEIGHT", 720))
    vision_emit_ms: int = field(default_factory=lambda: _env_int("VISION_EMIT_MS", 300))
    advice_emit_ms: int = field(default_factory=lambda: _env_int("ADVICE_EMIT_MS", 1000))
    cloud_check_interval_sec: int = field(
        default_factory=lambda: _env_int("CLOUD_CHECK_INTERVAL_SEC", 10)
    )
    cloud_timeout_sec: float = field(default_factory=lambda: _env_float("CLOUD_TIMEOUT_SEC", 4.0))

    confidence_gate: float = field(default_factory=lambda: _env_float("CONFIDENCE_GATE", 0.45))
    base_evenness_threshold: float = field(
        default_factory=lambda: _env_float("BASE_EVENNESS_THRESHOLD", 0.55)
    )
    brow_symmetry_threshold: float = field(
        default_factory=lambda: _env_float("BROW_SYMMETRY_THRESHOLD", 0.58)
    )
    lip_overflow_threshold: float = field(
        default_factory=lambda: _env_float("LIP_OVERFLOW_THRESHOLD", 0.62)
    )

    qwen_base_url: str = field(
        default_factory=lambda: os.getenv(
            "QWEN_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    )
    qwen_api_key: str = field(default_factory=lambda: os.getenv("QWEN_API_KEY", ""))
    qwen_model: str = field(default_factory=lambda: os.getenv("QWEN_MODEL", "qwen-plus"))
    qwen_asr_model: str = field(
        default_factory=lambda: os.getenv("QWEN_ASR_MODEL", "paraformer-realtime-v2")
    )
    qwen_tts_model: str = field(default_factory=lambda: os.getenv("QWEN_TTS_MODEL", "qwen-tts"))
    qwen_tts_voice: str = field(default_factory=lambda: os.getenv("QWEN_TTS_VOICE", "longxiaochun"))
    use_mock_ai: bool = field(default_factory=lambda: _env_bool("USE_MOCK_AI", False))

    disclaimer_text: str = field(
        default_factory=lambda: os.getenv(
            "DISCLAIMER_TEXT",
            "提示：本产品仅提供化妆辅助建议，不提供医疗诊断。",
        )
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
