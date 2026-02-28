from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


SystemState = Literal[
    "idle",
    "analyzing",
    "listening",
    "responding",
    "offline_fallback",
]


class VisionSignals(BaseModel):
    face_detected: bool = False
    lighting_score: float = 0.0
    pose_score: float = 0.0
    base_evenness_score: float = 0.0
    brow_symmetry_score: float = 0.0
    lip_overflow_score: float = 0.0
    confidence: float = 0.0


class AdviceCard(BaseModel):
    id: str
    category: Literal["base", "brow", "lip"]
    level: Literal["info", "warn"]
    message: str
    action_step: str
    ttl_ms: int = 3000


class ChatTurn(BaseModel):
    session_id: str
    transcript: str
    latest_vision_signals: VisionSignals
    reply_text: str
    tts_text: str
    latency_ms: int = 0


class TTSResult(BaseModel):
    text: str
    audio_base64: Optional[str] = None
    mime_type: Optional[str] = None
    provider: str = "none"


class SessionStartResponse(BaseModel):
    session_id: str


class SessionEndRequest(BaseModel):
    session_id: str


class SessionEndResponse(BaseModel):
    session_id: str
    ended: bool


class VoiceQueryResponse(BaseModel):
    chat_turn: ChatTurn
    tts_task: TTSResult
    disclaimer: str


class HealthResponse(BaseModel):
    app: str
    status: Literal["ok", "degraded"]
    camera_ready: bool
    network_ok: bool
    cloud_ok: bool
    system_state: SystemState
    metrics: dict = Field(default_factory=dict)


class WsEnvelope(BaseModel):
    event: Literal["vision_update", "advice_update", "system_state"]
    payload: dict

