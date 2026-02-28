from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.models import (
    ChatTurn,
    HealthResponse,
    SessionEndRequest,
    SessionEndResponse,
    SessionStartResponse,
    TTSResult,
    VoiceQueryResponse,
)
from app.providers.base import ProviderError
from app.runtime import AppRuntime

settings = get_settings()
runtime = AppRuntime(settings)
app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.on_event("startup")
async def _startup() -> None:
    await runtime.startup()


@app.on_event("shutdown")
async def _shutdown() -> None:
    await runtime.shutdown()


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    state = await runtime.orchestrator.get_state()
    cloud_degraded = not (runtime.network_ok and runtime.cloud_ok)
    return HealthResponse(
        app=settings.app_name,
        status="degraded" if cloud_degraded else "ok",
        camera_ready=runtime.vision_service.camera_ready,
        network_ok=runtime.network_ok,
        cloud_ok=runtime.cloud_ok,
        system_state=state,
        metrics=runtime.metrics.snapshot(),
    )


@app.post("/session/start", response_model=SessionStartResponse)
async def session_start() -> SessionStartResponse:
    session_id = await runtime.create_session()
    return SessionStartResponse(session_id=session_id)


@app.post("/session/end", response_model=SessionEndResponse)
async def session_end(payload: SessionEndRequest) -> SessionEndResponse:
    ended = await runtime.end_session(payload.session_id)
    return SessionEndResponse(session_id=payload.session_id, ended=ended)


@app.post("/voice/query", response_model=VoiceQueryResponse)
async def voice_query(
    session_id: str = Form(...),
    transcript: str | None = Form(default=None),
    audio_file: UploadFile | None = File(default=None),
) -> VoiceQueryResponse:
    if not await runtime.has_session(session_id):
        raise HTTPException(status_code=404, detail="session not found")

    latest_vision = runtime.latest_vision()

    if not (runtime.network_ok and runtime.cloud_ok):
        await runtime.set_state("offline_fallback", reason="voice_query_offline")
        offline_reply = "当前网络不可用，已切换离线视觉建议模式。请先按屏幕建议继续。"
        chat_turn = ChatTurn(
            session_id=session_id,
            transcript=transcript or "",
            latest_vision_signals=latest_vision,
            reply_text=offline_reply,
            tts_text=offline_reply,
            latency_ms=0,
        )
        return VoiceQueryResponse(
            chat_turn=chat_turn,
            tts_task=TTSResult(text=offline_reply, provider="offline"),
            disclaimer=settings.disclaimer_text,
        )

    started = time.perf_counter()
    await runtime.set_state("listening", reason="voice_query_started")

    if not transcript:
        if audio_file is None:
            raise HTTPException(status_code=400, detail="audio_file or transcript is required")
        audio_bytes = await audio_file.read()
        try:
            transcript = await runtime.provider.transcribe(
                audio_bytes,
                filename=audio_file.filename or "query.wav",
                content_type=audio_file.content_type or "audio/wav",
            )
            runtime.metrics.observe_asr(True)
        except ProviderError as exc:
            runtime.metrics.observe_asr(False)
            await runtime.set_state("offline_fallback", reason="asr_failed")
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    await runtime.set_state("responding", reason="provider_responding")
    latest_vision = runtime.latest_vision()
    try:
        reply_text = await runtime.provider.chat(
            session_id=session_id,
            transcript=transcript or "",
            latest_vision=latest_vision,
        )
        tts_task = await runtime.provider.synthesize(reply_text)
    except ProviderError as exc:
        await runtime.set_state("offline_fallback", reason="llm_or_tts_failed")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        await runtime.set_state("analyzing", reason="voice_query_done")

    latency_ms = int((time.perf_counter() - started) * 1000)
    runtime.metrics.observe_chat_latency(latency_ms)
    chat_turn = ChatTurn(
        session_id=session_id,
        transcript=transcript or "",
        latest_vision_signals=latest_vision,
        reply_text=reply_text,
        tts_text=tts_task.text,
        latency_ms=latency_ms,
    )
    return VoiceQueryResponse(
        chat_turn=chat_turn,
        tts_task=tts_task,
        disclaimer=settings.disclaimer_text,
    )


@app.websocket("/ws/mirror")
async def ws_mirror(websocket: WebSocket) -> None:
    await runtime.ws.connect(websocket)
    state = await runtime.orchestrator.get_state()
    await websocket.send_json(
        {
            "event": "system_state",
            "payload": {
                "state": state,
                "previous_state": state,
                "reason": "ws_connected",
                "network_ok": runtime.network_ok,
                "cloud_ok": runtime.cloud_ok,
            },
        }
    )
    await websocket.send_json(
        {
            "event": "vision_update",
            "payload": runtime.latest_vision().model_dump(),
        }
    )
    await websocket.send_json(
        {
            "event": "advice_update",
            "payload": [card.model_dump() for card in runtime.latest_advice],
        }
    )
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        await runtime.ws.disconnect(websocket)


@app.get("/video/stream", include_in_schema=False)
async def video_stream() -> StreamingResponse:
    boundary = "frame"

    def generate():
        while True:
            jpeg = runtime.vision_service.get_latest_jpeg()
            yield (
                f"--{boundary}\r\n"
                "Content-Type: image/jpeg\r\n"
                f"Content-Length: {len(jpeg)}\r\n\r\n"
            ).encode("utf-8") + jpeg + b"\r\n"
            time.sleep(0.05)

    return StreamingResponse(
        generate(),
        media_type=f"multipart/x-mixed-replace; boundary={boundary}",
    )

