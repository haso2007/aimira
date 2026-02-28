from __future__ import annotations

import asyncio
import uuid
from contextlib import suppress
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlparse

import httpx

from app.config import Settings
from app.metrics import MetricStore
from app.models import AdviceCard, SystemState, VisionSignals
from app.orchestrator import Orchestrator, StateTransition
from app.providers import AIProvider, build_provider
from app.rules.advice_engine import AdviceEngine
from app.vision.service import VisionService
from app.ws_manager import WebSocketManager


class AppRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.metrics = MetricStore()
        self.orchestrator = Orchestrator()
        self.ws = WebSocketManager()
        self.provider: AIProvider = build_provider(settings)
        self.vision_service = VisionService(settings, self.metrics)
        self.advice_engine = AdviceEngine(settings)

        self.network_ok = False
        self.cloud_ok = False
        self.latest_advice: list[AdviceCard] = []
        self._latest_vision = VisionSignals()
        self._tasks: list[asyncio.Task] = []
        self._running = False
        self._sessions: dict[str, str] = {}
        self._session_lock = asyncio.Lock()

    async def startup(self) -> None:
        self._running = True
        self.vision_service.start()
        await self.refresh_cloud_status()
        await self.set_state("analyzing", reason="startup")
        self._tasks = [
            asyncio.create_task(self._vision_emit_loop(), name="vision-emit-loop"),
            asyncio.create_task(self._advice_emit_loop(), name="advice-emit-loop"),
            asyncio.create_task(self._cloud_monitor_loop(), name="cloud-monitor-loop"),
        ]

    async def shutdown(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        self.vision_service.stop()
        await self.set_state("idle", reason="shutdown")

    async def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        async with self._session_lock:
            self._sessions[session_id] = datetime.now(tz=timezone.utc).isoformat()
        return session_id

    async def end_session(self, session_id: str) -> bool:
        async with self._session_lock:
            existed = session_id in self._sessions
            self._sessions.pop(session_id, None)
        return existed

    async def has_session(self, session_id: str) -> bool:
        async with self._session_lock:
            return session_id in self._sessions

    async def set_state(self, state: SystemState, reason: str = "") -> None:
        transition = await self.orchestrator.transition(state, reason=reason)
        if transition is not None:
            await self._broadcast_state(transition)

    async def refresh_cloud_status(self) -> None:
        self.network_ok = await self._check_network()
        if self.network_ok:
            self.cloud_ok = await self.provider.is_ready()
        else:
            self.cloud_ok = False

    async def _broadcast_state(self, transition: StateTransition) -> None:
        await self.ws.broadcast(
            "system_state",
            {
                "state": transition.state,
                "previous_state": transition.previous_state,
                "reason": transition.reason,
                "at_iso": transition.at_iso,
                "network_ok": self.network_ok,
                "cloud_ok": self.cloud_ok,
            },
        )

    async def _vision_emit_loop(self) -> None:
        interval = self.settings.vision_emit_ms / 1000.0
        while self._running:
            self._latest_vision = self.vision_service.get_latest_signals()
            await self.ws.broadcast("vision_update", self._latest_vision.model_dump())
            await asyncio.sleep(interval)

    async def _advice_emit_loop(self) -> None:
        interval = self.settings.advice_emit_ms / 1000.0
        while self._running:
            self._latest_vision = self.vision_service.get_latest_signals()
            self.latest_advice = self.advice_engine.generate_advice(self._latest_vision)
            self.metrics.increment_advice_emit()
            await self.ws.broadcast(
                "advice_update",
                [card.model_dump() for card in self.latest_advice],
            )
            await asyncio.sleep(interval)

    async def _cloud_monitor_loop(self) -> None:
        while self._running:
            before = (self.network_ok, self.cloud_ok)
            await self.refresh_cloud_status()
            after = (self.network_ok, self.cloud_ok)
            current_state = await self.orchestrator.get_state()

            if not all(after):
                if current_state not in {"listening", "responding"}:
                    await self.set_state("offline_fallback", reason="network_or_cloud_unavailable")
            else:
                if current_state == "offline_fallback":
                    await self.set_state("analyzing", reason="network_and_cloud_restored")

            if before != after:
                # Re-broadcast state when cloud health changes.
                state = await self.orchestrator.get_state()
                await self.ws.broadcast(
                    "system_state",
                    {
                        "state": state,
                        "previous_state": state,
                        "reason": "cloud_status_changed",
                        "at_iso": datetime.now(tz=timezone.utc).isoformat(),
                        "network_ok": self.network_ok,
                        "cloud_ok": self.cloud_ok,
                    },
                )

            await asyncio.sleep(self.settings.cloud_check_interval_sec)

    async def _check_network(self) -> bool:
        parsed = urlparse(self.settings.qwen_base_url)
        if not parsed.scheme or not parsed.netloc:
            return False
        target = f"{parsed.scheme}://{parsed.netloc}"
        try:
            async with httpx.AsyncClient(timeout=self.settings.cloud_timeout_sec) as client:
                response = await client.get(target)
            return response.status_code < 500
        except httpx.HTTPError:
            return False

    def latest_vision(self) -> VisionSignals:
        return self._latest_vision.model_copy(deep=True)

