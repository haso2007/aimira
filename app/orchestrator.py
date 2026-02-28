from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from app.models import SystemState


@dataclass
class StateTransition:
    state: SystemState
    previous_state: SystemState
    reason: str
    at_iso: str


class Orchestrator:
    def __init__(self) -> None:
        self._state: SystemState = "idle"
        self._lock = asyncio.Lock()

    async def get_state(self) -> SystemState:
        async with self._lock:
            return self._state

    async def transition(
        self,
        new_state: SystemState,
        reason: str = "",
    ) -> Optional[StateTransition]:
        async with self._lock:
            if new_state == self._state:
                return None

            transition = StateTransition(
                state=new_state,
                previous_state=self._state,
                reason=reason,
                at_iso=datetime.now(tz=timezone.utc).isoformat(),
            )
            self._state = new_state
            return transition

