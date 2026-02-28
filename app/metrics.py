from __future__ import annotations

import statistics
from collections import deque
from threading import Lock


class MetricStore:
    def __init__(self) -> None:
        self._lock = Lock()
        self._chat_latencies_ms: deque[int] = deque(maxlen=500)
        self._vision_fps_samples: deque[float] = deque(maxlen=300)
        self._asr_success = 0
        self._asr_total = 0
        self._advice_emit_count = 0
        self._crash_count = 0

    def observe_chat_latency(self, latency_ms: int) -> None:
        with self._lock:
            self._chat_latencies_ms.append(latency_ms)

    def observe_vision_fps(self, fps: float) -> None:
        with self._lock:
            self._vision_fps_samples.append(fps)

    def observe_asr(self, success: bool) -> None:
        with self._lock:
            self._asr_total += 1
            if success:
                self._asr_success += 1

    def increment_advice_emit(self) -> None:
        with self._lock:
            self._advice_emit_count += 1

    def increment_crash(self) -> None:
        with self._lock:
            self._crash_count += 1

    def _percentile_95(self, values: list[int]) -> int:
        if not values:
            return 0
        ordered = sorted(values)
        idx = int(len(ordered) * 0.95) - 1
        idx = max(0, min(idx, len(ordered) - 1))
        return ordered[idx]

    def snapshot(self) -> dict:
        with self._lock:
            chat_values = list(self._chat_latencies_ms)
            fps_values = list(self._vision_fps_samples)
            asr_rate = (self._asr_success / self._asr_total) if self._asr_total else 0.0
            return {
                "vision_fps": round(statistics.mean(fps_values), 2) if fps_values else 0.0,
                "p95_chat_latency_ms": self._percentile_95(chat_values),
                "asr_success_rate": round(asr_rate, 3),
                "advice_emit_rate": self._advice_emit_count,
                "crash_count": self._crash_count,
            }

