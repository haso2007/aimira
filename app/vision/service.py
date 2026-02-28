from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

from app.config import Settings
from app.metrics import MetricStore
from app.models import VisionSignals
from app.vision.analyzer import FaceAnalyzer

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency fallback
    np = None

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency fallback
    cv2 = None


_FALLBACK_JPEG = b"\xff\xd8\xff\xd9"


class VisionService:
    def __init__(self, settings: Settings, metrics: MetricStore) -> None:
        self.settings = settings
        self.metrics = metrics
        self.analyzer = FaceAnalyzer()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._camera: Optional[cv2.VideoCapture] = None
        self._camera_ready = False
        self._latest_signals = VisionSignals()
        self._latest_jpeg = self._placeholder_jpeg()
        self._fps_times: deque[float] = deque(maxlen=30)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="vision-service")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2)
        with self._lock:
            if self._camera is not None:
                self._camera.release()
                self._camera = None
        self.analyzer.close()

    @property
    def camera_ready(self) -> bool:
        with self._lock:
            return self._camera_ready

    def get_latest_signals(self) -> VisionSignals:
        with self._lock:
            return self._latest_signals.model_copy(deep=True)

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return bytes(self._latest_jpeg)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                if cv2 is None or np is None:
                    with self._lock:
                        self._camera_ready = False
                        self._latest_signals = VisionSignals()
                    time.sleep(0.5)
                    continue

                if not self._ensure_camera():
                    time.sleep(0.8)
                    continue

                assert self._camera is not None
                ok, frame = self._camera.read()
                if not ok or frame is None:
                    with self._lock:
                        self._camera_ready = False
                    time.sleep(0.05)
                    continue

                frame = cv2.resize(
                    frame,
                    (self.settings.camera_width, self.settings.camera_height),
                    interpolation=cv2.INTER_AREA,
                )
                analyzed = self.analyzer.analyze(frame)
                jpeg = self._to_jpeg(frame)

                now = time.time()
                self._fps_times.append(now)
                fps = self._estimate_fps()
                self.metrics.observe_vision_fps(fps)

                with self._lock:
                    self._latest_signals = analyzed.signals
                    self._latest_jpeg = jpeg
                    self._camera_ready = True
            except Exception:  # noqa: BLE001
                self.metrics.increment_crash()
                with self._lock:
                    self._camera_ready = False
                time.sleep(0.2)

        with self._lock:
            if self._camera is not None:
                self._camera.release()
                self._camera = None

    def _ensure_camera(self) -> bool:
        if cv2 is None or np is None:
            return False
        with self._lock:
            if self._camera is not None and self._camera.isOpened():
                return True
            self._camera = cv2.VideoCapture(self.settings.camera_index)
            self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.camera_width)
            self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.camera_height)
            self._camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._camera_ready = bool(self._camera and self._camera.isOpened())
            return self._camera_ready

    def _estimate_fps(self) -> float:
        if len(self._fps_times) < 2:
            return 0.0
        elapsed = self._fps_times[-1] - self._fps_times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._fps_times) - 1) / elapsed

    def _to_jpeg(self, frame: np.ndarray) -> bytes:
        if cv2 is None or np is None:
            return _FALLBACK_JPEG
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return self._placeholder_jpeg()
        return encoded.tobytes()

    def _placeholder_jpeg(self) -> bytes:
        if cv2 is None or np is None:
            return _FALLBACK_JPEG
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :] = (38, 32, 26)
        cv2.putText(
            frame,
            "Aimira Smart Mirror",
            (100, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            return _FALLBACK_JPEG
        return encoded.tobytes()
