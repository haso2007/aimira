from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.models import VisionSignals

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency fallback
    np = None

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency fallback
    cv2 = None

try:
    import mediapipe as mp  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency fallback
    mp = None


_LEFT_BROW = [70, 63, 105, 66, 107]
_RIGHT_BROW = [336, 296, 334, 293, 300]
_LIPS_OUTER = [
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,
    291,
    308,
    324,
    318,
    402,
    317,
    14,
    87,
    178,
    88,
    95,
    185,
    40,
    39,
    37,
    0,
    267,
    269,
    270,
    409,
    415,
    310,
    311,
    312,
    13,
    82,
    81,
    42,
    183,
    78,
]

_LEFT_EYE = [33, 133]
_RIGHT_EYE = [362, 263]
_NOSE_TIP = 1
_CHIN = 152
_FOREHEAD = 10
_CHEEKS = [234, 454]


@dataclass
class AnalyzeResult:
    signals: VisionSignals
    face_landmarks_px: Optional[np.ndarray] = None


class FaceAnalyzer:
    def __init__(self) -> None:
        self._cv_ready = cv2 is not None and np is not None
        self._mesh = None
        if self._cv_ready and mp is not None:
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

        self._haar = None
        if self._cv_ready:
            self._haar = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

    def close(self) -> None:
        if self._mesh is not None:
            self._mesh.close()

    def analyze(self, frame_bgr: np.ndarray) -> AnalyzeResult:
        if not self._cv_ready:
            return AnalyzeResult(signals=VisionSignals())
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        lighting_score = self._lighting_score(gray)

        if self._mesh is not None:
            result = self._mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if result.multi_face_landmarks:
                h, w = frame_bgr.shape[:2]
                landmarks = result.multi_face_landmarks[0].landmark
                points = np.array([(int(lm.x * w), int(lm.y * h)) for lm in landmarks])
                pose_score = self._pose_score(points)
                base_score = self._base_evenness_score(gray, points)
                brow_score = self._brow_symmetry_score(points)
                lip_score = self._lip_overflow_score(frame_bgr, points)
                confidence = float(
                    np.clip(
                        0.35 * lighting_score
                        + 0.25 * pose_score
                        + 0.2 * base_score
                        + 0.1 * brow_score
                        + 0.1 * lip_score,
                        0.0,
                        1.0,
                    )
                )
                return AnalyzeResult(
                    signals=VisionSignals(
                        face_detected=True,
                        lighting_score=round(lighting_score, 3),
                        pose_score=round(pose_score, 3),
                        base_evenness_score=round(base_score, 3),
                        brow_symmetry_score=round(brow_score, 3),
                        lip_overflow_score=round(lip_score, 3),
                        confidence=round(confidence, 3),
                    ),
                    face_landmarks_px=points,
                )

        return AnalyzeResult(signals=self._fallback_signals(gray, lighting_score))

    def _fallback_signals(self, gray: np.ndarray, lighting_score: float) -> VisionSignals:
        faces = (
            self._haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
            if self._haar is not None
            else []
        )
        face_detected = len(faces) > 0
        confidence = lighting_score * (0.6 if face_detected else 0.2)
        default_score = 0.5 if face_detected else 0.0
        return VisionSignals(
            face_detected=face_detected,
            lighting_score=round(lighting_score, 3),
            pose_score=default_score,
            base_evenness_score=default_score,
            brow_symmetry_score=default_score,
            lip_overflow_score=default_score,
            confidence=round(confidence, 3),
        )

    def _lighting_score(self, gray: np.ndarray) -> float:
        mean = float(np.mean(gray) / 255.0)
        target = 0.55
        return float(np.clip(1.0 - abs(mean - target) / target, 0.0, 1.0))

    def _pose_score(self, points: np.ndarray) -> float:
        face_size = max(1.0, float(np.linalg.norm(points[_FOREHEAD] - points[_CHIN])))
        left_eye = np.mean(points[_LEFT_EYE], axis=0)
        right_eye = np.mean(points[_RIGHT_EYE], axis=0)
        eye_mid = (left_eye + right_eye) / 2.0
        nose = points[_NOSE_TIP]

        roll = abs(left_eye[1] - right_eye[1]) / face_size
        yaw = abs(nose[0] - eye_mid[0]) / face_size
        penalty = min(1.0, roll * 2.5 + yaw * 2.2)
        return float(np.clip(1.0 - penalty, 0.0, 1.0))

    def _base_evenness_score(self, gray: np.ndarray, points: np.ndarray) -> float:
        face_size = max(20.0, float(np.linalg.norm(points[_FOREHEAD] - points[_CHIN])))
        patch = int(face_size * 0.1)
        patches = [self._extract_patch(gray, points[idx], patch) for idx in (_FOREHEAD, *_CHEEKS)]
        std_values = [float(np.std(p)) for p in patches if p.size > 0]
        if not std_values:
            return 0.0
        texture_std = float(np.mean(std_values))
        return float(np.clip(1.0 - texture_std / 45.0, 0.0, 1.0))

    def _brow_symmetry_score(self, points: np.ndarray) -> float:
        face_size = max(1.0, float(np.linalg.norm(points[_FOREHEAD] - points[_CHIN])))
        left = points[_LEFT_BROW]
        right = points[_RIGHT_BROW]

        left_avg_y = float(np.mean(left[:, 1]))
        right_avg_y = float(np.mean(right[:, 1]))
        y_gap = abs(left_avg_y - right_avg_y) / face_size

        left_angle = np.arctan2(left[-1, 1] - left[0, 1], left[-1, 0] - left[0, 0] + 1e-6)
        right_angle = np.arctan2(
            right[-1, 1] - right[0, 1], right[-1, 0] - right[0, 0] + 1e-6
        )
        angle_gap = abs(left_angle - right_angle) / np.pi

        penalty = min(1.0, y_gap * 6.0 + angle_gap * 1.8)
        return float(np.clip(1.0 - penalty, 0.0, 1.0))

    def _lip_overflow_score(self, frame_bgr: np.ndarray, points: np.ndarray) -> float:
        h, w = frame_bgr.shape[:2]
        lip_pts = points[_LIPS_OUTER]
        lip_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(lip_mask, [lip_pts], 255)

        kernel = np.ones((13, 13), dtype=np.uint8)
        expanded = cv2.dilate(lip_mask, kernel, iterations=1)
        ring = cv2.subtract(expanded, lip_mask)
        ring_area = int(np.count_nonzero(ring))
        if ring_area <= 0:
            return 0.0

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1] / 255.0
        high_sat_outside = np.logical_and(ring > 0, sat > 0.55)
        ratio = float(np.count_nonzero(high_sat_outside) / ring_area)
        return float(np.clip(1.0 - ratio * 2.2, 0.0, 1.0))

    def _extract_patch(self, gray: np.ndarray, center_xy: np.ndarray, size: int) -> np.ndarray:
        x, y = int(center_xy[0]), int(center_xy[1])
        half = max(2, size // 2)
        x1, x2 = max(0, x - half), min(gray.shape[1], x + half)
        y1, y2 = max(0, y - half), min(gray.shape[0], y + half)
        return gray[y1:y2, x1:x2]
