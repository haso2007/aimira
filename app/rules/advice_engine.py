from __future__ import annotations

import uuid
from typing import List, Literal

from app.config import Settings
from app.models import AdviceCard, VisionSignals


class AdviceEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate_advice(self, signals: VisionSignals) -> List[AdviceCard]:
        if not signals.face_detected or signals.confidence < self.settings.confidence_gate:
            return [
                self._card(
                    category="base",
                    level="info",
                    message="请靠近镜面并调整光线，确保面部完整入镜。",
                    action_step="把脸部移动到取景框中央，光线从正前方照射。",
                )
            ]

        cards: list[AdviceCard] = []
        cards.append(self._base_card(signals.base_evenness_score))
        cards.append(self._brow_card(signals.brow_symmetry_score))
        cards.append(self._lip_card(signals.lip_overflow_score))
        return cards

    def _base_card(self, score: float) -> AdviceCard:
        if score < self.settings.base_evenness_threshold:
            return self._card(
                category="base",
                level="warn",
                message="底妆略不均匀，双颊与额头存在色块差异。",
                action_step="先用海绵轻拍鼻翼和颧骨，再向外推开过渡。",
            )
        return self._card(
            category="base",
            level="info",
            message="底妆均匀度不错，可以进入眉部修整。",
            action_step="保持轻拍手法，避免来回擦拭导致起皮。",
        )

    def _brow_card(self, score: float) -> AdviceCard:
        if score < self.settings.brow_symmetry_threshold:
            return self._card(
                category="brow",
                level="warn",
                message="两侧眉形存在高低差，眉尾角度不一致。",
                action_step="先补低的一侧眉峰，再用螺旋刷轻扫眉尾对齐。",
            )
        return self._card(
            category="brow",
            level="info",
            message="眉形对称度良好，可以进入唇妆步骤。",
            action_step="眉头保留自然毛流，避免眉头过实。",
        )

    def _lip_card(self, score: float) -> AdviceCard:
        if score < self.settings.lip_overflow_threshold:
            return self._card(
                category="lip",
                level="warn",
                message="口红边缘有轻微越界。",
                action_step="用棉签沿唇峰向嘴角收口，再补涂中心提亮。",
            )
        return self._card(
            category="lip",
            level="info",
            message="唇线控制稳定，整体妆面已完成主要步骤。",
            action_step="可在下唇中央叠加少量高光提升立体感。",
        )

    def _card(
        self,
        category: Literal["base", "brow", "lip"],
        level: Literal["info", "warn"],
        message: str,
        action_step: str,
        ttl_ms: int = 3000,
    ) -> AdviceCard:
        return AdviceCard(
            id=str(uuid.uuid4()),
            category=category,
            level=level,
            message=message,
            action_step=action_step,
            ttl_ms=ttl_ms,
        )
