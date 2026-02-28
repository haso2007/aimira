from __future__ import annotations

from app.models import TTSResult, VisionSignals
from app.providers.base import AIProvider


class MockProvider(AIProvider):
    name = "mock"

    async def is_ready(self) -> bool:
        return True

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "query.wav",
        content_type: str = "audio/wav",
    ) -> str:
        if not audio_bytes:
            return "我想要一个通勤淡妆建议。"
        return "请根据我现在的妆面，给我下一步建议。"

    async def chat(
        self,
        *,
        session_id: str,
        transcript: str,
        latest_vision: VisionSignals,
    ) -> str:
        if latest_vision.confidence < 0.45:
            return "我还看不清你的妆面，请再靠近一点并把正面光打开。"

        tips = []
        if latest_vision.base_evenness_score < 0.55:
            tips.append("先修底妆不均匀区域")
        if latest_vision.brow_symmetry_score < 0.58:
            tips.append("再调整左右眉尾高度")
        if latest_vision.lip_overflow_score < 0.62:
            tips.append("最后收口唇线边缘")

        if not tips:
            return "当前妆面整体稳定，可以补一点腮红和定妆喷雾完成通勤妆。"
        return "建议顺序：" + "，".join(tips) + "。"

    async def synthesize(self, text: str) -> TTSResult:
        return TTSResult(text=text, audio_base64=None, mime_type=None, provider=self.name)

