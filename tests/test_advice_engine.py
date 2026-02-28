from app.config import Settings
from app.models import VisionSignals
from app.rules.advice_engine import AdviceEngine


def test_low_confidence_returns_capture_guidance() -> None:
    engine = AdviceEngine(Settings())
    advice = engine.generate_advice(
        VisionSignals(
            face_detected=True,
            lighting_score=0.4,
            pose_score=0.4,
            base_evenness_score=0.5,
            brow_symmetry_score=0.5,
            lip_overflow_score=0.5,
            confidence=0.2,
        )
    )
    assert len(advice) == 1
    assert "调整光线" in advice[0].message


def test_rule_cards_cover_three_categories() -> None:
    engine = AdviceEngine(Settings())
    advice = engine.generate_advice(
        VisionSignals(
            face_detected=True,
            lighting_score=0.9,
            pose_score=0.9,
            base_evenness_score=0.3,
            brow_symmetry_score=0.7,
            lip_overflow_score=0.3,
            confidence=0.9,
        )
    )
    categories = {card.category for card in advice}
    assert categories == {"base", "brow", "lip"}
    warnings = [card for card in advice if card.level == "warn"]
    assert len(warnings) >= 2

