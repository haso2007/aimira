import pytest

from app.orchestrator import Orchestrator


@pytest.mark.asyncio
async def test_state_transition_and_skip_duplicate() -> None:
    orch = Orchestrator()
    first = await orch.transition("analyzing", reason="boot")
    second = await orch.transition("analyzing", reason="no_change")
    state = await orch.get_state()

    assert first is not None
    assert first.previous_state == "idle"
    assert first.state == "analyzing"
    assert second is None
    assert state == "analyzing"

