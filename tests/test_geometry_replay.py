"""Check the deployment gate against both independent offline reference events."""

import pytest

from demos.geometry.crossing import replay


@pytest.mark.parametrize("task,frame", [(1, 861), (7, 502)])
def test_geometric_event(task: int, frame: int) -> None:
    """Replay whole detector sequences, including all frames after confirmation."""
    assert replay(task) == frame
