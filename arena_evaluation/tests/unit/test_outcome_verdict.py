"""The runtime's terminal verdict of one episode: NO_TASK is neither a success nor a failure."""

from __future__ import annotations

import pytest

from arena_evaluation.processing.outcome import NO_TASK, NO_TASK_OUTCOME_STATE, UNRESOLVED, outcome_verdict


@pytest.mark.parametrize(
    ("outcome_state", "outcome_info", "verdict"),
    [
        (2, "", ("GOAL_REACHED", True)),
        (3, "timeout", ("FAILED", False)),
        (3, "collision", ("COLLISION", False)),
        (4, "reset", ("CANCELLED", False)),
        (5, "", ("FATAL", False)),
        (6, "no robot task", (NO_TASK, None)),
        (1, "", (UNRESOLVED, False)),
        (None, None, (UNRESOLVED, False)),
    ],
)
def test_outcome_verdict(outcome_state: int | None, outcome_info: str | None, verdict: tuple[str, bool | None]) -> None:
    assert outcome_verdict(outcome_state, outcome_info) == verdict


def test_no_task_matches_the_runtime_message() -> None:
    msg = pytest.importorskip("arena_runtime_msgs.msg")
    assert msg.EpisodeRecord.NO_TASK == NO_TASK_OUTCOME_STATE


def test_no_task_is_an_evaluated_result_of_the_episode_facts() -> None:
    from arena_evaluation.storage.contracts import _EVALUATED_EPISODE_RESULTS

    assert NO_TASK in _EVALUATED_EPISODE_RESULTS
