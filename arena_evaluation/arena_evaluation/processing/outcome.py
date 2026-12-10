"""The runtime's terminal verdict of one episode: the single owner of its result and success."""

from __future__ import annotations

from typing import Final

#: arena_runtime_msgs/msg/EpisodeRecord.NO_TASK: the episode ran its full budget with no robot task to finish (a parked
#: robot in a crowd-only run), neither a success nor a failure.
NO_TASK_OUTCOME_STATE: Final[int] = 6
NO_TASK: Final[str] = "NO_TASK"

# arena_runtime_msgs/msg/EpisodeRecord outcome_state values; QUEUED and RUNNING are never resolved.
_VERDICTS: Final[dict[int, tuple[str, bool | None]]] = {
    2: ("GOAL_REACHED", True),
    3: ("FAILED", False),
    4: ("CANCELLED", False),
    5: ("FATAL", False),
    NO_TASK_OUTCOME_STATE: (NO_TASK, None),
}
UNRESOLVED: Final[str] = "UNRESOLVED"


def outcome_verdict(outcome_state: int | None, outcome_info: str | None) -> tuple[str, bool | None]:
    """(result, success) the runtime recorded; a state it never resolved is UNRESOLVED and no success, a NO_TASK episode
    has no success to judge (None), so success rates leave it out."""
    if outcome_info == "collision":
        return "COLLISION", False
    if outcome_state is None:
        return UNRESOLVED, False
    return _VERDICTS.get(outcome_state, (UNRESOLVED, False))
