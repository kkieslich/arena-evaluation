"""Episode `.mcap` -> `.rrd` replay conversions as background jobs: one per episode, in a child process, polled for progress."""

from __future__ import annotations

import collections
import dataclasses
import pathlib
import subprocess
import sys
import threading
import time
import typing
import urllib.parse
import uuid

from .rerun_proxy import ControlError, resolve_episode_dir

PROGRESS_PREFIX = "progress "
_TAIL_LINES = 20


def converter_commands(episode_dir: pathlib.Path) -> list[list[str]]:
    """The `mcap_to_rrd` invocations to try in order, each printing `progress <fraction>` lines and the `.rrd` path last."""
    module = [sys.executable, "-m", "rerun_utils.scripts.mcap_to_rrd", str(episode_dir), "--progress"]
    return [module, ["ros2", "run", "rerun_utils", "mcap_to_rrd", str(episode_dir), "--progress"]]


@dataclasses.dataclass
class ReplayJob:
    """One conversion of an episode's recording; `state` is running, done or failed."""

    run_id: str
    episode: str
    job_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: str = "running"
    progress: float = 0.0
    started_at: float = dataclasses.field(default_factory=time.time)
    finished_at: float | None = None
    rrd: pathlib.Path | None = None
    error: str | None = None
    hint: str | None = None
    proc: subprocess.Popen[str] | None = dataclasses.field(default=None, repr=False)

    def payload(self) -> dict[str, typing.Any]:
        quoted_run, quoted_ep = urllib.parse.quote(self.run_id, safe=""), urllib.parse.quote(self.episode, safe="")
        done = self.state == "done" and self.rrd is not None
        return {
            "job_id": self.job_id,
            "episode": self.episode,
            "state": self.state,
            "progress": round(self.progress, 4),
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 1),
            "size_bytes": self.rrd.stat().st_size if done and self.rrd is not None and self.rrd.is_file() else None,
            "rrd_path": f"/api/runs/{quoted_run}/episodes/{quoted_ep}/replay.rrd",
            "viewer_path": "/api/rerun/viewer/",
            "error": self.error,
            "hint": self.hint,
        }


class ReplayJobs:
    """The dashboard's replay conversions, keyed by episode folder: a second request joins the running job."""

    def __init__(self, commands: typing.Callable[[pathlib.Path], list[list[str]]] = converter_commands) -> None:
        self._commands = commands
        self._lock = threading.Lock()
        self._jobs: dict[pathlib.Path, ReplayJob] = {}

    def start(self, run_dir: pathlib.Path, episode_token: str) -> ReplayJob:
        """The running job for this episode, or a new one (a cached `.rrd` makes it finish at once)."""
        ep_dir = resolve_episode_dir(run_dir, episode_token)
        with self._lock:
            job = self._jobs.get(ep_dir)
            if job is not None and job.state == "running":
                return job
            job = ReplayJob(run_id=run_dir.name, episode=ep_dir.name)
            self._jobs[ep_dir] = job
        threading.Thread(target=self._run, args=(job, ep_dir), name=f"replay-{ep_dir.name}", daemon=True).start()
        return job

    def status(self, run_dir: pathlib.Path, episode_token: str) -> dict[str, typing.Any]:
        ep_dir = resolve_episode_dir(run_dir, episode_token)
        with self._lock:
            job = self._jobs.get(ep_dir)
        if job is None:
            return ReplayJob(run_id=run_dir.name, episode=ep_dir.name, state="none").payload()
        return job.payload()

    def finished_rrd(self, run_dir: pathlib.Path, episode_token: str) -> pathlib.Path:
        """The `.rrd` of this episode's finished job; never converts, so a request for it cannot block."""
        ep_dir = resolve_episode_dir(run_dir, episode_token)
        with self._lock:
            job = self._jobs.get(ep_dir)
        if job is None or job.state == "failed":
            raise ControlError(409, f"{ep_dir.name} has no converted replay", f"POST .../episodes/{ep_dir.name}/replay converts it")
        if job.state == "running":
            raise ControlError(409, f"{ep_dir.name} is still converting ({job.progress:.0%})", "poll .../replay/status until it is done")
        if job.rrd is None or not job.rrd.is_file():
            raise ControlError(409, f"the replay of {ep_dir.name} is gone", f"POST .../episodes/{ep_dir.name}/replay converts it again")
        return job.rrd

    def close(self) -> None:
        with self._lock:
            procs = [job.proc for job in self._jobs.values() if job.proc is not None]
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()

    def _run(self, job: ReplayJob, ep_dir: pathlib.Path) -> None:
        last_error = "mcap_to_rrd unavailable"
        for argv in self._commands(ep_dir):
            tail: collections.deque[str] = collections.deque(maxlen=_TAIL_LINES)
            try:
                proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            except FileNotFoundError as exc:
                last_error = str(exc)
                continue
            job.proc = proc
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if line.startswith(PROGRESS_PREFIX):
                    try:
                        job.progress = max(job.progress, min(float(line[len(PROGRESS_PREFIX) :]), 1.0))
                    except ValueError:
                        tail.append(line)
                elif line:
                    tail.append(line)
            code = proc.wait()
            out = pathlib.Path(tail[-1]) if tail else None
            if code == 0 and out is not None and out.is_file():
                job.rrd, job.progress, job.state = out, 1.0, "done"
                job.finished_at = time.time()
                return
            last_error = (tail[-1] if tail else "") or f"exit code {code}"
            if not any("No module named" in line for line in tail):
                break
        job.error = f"cannot build the Rerun replay of {ep_dir.name}: {last_error}"
        job.hint = "check that rerun_utils is installed and the episode's .mcap is intact"
        job.state = "failed"
        job.finished_at = time.time()
