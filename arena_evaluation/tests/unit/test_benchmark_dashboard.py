"""Live benchmark dashboard: live.json from the progress display, run detail, HTTP API, events, port reuse and child lifetime."""

from __future__ import annotations

import datetime
import http.client
import json
import logging
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator

import pytest
import yaml
from arena_runtime.env.task_layer import encode_modes

from arena_evaluation.benchmark import dashboard, runner
from arena_evaluation.benchmark.progress_display import BenchmarkProgressDisplay
from arena_evaluation.benchmark.runner import cli_main
from arena_evaluation.benchmark.state import Manifest, RunDir
from arena_evaluation.benchmark.step import StepErrorKind, StepResult

SUITE = "{stages: [{name: s1, episodes: 1, robot: jackal, map: map_empty, tm_robots: random, tm_obstacles: random}]}"
RUN_ID = "20261106-120000-basic-basic"


def _manifest(created_at: str) -> Manifest:
    stage = {"name": "s1", "episodes": 2, "robot": "jackal", "map": "map_empty"}
    return Manifest(
        run_id=RUN_ID,
        created_at=created_at,
        arena_git_sha=None,
        arena_git_dirty=False,
        cli_args=[],
        env_n=2,
        headless=True,
        config_hash="0" * 40,
        simulator="flatsim",
        scale_episodes=1.0,
        suite_name="basic",
        contest_name="basic",
        suite={"stages": [stage]},
        contest=[{"name": "dwb"}, {"name": "mppi"}, {"name": "teb"}],
        steps=[
            {
                "key": f"{name}/s1",
                "contestant": {"name": name},
                "stage": stage,
                "episodes_planned": 2,
            }
            for name in ("dwb", "mppi", "teb")
        ],
    )


def _record(outcome: int, info: str = "") -> types.SimpleNamespace:
    return types.SimpleNamespace(
        world="map_empty",
        seed=1,
        modes=encode_modes({"robots": ["random"], "obstacles": ["random"], "modules": []}),
        robots=["jackal"],
        outcome_state=outcome,
        outcome_info=info,
        params=[],
        goal_dist_start=5.0,
        goal_dist_min=0.2,
        path_length=5.5,
        integrity=[],
    )


@pytest.fixture
def run_dir(tmp_path: pathlib.Path) -> RunDir:
    run = RunDir.create(
        tmp_path,
        RUN_ID,
        _manifest((datetime.datetime.now(tz=datetime.UTC) - datetime.timedelta(hours=1)).isoformat()),
    )
    run.state.write(
        {
            "dwb/s1": StepResult(
                key="dwb/s1",
                status="ok",
                env_id=0,
                started_at=1.0,
                ended_at=2.0,
                error_kind=None,
                error_detail=None,
                episodes_run=2,
                episodes_total=2,
            ),
            "mppi/s1": StepResult(
                key="mppi/s1",
                status="failed",
                env_id=1,
                started_at=1.0,
                ended_at=2.0,
                error_kind=StepErrorKind.ENV_SETUP,
                error_detail="spawn timed out",
                episodes_total=2,
            ),
        }
    )
    now = datetime.datetime.now(tz=datetime.UTC)
    for episode_id, outcome in ((0, 2), (1, 3)):
        run.progress.append(
            ts_iso=(now - datetime.timedelta(seconds=30 - episode_id)).isoformat(),
            run_id=RUN_ID,
            step_key="dwb/s1",
            contestant="dwb",
            stage="s1",
            env_id=0,
            episode_id=episode_id,
            episode_record=_record(outcome, "collision" if outcome == 3 else ""),
            started_at=0.0,
            ended_at=4.0,
        )
    run.progress.close()
    run.log_path.write_text("line one\nline two\nline three\n")
    return run


def _live(run: RunDir, updated_at: float, finished: bool = False) -> None:
    run.live_path.write_text(
        json.dumps(
            {
                "run_id": RUN_ID,
                "lane": None,
                "pid": os.getpid(),
                "updated_at": updated_at,
                "started_at": updated_at - 60,
                "finished": finished,
                "sim_time": 12.5,
                "env_n": 2,
                "total_steps": 3,
                "steps": {"completed": 2},
                "slots": [],
            }
        )
    )


@pytest.fixture
def server(run_dir: RunDir) -> Iterator[dashboard.DashboardServer]:
    srv = dashboard.DashboardServer(("127.0.0.1", 0), run_dir.path.parent)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join()


def _get(srv: dashboard.DashboardServer, path: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}{path}", timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_progress_display_writes_live_slots_and_a_finished_snapshot(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("ROS_DOMAIN_ID", "17")
    live = tmp_path / "live.p1.json"
    display = BenchmarkProgressDisplay(
        "t",
        total_steps=4,
        env_n=2,
        run_id=RUN_ID,
        sim_now=lambda: 42.0,
        live_path=live,
        lane="p1",
    )
    with display:
        display.update_slot(
            0,
            env_id=3,
            contestant="dwb",
            stage="s1",
            step_key="dwb/s1",
            ep_idx=0,
            ep_total=2,
            sim_start=40.0,
        )
        running = json.loads(live.read_text())
        display.log_step_completed("dwb/s1", "ok", "dwb", "s1", 2, 2, 0, 1.0)
        display.clear_slot(0)
        cleared = json.loads(live.read_text())
    finished = json.loads(live.read_text())

    assert running["lane"] == "p1" and running["ros_domain_id"] == 17 and running["pid"] == os.getpid() and running["sim_time"] == 42.0 and not running["finished"]
    assert running["slots"] == [
        {
            "slot": 0,
            "env_id": 3,
            "ns": "/env_3",
            "contestant": "dwb",
            "stage": "s1",
            "step_key": "dwb/s1",
            "ep_idx": 0,
            "ep_total": 2,
            "state": "RUNNING",
            "started_at": running["slots"][0]["started_at"],
            "sim_start": 40.0,
        }
    ]
    assert cleared["slots"] == [] and cleared["steps"]["ok"] == 1
    assert finished["finished"] and finished["slots"] == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["live.p1.json"]


def test_progress_display_heartbeat_refreshes_live_json(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("arena_evaluation.benchmark.progress_display.LIVE_HEARTBEAT_S", 0.05)
    live = tmp_path / "live.json"
    with BenchmarkProgressDisplay("t", total_steps=1, env_n=1, run_id=RUN_ID, live_path=live):
        first = json.loads(live.read_text())["updated_at"]
        deadline = time.time() + 5
        while json.loads(live.read_text())["updated_at"] == first and time.time() < deadline:
            time.sleep(0.02)
        assert json.loads(live.read_text())["updated_at"] > first


def test_a_step_busy_in_a_live_lane_shows_in_progress_until_the_state_records_it(
    run_dir: RunDir,
):
    slot = {
        "slot": 0,
        "env_id": 4,
        "contestant": "teb",
        "stage": "s1",
        "step_key": "teb/s1",
        "ep_idx": 0,
        "ep_total": 2,
        "state": "RUNNING",
        "started_at": time.time(),
        "sim_start": 1.0,
    }
    done = slot | {"slot": 1, "contestant": "dwb", "step_key": "dwb/s1"}
    _live(run_dir, time.time())
    run_dir.live_path.write_text(json.dumps(json.loads(run_dir.live_path.read_text()) | {"slots": [slot, done]}))
    detail = dashboard.run_detail(run_dir.path)

    assert [(c["key"], c["status"], c["env_id"]) for c in detail["grid"]] == [
        ("dwb/s1", "ok", 0),
        ("mppi/s1", "failed", 1),
        ("teb/s1", "in_progress", 4),
    ]
    assert detail["steps"] == {
        "ok": 1,
        "partial": 0,
        "failed": 1,
        "skipped": 0,
        "in_progress": 1,
        "pending": 0,
    }


def test_unreadable_manifest_is_a_run_status_error(tmp_path: pathlib.Path):
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "manifest.yaml").write_text("run_id: [unclosed\n")
    with pytest.raises(dashboard.RunStatusError, match="has no readable manifest.yaml"):
        dashboard.run_status(tmp_path / "broken")


def test_progress_filters_to_one_step(server: dashboard.DashboardServer, run_dir: RunDir):
    rows = json.loads(_get(server, f"/api/runs/{RUN_ID}/progress?step=dwb/s1")[1])
    none = json.loads(_get(server, f"/api/runs/{RUN_ID}/progress?step=mppi/s1")[1])
    assert rows["n_rows"] == 2 and {row["step_key"] for row in rows["rows"]} == {"dwb/s1"}
    assert none == {"n_rows": 0, "rows": []}


def test_api_serves_identity_runs_detail_live_progress_log_and_page(server: dashboard.DashboardServer, run_dir: RunDir):
    _live(run_dir, time.time())
    base = f"/api/runs/{RUN_ID}"

    identity = json.loads(_get(server, "/api/identity")[1])
    runs = json.loads(_get(server, "/api/runs")[1])["runs"]
    detail = json.loads(_get(server, base)[1])
    live = json.loads(_get(server, f"{base}/live")[1])["live"]
    progress = json.loads(_get(server, f"{base}/progress?last=1")[1])
    logs = json.loads(_get(server, f"{base}/log?tail=2")[1])["logs"]
    status, page = _get(server, f"/runs/{RUN_ID}")

    assert identity["app"] == dashboard.APP and identity["data_root"] == str(run_dir.path.parent.resolve())
    assert [(r["run_id"], r["steps_total"], r["live"]) for r in runs] == [(RUN_ID, 3, [{"lane": None, "stale": False, "finished": False}])]
    assert detail["run_id"] == RUN_ID and len(detail["grid"]) == 3
    assert [lane["sim_time"] for lane in live] == [12.5]
    assert progress["n_rows"] == 2 and [row["episode_id"] for row in progress["rows"]] == ["1"]
    assert logs == {"runner.log": ["line two", "line three"]}
    assert status == 200 and b"<title>Arena Benchmarks</title>" in page


def test_runtime_endpoints_need_the_runtime_flag_and_the_control_header(
    server: dashboard.DashboardServer,
):
    url = f"http://127.0.0.1:{server.server_address[1]}/api/runtime/hold"
    forged = urllib.request.Request(url, data=b"{}", method="POST")
    allowed = urllib.request.Request(url, data=b"{}", headers={"X-Arena-Dashboard": "1"}, method="POST")
    answers = []
    for request in (forged, allowed):
        try:
            urllib.request.urlopen(request, timeout=5)
        except urllib.error.HTTPError as exc:
            answers.append((exc.code, json.loads(exc.read())))
    status, body = _get(server, "/api/runtime")

    assert answers[0][0] == 403 and "X-Arena-Dashboard: 1" in answers[0][1]["error"]
    assert answers[1][0] == 404 and answers[1][1]["hint"] == "start it with arena evaluation serve --runtime"
    assert status == 404 and json.loads(body)["error"] == "this dashboard serves no runtime page"
    assert json.loads(_get(server, "/api/identity")[1])["runtime"] is False


@pytest.mark.parametrize(
    "path",
    [
        "/api/runs/nope",
        "/api/runs/..",
        "/api/runs/%2E%2E",
        f"/api/runs/{RUN_ID}/nope",
        "/api/nope",
    ],
)
def test_api_answers_unknown_runs_and_endpoints_with_404(server: dashboard.DashboardServer, path: str):
    status, body = _get(server, path)
    assert status == 404 and "error" in json.loads(body)


def test_events_name_live_and_run_changes(server: dashboard.DashboardServer, run_dir: RunDir, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dashboard, "EVENT_POLL_S", 0.05)
    with urllib.request.urlopen(
        f"http://127.0.0.1:{server.server_address[1]}/api/runs/{RUN_ID}/events",
        timeout=5,
    ) as stream:
        _live(run_dir, time.time())
        assert stream.readline() == b"event: live\n"
        assert stream.readline() == b"data: {}\n"
        assert stream.readline() == b"\n"
        with run_dir.log_path.open("a") as fh:
            fh.write("line four\n")
        assert stream.readline() == b"event: run\n"


def test_port_problem_reuses_our_dashboard_and_refuses_anything_else(server: dashboard.DashboardServer, run_dir: RunDir, tmp_path: pathlib.Path):
    port = server.server_address[1]
    other = tmp_path / "other"
    other.mkdir()
    with socket.socket() as foreign:
        foreign.bind(("127.0.0.1", 0))
        foreign.listen()
        foreign_port = foreign.getsockname()[1]
        foreign_problem = dashboard.port_problem("127.0.0.1", foreign_port, run_dir.path.parent)

    assert dashboard.port_problem("127.0.0.1", port, run_dir.path.parent) is None
    assert dashboard.port_problem("127.0.0.1", _free_port(), run_dir.path.parent) is None
    assert f"port {port} serves another data root ({run_dir.path.parent.resolve()})" in (dashboard.port_problem("127.0.0.1", port, other) or "")
    assert foreign_problem == f"port {foreign_port} is held by another program, pick a free one with --port (--viz-port on benchmark)"


def test_serve_on_our_dashboards_port_prints_the_url_and_returns(
    server: dashboard.DashboardServer,
    run_dir: RunDir,
    capsys: pytest.CaptureFixture[str],
):
    port = server.server_address[1]
    assert dashboard.serve("127.0.0.1", port, run_dir.path.parent, RUN_ID) == 0
    captured = capsys.readouterr()
    assert captured.out == f"viz: http://127.0.0.1:{port}/runs/{RUN_ID}\n"
    assert "reusing the dashboard already serving" in captured.err


def test_child_serves_until_stopped_and_until_its_watched_process_exits(
    run_dir: RunDir,
):
    url, child = dashboard.start_child("127.0.0.1", _free_port(), run_dir.path.parent, RUN_ID)
    try:
        assert url.endswith(f"/runs/{RUN_ID}")
        with urllib.request.urlopen(url.rsplit("/runs/", 1)[0] + "/api/identity", timeout=5) as response:
            assert json.loads(response.read())["pid"] == child.pid
    finally:
        dashboard.stop_child(child)
    assert child.returncode is not None

    watched = subprocess.Popen(["sleep", "30"])
    port = _free_port()
    orphan = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "arena_evaluation.benchmark.cli",
            "serve",
            "--port",
            str(port),
            "--data-root",
            str(run_dir.path.parent),
            "--exit-with",
            str(watched.pid),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert orphan.stdout is not None and orphan.stdout.readline() == f"viz: http://127.0.0.1:{port}/\n"
        watched.kill()
        watched.wait()
        assert orphan.wait(10) == 0
    finally:
        dashboard.stop_child(orphan)


def test_child_on_a_foreign_port_raises(run_dir: RunDir):
    with socket.socket() as foreign:
        foreign.bind(("127.0.0.1", 0))
        foreign.listen()
        with pytest.raises(dashboard.DashboardError, match="exited rc=2 before it listened"):
            dashboard.start_child("127.0.0.1", foreign.getsockname()[1], run_dir.path.parent)


@pytest.fixture
def restored_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    runner_level, runner_propagate = runner._log.level, runner._log.propagate
    try:
        yield
    finally:
        root.handlers = handlers
        root.setLevel(level)
        runner._log.setLevel(runner_level)
        runner._log.propagate = runner_propagate


@pytest.mark.usefixtures("restored_logging")
def test_runner_viz_on_a_foreign_port_exits_2_before_creating_the_run(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]):
    with socket.socket() as foreign:
        foreign.bind(("127.0.0.1", 0))
        foreign.listen()
        port = foreign.getsockname()[1]
        assert (
            cli_main(
                [
                    "--data-root",
                    str(tmp_path),
                    "--suite",
                    SUITE,
                    "--contest",
                    "[]",
                    "--viz",
                    "--viz-port",
                    str(port),
                ]
            )
            == 2
        )
    assert f"--viz: port {port} is held by another program" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def _post_json(srv: dashboard.DashboardServer, path: str, body: object, *, control_header: bool = True) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if control_header:
        headers["X-Arena-Dashboard"] = "1"
    req = urllib.request.Request(
        f"http://127.0.0.1:{srv.server_address[1]}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_post_run_meta_persists_sidecar_without_runtime_or_manifest_mutation(
    server: dashboard.DashboardServer,
    run_dir: RunDir,
):
    manifest_path = run_dir.path / "manifest.yaml"
    manifest_before = manifest_path.read_bytes()

    forged_code, forged = _post_json(server, f"/api/runs/{RUN_ID}/meta", {"title": "No Header"}, control_header=False)
    assert forged_code == 403 and "X-Arena-Dashboard" in forged["error"]

    bad_code, bad = _post_json(server, f"/api/runs/{RUN_ID}/meta", {"title": ["bad"]})
    assert bad_code == 400 and "metadata.title" in bad["error"]

    code, res = _post_json(
        server,
        f"/api/runs/{RUN_ID}/meta",
        {
            "title": "FlowEdit Dense Crowd Gate",
            "project": "FLOWEDIT",
            "group": "G2.2",
            "purpose": "Evaluate FlowEdit social trajectory smoothness",
            "target": "Table II",
            "tags": ["stage2", "social"],
        },
    )
    assert code == 200
    expected_meta = {
        "title": "FlowEdit Dense Crowd Gate",
        "project": "FLOWEDIT",
        "group": "G2.2",
        "purpose": "Evaluate FlowEdit social trajectory smoothness",
        "target": "Table II",
        "tags": ["stage2", "social"],
    }
    assert res == {"run_id": RUN_ID, "metadata": expected_meta}
    assert manifest_path.read_bytes() == manifest_before
    assert (run_dir.path / "metadata.yaml").is_file()

    listed = json.loads(_get(server, "/api/runs")[1])["runs"]
    assert listed[0]["metadata"] == expected_meta
    detail = json.loads(_get(server, f"/api/runs/{RUN_ID}")[1])
    assert detail["metadata"] == expected_meta


def test_live_contestant_kpis_mcap_detection_and_reference_separation(
    tmp_path: pathlib.Path,
):
    from arena_evaluation.benchmark.lockstep import LockstepSummary
    from arena_evaluation.benchmark.state import ProgressLog

    stage = {"name": "s1", "episodes": 3, "robot": "jackal", "map": "map_empty"}
    manifest = Manifest(
        run_id="kpi-run",
        created_at=datetime.datetime.now(tz=datetime.UTC).isoformat(),
        arena_git_sha=None,
        arena_git_dirty=False,
        cli_args=[],
        env_n=2,
        headless=True,
        config_hash="1" * 40,
        simulator="flatsim",
        scale_episodes=1.0,
        suite_name="basic",
        contest_name="basic",
        suite={"stages": [stage]},
        contest=[{"name": "dwb"}, {"name": "mppi"}],
        steps=[
            {"key": "dwb/s1", "contestant": {"name": "dwb"}, "stage": stage, "episodes_planned": 3, "is_reference": False},
            {"key": "dwb/s1@unobstructed_robot", "contestant": {"name": "dwb"}, "stage": stage, "episodes_planned": 3, "is_reference": True, "reference_type": "unobstructed_robot"},
            {"key": "mppi/s1", "contestant": {"name": "mppi"}, "stage": stage, "episodes_planned": 3, "is_reference": False},
        ],
    )
    run = RunDir.create(tmp_path, "kpi-run", manifest)

    ep0_dir = run.path / "episodes" / "episode_000"
    ep0_dir.mkdir(parents=True)
    (ep0_dir / "episode_000.mcap").write_bytes(b"MCAP0")
    (ep0_dir / "episode_000.yaml").write_text(
        yaml.safe_dump(
            {
                "episode_id": 0,
                "task_generator_episode_id": 1,
                "planner": "dwb",
                "stage": "s1",
                "env_ns_root": "/arena/env_0/arena_env_node",
                "is_reference": False,
            }
        ),
        encoding="utf-8",
    )

    now = datetime.datetime.now(tz=datetime.UTC)
    rec_ok = types.SimpleNamespace(
        world="map_empty",
        seed=10,
        modes=encode_modes({"robots": ["random"], "obstacles": ["random"], "modules": []}),
        robots=["jackal"],
        outcome_state=2,
        outcome_info="goal_reached",
        params=[],
        goal_dist_start=10.0,
        goal_dist_min=0.0,
        path_length=12.0,
        integrity=[],
    )
    rec_timeout = types.SimpleNamespace(
        world="map_empty",
        seed=11,
        modes=encode_modes({"robots": ["random"], "obstacles": ["random"], "modules": []}),
        robots=["jackal"],
        outcome_state=3,
        outcome_info="timeout",
        params=[],
        goal_dist_start=10.0,
        goal_dist_min=5.0,
        path_length=6.0,
        integrity=["odom_jump"],
    )
    ls = LockstepSummary(active=True, ticks=100, stalls=2, max_stall_s=1.2, rtf=1.5, beats=100, beats_due=100, channels=("planner/dwb",))
    run.progress.append(
        ts_iso=(now - datetime.timedelta(seconds=20)).isoformat(),
        run_id="kpi-run",
        step_key="dwb/s1",
        contestant="dwb",
        stage="s1",
        env_id=0,
        episode_id=1,
        episode_record=rec_ok,
        started_at=0.0,
        ended_at=5.0,
        lockstep=ls,
    )
    run.progress.append(
        ts_iso=(now - datetime.timedelta(seconds=10)).isoformat(),
        run_id="kpi-run",
        step_key="dwb/s1",
        contestant="dwb",
        stage="s1",
        env_id=0,
        episode_id=2,
        episode_record=rec_timeout,
        started_at=5.0,
        ended_at=15.0,
        lockstep=ls,
    )
    run.progress.append(
        ts_iso=(now - datetime.timedelta(seconds=5)).isoformat(),
        run_id="kpi-run",
        step_key="dwb/s1@unobstructed_robot",
        contestant="dwb",
        stage="s1",
        env_id=0,
        episode_id=1,
        episode_record=rec_ok,
        started_at=15.0,
        ended_at=18.0,
        is_reference=True,
        reference_type="unobstructed_robot",
    )
    run.progress.close()
    assert isinstance(run.progress, ProgressLog)

    detail = dashboard.run_detail(run.path)
    kpis = {entry["contestant"]: entry for entry in detail["kpis"]}
    assert set(kpis) == {"dwb", "mppi"}
    assert kpis["dwb"] == {
        "contestant": "dwb",
        "episodes": 2,
        "planned": 3,
        "success": 1,
        "failed": 1,
        "timeouts": 1,
        "no_task": 0,
        "success_rate": 0.5,
        "mean_goal_progress": 0.75,
        "mean_path_length_m": 9.0,
        "total_path_length_m": 18.0,
        "mean_runtime_s": 7.5,
        "mean_rtf": 1.5,
        "stalls": 4,
        "compromised": 1,
    }
    assert kpis["mppi"]["episodes"] == 0 and kpis["mppi"]["planned"] == 3 and kpis["mppi"]["success_rate"] is None
    by_step_ep = {(row["step_key"], row["episode_id"]): row for row in detail["recent"]}
    assert by_step_ep[("dwb/s1", "1")]["mcap_episode"] == "episode_000"
    assert by_step_ep[("dwb/s1", "1")]["has_mcap"] is True
    assert by_step_ep[("dwb/s1", "2")]["mcap_episode"] is None
    assert by_step_ep[("dwb/s1", "2")]["has_mcap"] is False
    assert by_step_ep[("dwb/s1@unobstructed_robot", "1")]["mcap_episode"] is None
    assert by_step_ep[("dwb/s1@unobstructed_robot", "1")]["has_mcap"] is False
    assert dashboard.has_episode_mcap(run.path, "episode_000") is True
    assert dashboard.has_episode_mcap(run.path, "0") is False
    assert dashboard.has_episode_mcap(run.path, "not-a-number") is False


def test_reports_serving_and_path_traversal_protection(
    server: dashboard.DashboardServer,
    run_dir: RunDir,
):
    report_dir = run_dir.path / "reports" / "star_default"
    plots_dir = report_dir / "plots"
    plots_dir.mkdir(parents=True)
    (report_dir / "report.html").write_text("<html><body>Star Report</body></html>", encoding="utf-8")
    (plots_dir / "summary.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (run_dir.path / "outside_secret.txt").write_text("secret", encoding="utf-8")
    escape_link = report_dir / "escape.yaml"
    escape_link.symlink_to(run_dir.path / "manifest.yaml")

    detail = json.loads(_get(server, f"/api/runs/{RUN_ID}")[1])
    assert detail["reports"] == ["star_default/report.html"]
    assert detail["has_report"] is True

    code, html_bytes = _get(server, f"/api/runs/{RUN_ID}/reports/star_default/report.html")
    assert code == 200 and b"Star Report" in html_bytes

    p_code, png_bytes = _get(server, f"/api/runs/{RUN_ID}/reports/star_default/plots/summary.png")
    assert p_code == 200 and png_bytes.startswith(b"\x89PNG")

    for bad_subpath in (
        "../manifest.yaml",
        "..%2Fmanifest.yaml",
        "star_default/../../outside_secret.txt",
        "star_default/..%2F..%2Fmanifest.yaml",
        "star_default/escape.yaml",
    ):
        t_code, _ = _get(server, f"/api/runs/{RUN_ID}/reports/{bad_subpath}")
        assert t_code == 404, bad_subpath


def test_episode_replay_conversion_and_byte_range_streaming(
    server: dashboard.DashboardServer,
    run_dir: RunDir,
    monkeypatch: pytest.MonkeyPatch,
):
    ep_dir = run_dir.path / "episodes" / "episode_000"
    ep_dir.mkdir(parents=True)
    payload = b"RRD2-FAKE-RECORDING-STREAM-0123456789ABCDEF"
    rrd_file = ep_dir / "episode_000.rrd"

    fake_mod = types.ModuleType("rerun_utils.mcap_replay")
    calls: list[pathlib.Path] = []

    def _fake_ensure(target_dir: pathlib.Path) -> pathlib.Path:
        calls.append(pathlib.Path(target_dir))
        rrd_file.write_bytes(payload)
        return rrd_file

    fake_mod.ensure_episode_rrd = _fake_ensure  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rerun_utils", types.ModuleType("rerun_utils"))
    monkeypatch.setitem(sys.modules, "rerun_utils.mcap_replay", fake_mod)

    post_code, post_res = _post_json(server, f"/api/runs/{RUN_ID}/episodes/episode_000/replay", {})
    assert post_code == 200
    assert post_res["rrd_path"] == f"/api/runs/{RUN_ID}/episodes/episode_000/replay.rrd"
    assert post_res["viewer_path"] == "/api/rerun/viewer/"
    assert calls == [ep_dir.resolve()]

    legacy_code, legacy_res = _post_json(server, f"/api/runs/{RUN_ID}/episodes/0/replay", {})
    assert legacy_code == 200 and legacy_res["rrd_path"] == f"/api/runs/{RUN_ID}/episodes/0/replay.rrd"

    base_url = f"http://127.0.0.1:{server.server_address[1]}/api/runs/{RUN_ID}/episodes/episode_000/replay.rrd"
    with urllib.request.urlopen(base_url, timeout=5) as resp:
        assert resp.status == 200
        assert resp.headers.get("Content-Type") == "application/octet-stream"
        assert resp.headers.get("Accept-Ranges") == "bytes"
        assert resp.read() == payload

    head_req = urllib.request.Request(base_url, method="HEAD")
    with urllib.request.urlopen(head_req, timeout=5) as resp:
        assert resp.status == 200
        assert int(resp.headers.get("Content-Length") or 0) == len(payload)
        assert resp.read() == b""

    range_req = urllib.request.Request(base_url, headers={"Range": "bytes=5-18"})
    with urllib.request.urlopen(range_req, timeout=5) as resp:
        assert resp.status == 206
        assert resp.headers.get("Content-Range") == f"bytes 5-18/{len(payload)}"
        assert resp.read() == payload[5:19]

    bad_range = urllib.request.Request(base_url, headers={"Range": f"bytes={len(payload) + 10}-{len(payload) + 20}"})
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(bad_range, timeout=5)
    assert exc_info.value.code == 416


def test_rerun_viewer_static_proxy_and_missing_sdk_409(
    server: dashboard.DashboardServer,
    monkeypatch: pytest.MonkeyPatch,
):
    import http.server as std_http

    from arena_evaluation.benchmark import rerun_proxy

    class _StubViewerHandler(std_http.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = b"<!doctype html><html><head><link href=\"https://fonts.googleapis.com/css2?family=Inter\" rel=\"stylesheet\"><script src=\"re_viewer.js\"></script></head><body>viewer</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/re_viewer_bg.wasm":
                wasm = b"\x00asm\x01\x00\x00\x00"
                self.send_response(200)
                self.send_header("Content-Type", "application/wasm")
                self.send_header("Content-Length", str(len(wasm)))
                self.end_headers()
                self.wfile.write(wasm)
            else:
                self.send_response(404)
                self.end_headers()

        def do_HEAD(self) -> None:
            if self.path == "/re_viewer_bg.wasm":
                self.send_response(200)
                self.send_header("Content-Type", "application/wasm")
                self.send_header("Content-Length", "8")
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

    stub_srv = std_http.ThreadingHTTPServer(("127.0.0.1", 0), _StubViewerHandler)
    t = threading.Thread(target=stub_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        monkeypatch.setattr(rerun_proxy, "_VIEWER_PORT", stub_srv.server_address[1])
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        try:
            conn.request("GET", "/api/rerun/viewer")
            redir_bare = conn.getresponse()
            redir_bare.read()
            assert redir_bare.status == 307
            assert redir_bare.getheader("Location") == "viewer/"

            conn.request("GET", "/api/rerun/viewer?url=test")
            redir_q = conn.getresponse()
            redir_q.read()
            assert redir_q.status == 307
            assert redir_q.getheader("Location") == "viewer/?url=test"

            conn.request("GET", "/api/rerun/viewer/?url=test&domain_id=7&env_id=3")
            live_idx = conn.getresponse()
            live_idx.read()
            assert live_idx.status == 200
            set_cookie = live_idx.getheader("Set-Cookie") or ""
            assert "arena_rerun_live=7:3" in set_cookie
        finally:
            conn.close()

        code, index_html = _get(server, "/api/rerun/viewer?url=test")
        assert code == 200
        assert b"re_viewer.js" in index_html
        assert b"fonts.googleapis.com" not in index_html

        wasm_url = f"http://127.0.0.1:{server.server_address[1]}/api/rerun/viewer/re_viewer_bg.wasm"
        with urllib.request.urlopen(wasm_url, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "application/wasm"
            assert resp.read() == b"\x00asm\x01\x00\x00\x00"
    finally:
        stub_srv.shutdown()
        stub_srv.server_close()

    monkeypatch.setattr(rerun_proxy, "_VIEWER_PORT", None)
    monkeypatch.setitem(sys.modules, "rerun", None)
    err_code, err_body = _get(server, "/api/rerun/viewer/")
    assert err_code == 409 and "rerun-sdk" in json.loads(err_body)["error"]

    html_req = urllib.request.Request(
        f"http://127.0.0.1:{server.server_address[1]}/api/rerun/viewer/",
        headers={"Accept": "text/html"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(html_req, timeout=5)
    assert exc_info.value.code == 409
    assert b"Rerun Viewer Unavailable" in exc_info.value.read()


def test_live_view_start_stop_and_ssrf_safe_grpc_web_streaming_relay(
    server: dashboard.DashboardServer,
    run_dir: RunDir,
    monkeypatch: pytest.MonkeyPatch,
):
    assert run_dir.path.is_dir()
    received: dict[str, object] = {}

    def _grpc_upstream(listener: socket.socket) -> None:
        while True:
            try:
                conn_sock, _ = listener.accept()
            except OSError:
                return
            with conn_sock:
                raw = b""
                while b"\r\n\r\n" not in raw:
                    chunk = conn_sock.recv(4096)
                    if not chunk:
                        break
                    raw += chunk
                if b"\r\n\r\n" not in raw:
                    continue
                head_bytes, rest = raw.split(b"\r\n\r\n", 1)
                lines = head_bytes.decode("latin-1").split("\r\n")
                received["request_line"] = lines[0]
                hdrs = {k.lower(): v for line in lines[1:] if ": " in line for k, v in [line.split(": ", 1)]}
                body_len = int(hdrs.get("content-length", "0"))
                while len(rest) < body_len:
                    more = conn_sock.recv(4096)
                    if not more:
                        break
                    rest += more
                received["content_type"] = hdrs.get("content-type")
                received["body"] = rest[:body_len]

                conn_sock.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/grpc-web+proto\r\nTransfer-Encoding: chunked\r\n\r\n")
                frame1 = b"\x00\x00\x00\x00\x05hello"
                trailer = b"\x80\x00\x00\x00\x0fgrpc-status: 0\r\n"
                for frame in (frame1, trailer):
                    conn_sock.sendall(f"{len(frame):x}\r\n".encode("ascii") + frame + b"\r\n")
                    time.sleep(0.01)
                conn_sock.sendall(b"0\r\n\r\n")

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(2)
    upstream_grpc_port = listener.getsockname()[1]
    upstream_thread = threading.Thread(target=_grpc_upstream, args=(listener,), daemon=True)
    upstream_thread.start()

    views_state: dict[tuple[int, int], types.SimpleNamespace] = {}
    fake_views = types.ModuleType("rerun_utils.views")

    def _spawn(env_id: int, ns: str, web_port: int = 0, grpc_port: int = 0, *, domain_id: int = 0) -> types.SimpleNamespace:
        assert web_port == 0 and grpc_port == 0
        v = types.SimpleNamespace(env_id=env_id, ns=ns, domain_id=domain_id, web_port=19090, grpc_port=upstream_grpc_port, pid=999, alive=True)
        views_state[(domain_id, env_id)] = v
        return v

    def _load(env_id: int, *, domain_id: int = 0) -> types.SimpleNamespace | None:
        return views_state.get((domain_id, env_id))

    def _stop(env_id: int, *, domain_id: int = 0) -> bool:
        return views_state.pop((domain_id, env_id), None) is not None

    fake_views.spawn = _spawn  # type: ignore[attr-defined]
    fake_views.load = _load  # type: ignore[attr-defined]
    fake_views.stop = _stop  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("rerun_utils")
    fake_pkg.views = fake_views  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rerun_utils", fake_pkg)
    monkeypatch.setitem(sys.modules, "rerun_utils.views", fake_views)

    try:
        unregistered_code, _ = _get(server, "/api/rerun/live/7/3/proxy")
        assert unregistered_code == 404
        bad_dom_code, _ = _get(server, "/api/rerun/live/999/3/proxy")
        assert bad_dom_code == 400
        ssrf_attempt_code, _ = _get(server, "/api/rerun/live/127.0.0.1:22/3/proxy")
        assert ssrf_attempt_code == 400

        start_code, started = _post_json(
            server,
            f"/api/runs/{RUN_ID}/live-view",
            {"env_id": 3, "ros_domain_id": 7, "ns": "/env_3"},
        )
        assert start_code == 200
        assert started == {
            "domain_id": 7,
            "env_id": 3,
            "grpc_port": upstream_grpc_port,
            "web_port": 19090,
            "proxy_path": "/proxy",
            "live_path": "/api/rerun/live/7/3/proxy",
            "viewer_path": "/api/rerun/viewer/?domain_id=7&env_id=3",
        }

        grpc_req = urllib.request.Request(
            f"http://127.0.0.1:{server.server_address[1]}/api/rerun/live/7/3/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages",
            data=b"\x00\x00\x00\x00\x02\x08\x01",
            headers={"Content-Type": "application/grpc-web+proto", "X-Grpc-Web": "1"},
            method="POST",
        )
        with urllib.request.urlopen(grpc_req, timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "application/grpc-web+proto"
            streamed = resp.read()
        assert streamed == b"\x00\x00\x00\x00\x05hello\x80\x00\x00\x00\x0fgrpc-status: 0\r\n"
        assert received["request_line"] == "POST /rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages HTTP/1.1"
        assert received["content_type"] == "application/grpc-web+proto"
        assert received["body"] == b"\x00\x00\x00\x00\x02\x08\x01"

        root_url = f"http://127.0.0.1:{server.server_address[1]}/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages"
        missing_route_req = urllib.request.Request(
            root_url,
            data=b"\x00\x00\x00\x00\x00",
            headers={"Content-Type": "application/grpc-web+proto", "X-Grpc-Web": "1"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as missing_exc:
            urllib.request.urlopen(missing_route_req, timeout=5)
        assert missing_exc.value.code == 400

        for route_headers in (
            {
                "Content-Type": "application/grpc-web+proto",
                "X-Grpc-Web": "1",
                "Referer": f"http://127.0.0.1:{server.server_address[1]}/api/rerun/viewer/?url=rerun%2Bhttp%3A%2F%2Flocalhost%2Fproxy&domain_id=7&env_id=3",
            },
            {
                "Content-Type": "application/grpc-web+proto",
                "X-Grpc-Web": "1",
                "Cookie": "other=1; arena_rerun_live=7:3",
            },
        ):
            received.clear()
            routed_req = urllib.request.Request(
                root_url,
                data=b"\x00\x00\x00\x00\x00",
                headers=route_headers,
                method="POST",
            )
            with urllib.request.urlopen(routed_req, timeout=5) as resp:
                assert resp.status == 200
                assert resp.read() == b"\x00\x00\x00\x00\x05hello\x80\x00\x00\x00\x0fgrpc-status: 0\r\n"
            assert received["request_line"] == "POST /rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages HTTP/1.1"

        stop_code, stopped = _post_json(
            server,
            f"/api/runs/{RUN_ID}/live-view/stop",
            {"env_id": 3, "ros_domain_id": 7},
        )
        assert stop_code == 200 and stopped == {"domain_id": 7, "env_id": 3, "stopped": True}
        after_stop_code, _ = _get(server, "/api/rerun/live/7/3/proxy")
        assert after_stop_code == 404
    finally:
        listener.close()


def test_episode_mcap_resolution_multi_episode_offset_multienv_and_ambiguity(
    tmp_path: pathlib.Path,
):
    from arena_evaluation.benchmark import rerun_proxy

    stage_s1 = {
        "name": "s1",
        "map": "map_empty",
        "episodes": 2,
        "robot": "jackal",
        "timeout": 60,
    }
    stage_s2 = {
        "name": "s2",
        "map": "map_empty",
        "episodes": 2,
        "robot": "jackal",
        "timeout": 60,
    }
    stage_off = {
        "name": "s_off",
        "map": "map_empty",
        "episodes": 1,
        "robot": "jackal",
        "timeout": 60,
    }
    stage_amb = {
        "name": "s_amb",
        "map": "map_empty",
        "episodes": 1,
        "robot": "jackal",
        "timeout": 60,
    }
    manifest = Manifest(
        run_id="ep-res-run",
        created_at=datetime.datetime.now(tz=datetime.UTC).isoformat(),
        arena_git_sha=None,
        arena_git_dirty=False,
        cli_args=[],
        config_hash="ep-res-hash",
        suite_name="suite",
        contest_name="contest",
        suite={"stages": [stage_s1, stage_s2, stage_off, stage_amb]},
        contest=[{"name": "dwb"}, {"name": "mppi"}, {"name": "teb"}],
        simulator="flatsim",
        env_n=2,
        headless=True,
        scale_episodes=1.0,
        launch_args={},
        steps=[
            {
                "key": "dwb/s1",
                "contestant": {"name": "dwb"},
                "stage": stage_s1,
                "episodes_planned": 2,
                "is_reference": False,
            },
            {
                "key": "mppi/s2",
                "contestant": {"name": "mppi"},
                "stage": stage_s2,
                "episodes_planned": 2,
                "is_reference": False,
            },
            {
                "key": "mppi/s_off",
                "contestant": {"name": "mppi"},
                "stage": stage_off,
                "episodes_planned": 1,
                "is_reference": False,
            },
            {
                "key": "teb/s_amb",
                "contestant": {"name": "teb"},
                "stage": stage_amb,
                "episodes_planned": 1,
                "is_reference": False,
            },
        ],
    )
    run = RunDir.create(tmp_path, "ep-res-run", manifest)

    def _write_ep(folder: str, meta: dict[str, object], *, with_mcap: bool = True) -> None:
        ep_dir = run.path / "episodes" / folder
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / f"{folder}.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
        if with_mcap:
            (ep_dir / f"{folder}.mcap").write_bytes(b"MCAP0")

    _write_ep(
        "episode_000",
        {
            "episode_id": 0,
            "task_generator_episode_id": 1,
            "planner": "dwb",
            "stage": "s1",
            "env_ns_root": "/arena/env_0/arena_env_node",
        },
    )
    _write_ep(
        "episode_001",
        {
            "episode_id": 1,
            "task_generator_episode_id": 2,
            "planner": "dwb",
            "stage": "s1",
            "env_ns_root": "/arena/env_0/arena_env_node",
        },
    )
    _write_ep(
        "episode_015",
        {
            "episode_id": 15,
            "task_generator_episode_id": 1,
            "planner": "mppi",
            "stage": "s2",
            "env_ns_root": "/arena/env_0/arena_env_node",
        },
    )
    _write_ep(
        "episode_016",
        {
            "episode_id": 16,
            "task_generator_episode_id": 1,
            "planner": "mppi",
            "stage": "s2",
            "env_ns_root": "/arena/env_1/arena_env_node",
        },
        with_mcap=False,
    )
    _write_ep(
        "episode_030",
        {
            "episode_id": 30,
            "task_generator_episode_id": 1,
            "planner": "mppi",
            "stage": "s_off",
            "env_ns_root": "/arena/env_1/arena_env_node",
        },
    )
    _write_ep(
        "episode_020",
        {
            "episode_id": 20,
            "task_generator_episode_id": 1,
            "planner": "teb",
            "stage": "s_amb",
            "env_ns_root": "/arena/env_0/arena_env_node",
        },
    )
    _write_ep(
        "episode_021",
        {
            "episode_id": 21,
            "task_generator_episode_id": 1,
            "planner": "teb",
            "stage": "s_amb",
            "env_ns_root": "/arena/env_0/arena_env_node",
        },
    )

    rec = types.SimpleNamespace(
        world="map_empty",
        seed=1,
        modes=encode_modes({"robots": ["random"], "obstacles": ["random"], "modules": []}),
        robots=["jackal"],
        outcome_state=2,
        outcome_info="goal_reached",
        params=[],
        goal_dist_start=5.0,
        goal_dist_min=0.0,
        path_length=5.2,
        integrity=[],
    )
    now = datetime.datetime.now(tz=datetime.UTC)
    for idx, (step_key, contestant, stg, env_id, ep_id) in enumerate(
        (
            ("dwb/s1", "dwb", "s1", 0, 1),
            ("dwb/s1", "dwb", "s1", 0, 2),
            ("mppi/s2", "mppi", "s2", 0, 1),
            ("mppi/s2", "mppi", "s2", 1, 1),
            ("mppi/s_off", "mppi", "s_off", 1, 1),
            ("teb/s_amb", "teb", "s_amb", 0, 1),
        )
    ):
        run.progress.append(
            ts_iso=(now - datetime.timedelta(seconds=30 - idx)).isoformat(),
            run_id="ep-res-run",
            step_key=step_key,
            contestant=contestant,
            stage=stg,
            env_id=env_id,
            episode_id=ep_id,
            episode_record=rec,
            started_at=float(idx),
            ended_at=float(idx + 1),
        )
    run.progress.close()

    assert rerun_proxy.resolve_episode_recording(run.path, contestant="mppi", stage="s2", task_episode_id=1, env_id=None) is None
    assert rerun_proxy.resolve_episode_recording(run.path, contestant="mppi", stage="s2", task_episode_id=1, env_id=0) == "episode_015"
    assert rerun_proxy.resolve_episode_recording(run.path, contestant="mppi", stage="s2", task_episode_id=1, env_id=1) == "episode_016"
    assert rerun_proxy.resolve_episode_recording(run.path, contestant="teb", stage="s_amb", task_episode_id=1, env_id=0) is None

    detail = dashboard.run_detail(run.path)
    by_row = {(r["step_key"], str(r["env_id"]), str(r["episode_id"])): r for r in detail["recent"]}
    assert by_row[("dwb/s1", "0", "1")]["mcap_episode"] == "episode_000" and by_row[("dwb/s1", "0", "1")]["has_mcap"] is True
    assert by_row[("dwb/s1", "0", "2")]["mcap_episode"] == "episode_001" and by_row[("dwb/s1", "0", "2")]["has_mcap"] is True
    assert by_row[("mppi/s2", "1", "1")]["mcap_episode"] == "episode_016" and by_row[("mppi/s2", "1", "1")]["has_mcap"] is False
    assert by_row[("mppi/s_off", "1", "1")]["mcap_episode"] == "episode_030" and by_row[("mppi/s_off", "1", "1")]["has_mcap"] is True
    assert by_row[("teb/s_amb", "0", "1")]["mcap_episode"] is None and by_row[("teb/s_amb", "0", "1")]["has_mcap"] is False

    srv = dashboard.DashboardServer(("127.0.0.1", 0), tmp_path)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        code, body = _get(srv, "/api/runs/ep-res-run/progress?step=dwb%2Fs1")
        assert code == 200
        prog = json.loads(body)
        assert [(r["episode_id"], r["mcap_episode"], r["has_mcap"]) for r in prog["rows"]] == [
            ("1", "episode_000", True),
            ("2", "episode_001", True),
        ]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


def test_stationary_crowd_only_kpis_exclude_no_task_from_success_rate(
    tmp_path: pathlib.Path,
):
    stage = {
        "name": "g1_hall_a__s1",
        "map": "hall_a",
        "episodes": 1,
        "robot": "jackal",
        "timeout": 1200,
    }
    manifest = Manifest(
        run_id="crowd-smoke",
        created_at=datetime.datetime.now(tz=datetime.UTC).isoformat(),
        arena_git_sha=None,
        arena_git_dirty=False,
        cli_args=[],
        config_hash="crowd-hash",
        suite_name="hs_v3_smoke",
        contest_name="peds_only",
        suite={"stages": [stage]},
        contest=[{"name": "peds_only"}, {"name": "dwb"}],
        simulator="gazebo",
        env_n=1,
        headless=True,
        scale_episodes=1.0,
        launch_args={},
        steps=[
            {
                "key": "peds_only/g1_hall_a__s1",
                "contestant": {"name": "peds_only"},
                "stage": stage,
                "episodes_planned": 1,
                "is_reference": False,
            },
            {
                "key": "dwb/g1_hall_a__s1",
                "contestant": {"name": "dwb"},
                "stage": stage,
                "episodes_planned": 3,
                "is_reference": False,
            },
        ],
    )
    run = RunDir.create(tmp_path, "crowd-smoke", manifest)
    now = datetime.datetime.now(tz=datetime.UTC)

    stationary_timeout = types.SimpleNamespace(
        world="hall_a",
        seed=42,
        modes=encode_modes(
            {
                "modules": ["clear_forbidden_zones", "rviz_ui"],
                "obstacles": ["scenario"],
                "robots": ["stationary"],
            }
        ),
        robots=["jackal"],
        outcome_state=3,
        outcome_info="timeout",
        params=[],
        goal_dist_start=0.0,
        goal_dist_min=0.0,
        path_length=0.0,
        integrity=[],
    )
    nav_ok = types.SimpleNamespace(
        world="hall_a",
        seed=43,
        modes=encode_modes({"modules": [], "obstacles": ["scenario"], "robots": ["scenario"]}),
        robots=["jackal"],
        outcome_state=2,
        outcome_info="goal_reached",
        params=[],
        goal_dist_start=8.0,
        goal_dist_min=0.0,
        path_length=8.5,
        integrity=[],
    )
    nav_timeout = types.SimpleNamespace(
        world="hall_a",
        seed=44,
        modes=encode_modes({"modules": [], "obstacles": ["scenario"], "robots": ["scenario"]}),
        robots=["jackal"],
        outcome_state=3,
        outcome_info="timeout",
        params=[],
        goal_dist_start=8.0,
        goal_dist_min=4.0,
        path_length=5.0,
        integrity=[],
    )

    run.progress.append(
        ts_iso=(now - datetime.timedelta(seconds=20)).isoformat(),
        run_id="crowd-smoke",
        step_key="peds_only/g1_hall_a__s1",
        contestant="peds_only",
        stage="g1_hall_a__s1",
        env_id=0,
        episode_id=1,
        episode_record=stationary_timeout,
        started_at=0.0,
        ended_at=1230.0,
    )
    for ep_id, rec in ((1, stationary_timeout), (2, nav_ok), (3, nav_timeout)):
        run.progress.append(
            ts_iso=(now - datetime.timedelta(seconds=15 - ep_id)).isoformat(),
            run_id="crowd-smoke",
            step_key="dwb/g1_hall_a__s1",
            contestant="dwb",
            stage="g1_hall_a__s1",
            env_id=0,
            episode_id=ep_id,
            episode_record=rec,
            started_at=0.0,
            ended_at=60.0,
        )
    run.progress.close()

    detail = dashboard.run_detail(run.path)
    kpis = {entry["contestant"]: entry for entry in detail["kpis"]}
    assert kpis["peds_only"]["episodes"] == 1
    assert kpis["peds_only"]["no_task"] == 1
    assert kpis["peds_only"]["success"] == 0
    assert kpis["peds_only"]["failed"] == 0
    assert kpis["peds_only"]["timeouts"] == 0
    assert kpis["peds_only"]["success_rate"] is None
    assert kpis["peds_only"]["mean_runtime_s"] == 1230.0

    assert kpis["dwb"]["episodes"] == 3
    assert kpis["dwb"]["no_task"] == 1
    assert kpis["dwb"]["success"] == 1
    assert kpis["dwb"]["failed"] == 1
    assert kpis["dwb"]["timeouts"] == 1
    assert kpis["dwb"]["success_rate"] == 0.5
