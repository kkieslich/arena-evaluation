"""Regression tests for Stage 2 RC2 fixes: loop/shuttle timeout episode coverage and metrics, non-environment
pedestrian TF frames, ARENA_WORLD_PATH barrier-map lookup, and preflight validation of local_planner='cohan'."""

from __future__ import annotations

import json
import pathlib

import polars as pl
import pytest
from robot_params_factory import make_robot_params

from arena_evaluation.benchmark import runner_plan
from arena_evaluation.benchmark.config import Contest, Contestant
from arena_evaluation.processing.acoustics.door_map import resolve_world_dir
from arena_evaluation.processing.dimension_rows import episode_dimensions
from arena_evaluation.processing.metrics.base import NULL_REASON_SUFFIX
from arena_evaluation.processing.metrics.performance.time_metrics import (
    TimeMetricsCalculator,
)
from arena_evaluation.processing.parquet_store import TopicParquetStore
from arena_evaluation.processing.pipeline import ProcessingPipeline, _failed_evaluation
from arena_evaluation.storage.contracts import enforce_benchmark_contract
from arena_evaluation.storage.folder_manager import FolderManager
from arena_evaluation.storage.layout import episode_is_complete
from arena_evaluation.storage.manifest import MetadataWriter
from arena_evaluation.storage.registry.telemetry import EpisodeLifecycle, RobotDescriptor, RobotParamRows
from arena_evaluation.storage.schemas import (
    AlignedEpisodeBundle,
    EpisodeDescriptor,
    RunMetadata,
    TopicBundle,
)
from arena_evaluation.storage.star_schema import conform

SEC = 1_000_000_000


def test_preflight_contest_recognizes_cohan_local_planner_alias_and_fallback_share(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`local_planner: cohan` resolves to `hateb/controller_config.yaml` (in arena_robots or arena_bringup fallback)
    without failing preflight, while unknown planners still fail and report `cohan` among available controllers."""
    robots_share = tmp_path / "arena_robots"
    bringup_share = tmp_path / "arena_bringup"
    (robots_share / "config" / "nav2" / "controllers" / "mppi").mkdir(parents=True)
    (robots_share / "config" / "nav2" / "controllers" / "mppi" / "controller_config.yaml").write_text("{}")
    (robots_share / "config" / "nav2" / "controllers" / "hateb").mkdir(parents=True)
    (robots_share / "config" / "nav2" / "controllers" / "hateb" / "controller_config.yaml").write_text("{}")
    (bringup_share / "configs" / "nav2" / "controllers" / "ext_ctrl").mkdir(parents=True)
    (bringup_share / "configs" / "nav2" / "controllers" / "ext_ctrl" / "controller_config.yaml").write_text("{}")

    def fake_share(pkg: str) -> str:
        if pkg == "arena_robots":
            return str(robots_share)
        if pkg == "arena_bringup":
            return str(bringup_share)
        raise runner_plan.PackageNotFoundError(pkg)

    monkeypatch.setattr(runner_plan, "get_package_share_directory", fake_share)

    cohan_contestant = Contestant(name="cohan", args={"mobile": {"driver": "nav2", "local_planner": "cohan"}})
    ext_contestant = Contestant(name="ext", args={"mobile": {"driver": "nav2", "local_planner": "ext_ctrl"}})
    assert runner_plan.resolve_planner_identity(cohan_contestant) == ("cohan", "none")
    assert runner_plan._preflight_contest(Contest(name="c", description="", contestants=[cohan_contestant, ext_contestant])) == []

    bad = Contestant(
        name="bad",
        args={"mobile": {"driver": "nav2", "local_planner": "nonexistent_lp"}},
    )
    problems = runner_plan._preflight_contest(Contest(name="c_bad", description="", contestants=[bad]))
    assert len(problems) == 1
    assert "nonexistent_lp" in problems[0]
    assert "'cohan'" in problems[0]


def test_resolve_world_dir_honors_arena_world_path_and_imported_assets(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acoustic barrier-map lookup finds custom worlds under ARENA_WORLD_PATH and ARENA_ASSETS_DIR_IMPORTED."""
    pytest.importorskip("arena_simulation_setup")
    from test_acoustics_door_map import _write_world

    wp_root = tmp_path / "custom_worlds"
    world_dir = _write_world(wp_root / "s2_custom_ring")
    monkeypatch.setenv("ARENA_WORLD_PATH", f"{tmp_path / 'empty_dir'}:{wp_root}")
    monkeypatch.delenv("ARENA_ASSETS_DIR_IMPORTED", raising=False)

    resolved = resolve_world_dir("s2_custom_ring", run_dir=tmp_path / "run")
    assert resolved is not None
    assert resolved[0] == world_dir
    assert resolved[1] == "ARENA_WORLD_PATH"


def test_mcap_reader_skips_unscoped_pedestrian_tf_frames_without_aborting(
    tmp_path: pathlib.Path,
) -> None:
    """Pedestrian `/tf` frames such as `map -> 26/base_link` without an `env_N` prefix are skipped cleanly instead of
    aborting extraction of `map -> env_0/jackal/base_link`."""
    pytest.importorskip("mcap_ros2.writer")
    from test_mcap_reader_topics import TF_MESSAGE, _header, _write_bag

    from arena_evaluation.processing.mcap_reader import MCAPReader

    def _tf_msg(parent: str, child: str, x: float, y: float, sec: int) -> dict:
        return {
            "transforms": [
                {
                    "header": _header(sec, 0, parent),
                    "child_frame_id": child,
                    "transform": {
                        "translation": {"x": x, "y": y, "z": 0.0},
                        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                    },
                }
            ]
        }

    bag = _write_bag(
        tmp_path / "episode_000.mcap",
        [
            (
                "/tf",
                TF_MESSAGE,
                _tf_msg("map", "env_0/jackal/base_link", 18.0, 14.2, 1),
                1 * SEC,
            ),
            ("/tf", TF_MESSAGE, _tf_msg("map", "26/base_link", 21.5, 19.0, 2), 2 * SEC),
            (
                "/tf",
                TF_MESSAGE,
                _tf_msg("map", "env_0/jackal/base_link", 18.0, 20.5, 3),
                3 * SEC,
            ),
        ],
    )
    bundles = MCAPReader(bag).read(tmp_path / "topics")
    assert list(bundles) == ["env_0_jackal"]
    track = bundles["env_0_jackal"].robot_tracks.collect()
    assert track["y"].to_list() == pytest.approx([14.2, 20.5])


def test_round_trip_loop_time_to_goal_requires_sequential_leg_completion() -> None:
    """In a 2-leg shuttle `loop: [A, B]` (`start=A`, `map_poses=[B, A]`), sitting at `A` at `t=0` and timing out before
    returning via `B` reports `time_to_goal=None` (`no_samples`) rather than `0.0`, while completing `A -> B -> A`
    reports the round-trip arrival time."""
    calc = TimeMetricsCalculator(make_robot_params(robot_radius=0.25))
    phases = {
        "phases": [
            {"goto": [18.0, 27.0, 0.0], "tolerance_radius": 1.0},
            {"goto": [18.0, 14.0, 0.0], "tolerance_radius": 1.0},
        ],
        "conditions": [],
        "map_poses": [[18.0, 27.0, 0.0], [18.0, 14.0, 0.0]],
    }

    # Case 1: Robot starts at A=(18, 14), reaches B=(18, 27) at t=90s, times out halfway back at y=20 at t=180s.
    partial_df = pl.DataFrame(
        {
            "t_ns": [0, 90 * SEC, 180 * SEC],
            "x": [18.0, 18.0, 18.0],
            "y": [14.0, 27.0, 20.0],
            "yaw": [0.0, 0.0, 0.0],
        }
    )
    partial_ep = AlignedEpisodeBundle(
        episode_id=0,
        data=partial_df,
        start_pos=[18.0, 14.0, 0.0],
        goal_pos=[18.0, 14.0, 0.0],
        phases=phases,
    )
    res_partial = calc.calculate(partial_ep, {})
    assert res_partial["time_to_goal"] is None
    assert res_partial[f"time_to_goal{NULL_REASON_SUFFIX}"] == "no_samples"

    # Case 2: Robot completes A -> B (t=80s) -> A (t=165s).
    full_df = pl.DataFrame(
        {
            "t_ns": [0, 80 * SEC, 165 * SEC],
            "x": [18.0, 18.0, 18.0],
            "y": [14.0, 26.8, 14.3],
            "yaw": [0.0, 0.0, 0.0],
        }
    )
    full_ep = AlignedEpisodeBundle(
        episode_id=0,
        data=full_df,
        start_pos=[18.0, 14.0, 0.0],
        goal_pos=[18.0, 14.0, 0.0],
        phases=phases,
    )
    res_full = calc.calculate(full_ep, {})
    assert res_full["time_to_goal"] == pytest.approx(165.0)


def test_loop_timeout_episode_recovers_duration_and_passes_benchmark_contract(
    tmp_path: pathlib.Path,
) -> None:
    """A `loop:` shuttle episode terminating at `max_episode_duration_s` (`outcome_state=3, outcome_info='timeout'`),
    even when the MCAP captured only the initial RUNNING lifecycle row and pedestrian `26/base_link` TF frames, emits
    complete `dim_episodes` and `fact_episodes` rows and passes `enforce_benchmark_contract`."""
    pytest.importorskip("mcap_ros2.writer")
    from test_mcap_reader_topics import ODOMETRY, TF_MESSAGE, _header, _write_bag

    ep_dir = tmp_path / "loop_bench" / "episodes" / "episode_000"
    ep_dir.mkdir(parents=True)

    meta = RunMetadata(
        benchmark_id="loop_bench",
        planner="cflow_cohan_hat",
        local_planner="cohan",
        inter_planner="navigate_to_pose_w_replanning_and_recovery",
        map="map_empty",
        stage="shuttle_s1",
        robot_model=["jackal"],
        outcome_state=3,
        outcome_info="timeout",
        recording_started_at="2026-12-08T12:00:00+00:00",
        python_version="3.12",
        ros_distro="jazzy",
        modes={"robots": ["scenario"]},
        params={},
    )
    MetadataWriter.write(meta, ep_dir / "episode_000.yaml")

    messages = []
    for step in range(10):
        t_s = 5 + step * 20  # 5s .. 185s (180s duration)
        y_val = 14.0 + min(step, 5) * 2.6 - max(0, step - 5) * 1.5
        tf_msg = {
            "transforms": [
                {
                    "header": _header(t_s, 0, "map"),
                    "child_frame_id": "env_0/jackal/base_link",
                    "transform": {
                        "translation": {"x": 18.0, "y": y_val, "z": 0.0},
                        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                    },
                },
                {
                    "header": _header(t_s, 0, "map"),
                    "child_frame_id": "26/base_link",
                    "transform": {
                        "translation": {"x": 20.0, "y": 15.0, "z": 0.0},
                        "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                    },
                },
            ]
        }
        odom = {
            "header": _header(t_s, 0, "odom"),
            "pose": {
                "pose": {
                    "position": {"x": 18.0, "y": y_val, "z": 0.0},
                    "orientation": {"w": 1.0},
                }
            },
            "twist": {"twist": {"linear": {"x": 0.6}, "angular": {"z": 0.0}}},
        }
        messages.append(("/tf", TF_MESSAGE, tf_msg, t_s * SEC))
        messages.append(("/arena/env_0/arena_env_node/jackal/odom", ODOMETRY, odom, t_s * SEC))

    _write_bag(ep_dir / "episode_000.mcap", messages)

    # Verify dimension duration recovery when lifecycle only holds the RUNNING row at start_t_ns = 5s.
    pipeline = ProcessingPipeline(FolderManager(tmp_path), workers=1, measures=("performance",))
    ep = pipeline.folder_manager.discover_episodes("loop_bench")[0]
    bundles = pipeline.extract_episode(ep)
    assert bundles is not None
    running_only = pl.DataFrame(
        {
            "t_ns": [5 * SEC],
            "outcome_state": [1],
            "seed": [1],
            "start_t_ns": [5 * SEC],
        }
    )
    desc_df = conform(
        pl.DataFrame(
            {
                "t_ns": [5 * SEC],
                "env_id": ["env_0"],
                "robot_id": ["env_0_jackal"],
                "name": ["jackal"],
                "model": ["jackal"],
                "ns": ["env_0/jackal"],
                "frame": ["env_0/jackal/base_link"],
            }
        ),
        RobotDescriptor,
    )
    params_df = conform(
        pl.DataFrame(
            {
                "t_ns": [5 * SEC, 5 * SEC],
                "env_id": ["env_0", "env_0"],
                "robot_id": ["env_0_jackal", "env_0_jackal"],
                "param_key": ["robot_radius", "robot_mass_kg"],
                "param_value": ["0.267", "17.0"],
            }
        ),
        RobotParamRows,
    )
    b_copy = TopicBundle(
        robot_tracks=bundles["env_0_jackal"].robot_tracks,
        robot_odom=bundles["env_0_jackal"].robot_odom,
        robot_descriptor=desc_df,
        robot_params=params_df,
        episode_lifecycle=running_only,
    )
    dims = episode_dimensions(run_id="loop_bench", episode_id=0, metadata=meta, bundles={"env_0_jackal": b_copy})
    assert dims["dim_episodes"]["duration_s"].to_list() == [pytest.approx(180.0)]

    topics_dir = ep_dir / "topics"
    desc_df.write_parquet(topics_dir / "robot_descriptor.parquet")
    params_df.write_parquet(topics_dir / "robot_params.parquet")
    running_with_phases = conform(
        pl.DataFrame(
            {
                "t_ns": [5 * SEC],
                "env_id": ["env_0"],
                "episode_id": [1],
                "outcome_state": [1],
                "outcome_info": [""],
                "start_t_ns": [5 * SEC],
                "seed": [1],
                "conditions_yaml": ["[]"],
                "tasks_json": ["[]"],
                "phases_yaml": [
                    json.dumps(
                        {
                            "jackal": {
                                "phases": [
                                    {"goto": [18.0, 27.0, 0.0], "tolerance_radius": 1.0},
                                    {"goto": [18.0, 14.0, 0.0], "tolerance_radius": 1.0},
                                ],
                                "conditions": [],
                                "map_poses": [[18.0, 27.0, 0.0], [18.0, 14.0, 0.0]],
                            }
                        }
                    )
                ],
            }
        ),
        EpisodeLifecycle,
    )
    running_with_phases.write_parquet(topics_dir / "episode_lifecycle.parquet")
    TopicParquetStore.mark_complete(topics_dir)

    bdir = pipeline.process_benchmark("loop_bench", force_extract=False, force_process=True)
    assert bdir is not None
    enforce_benchmark_contract(bdir)

    fact_ep = pl.read_parquet(bdir / "episodes" / "episode_000" / "metrics" / "fact_episodes.parquet")
    fact_rob = pl.read_parquet(bdir / "episodes" / "episode_000" / "metrics" / "fact_robots.parquet")
    assert fact_ep["result"].to_list() == ["FAILED"]
    assert fact_ep["time_diff"].to_list() == [180 * SEC]
    assert fact_rob["path_length_m"][0] == pytest.approx(19.0)
    assert fact_rob["time_to_goal"][0] is None

    # Also verify _failed_evaluation on an extracted episode covers dim_episodes and does NOT stamp .complete!
    err_eval = _failed_evaluation(
        EpisodeDescriptor(
            episode_dir=str(ep_dir),
            benchmark_id="loop_bench",
            episode_id=0,
            planner="cflow_cohan_hat",
            stage="shuttle_s1",
            map="map_empty",
        ),
        RuntimeError("synthetic calculator failure"),
    )
    assert episode_is_complete(bdir / "episodes" / "episode_000" / "metrics", pipeline.calculators)

    assert err_eval.facts is not None
    assert err_eval.facts.episodes.height == 1
    assert str(err_eval.facts.episodes["invalid_reason"][0]) == "evaluation_error:RuntimeError"
    null_reason_str = str(err_eval.facts.episodes["null_reason"][0])
    assert ":exception:RuntimeError" in null_reason_str
    assert "topic_missing:robot_tracks" not in null_reason_str
    err_metrics = tmp_path / "err_metrics"
    err_eval_copy = type(err_eval)(
        episode_id=err_eval.episode_id,
        rows=err_eval.rows,
        metrics_dir=err_metrics,
        facts=err_eval.facts,
    )
    pipeline.publish_evaluation(err_eval_copy, pipeline.calculators)
    assert (err_metrics / "fact_episodes.parquet").is_file()
    assert not episode_is_complete(err_metrics, pipeline.calculators)

    # Whereas an extraction error without extracted topics has facts=None and must NOT stamp .complete over an empty dir!
    unextracted_err = _failed_evaluation(
        EpisodeDescriptor(
            episode_dir=str(tmp_path / "unextracted_ep"),
            benchmark_id="loop_bench",
            episode_id=1,
            planner="cflow_cohan_hat",
            stage="shuttle_s1",
            map="map_empty",
        ),
        RuntimeError("synthetic extraction failure"),
    )
    assert unextracted_err.facts is None
    empty_metrics = tmp_path / "empty_err_metrics"
    empty_metrics.mkdir(parents=True)
    pipeline.publish_evaluation(
        type(unextracted_err)(
            episode_id=1,
            rows=unextracted_err.rows,
            metrics_dir=empty_metrics,
            facts=None,
        ),
        pipeline.calculators,
    )
    assert not episode_is_complete(empty_metrics, pipeline.calculators)
