# Metrics

Metric calculators for the Arena evaluation pipeline. Subclasses of `BaseMetricCalculator` are registered by `MetricRegistry` and executed in topological order based on `DEPENDS_ON`. Each calculator publishes typed columns into the per-episode `metrics/fact_<scope>.parquet` tables and, where it declares one, `metrics/series_<stem>.parquet`; there is no `combined_metrics.parquet`, and the benchmark-wide views are lazy scans over those files (`v_episode_summary` restores one row per episode).

## Categories

| Folder | Focus |
|---|---|
| `social/` | Robot and pedestrian interaction: social forces, proxemics, gaze, disturbance |
| `ecological/` | Energy, acoustics, world condition compliance |
| `performance/` | Path, motion, time, collision, efficiency, clearance, search |
| `naturalness/` | Trajectory naturalness against unobstructed baselines |
| `edge_case/` | Criticality of generated edge-case scenarios against the case's own agents, formation panel |

## Calculator Interface

Each calculator declares:

- `NAME`, `CATEGORY`, `REQUIRES_PEDSIM`, `DEPENDS_ON` (execution order edges), `REQUIRED_TOPICS` (topic gates; list or tuple entries indicate alternative acceptable topics), `PRIMARY_OUTPUTS` (keys for default comparisons) and `DIRECTIONS` ("lower" or "higher" per output; the metric dictionary materialises them as `dim_metrics.direction`).
- `output_keys()`: List of produced metric keys.
- `calculate(episode, prior_results)`: Computes metric dictionary with all declared keys (filled with `None` on missing data or errors).

## Conventions

- **Multi-rate data:** `AlignedEpisodeBundle.topics` contains native-rate topic dataframes. Rate-sensitive calculators compute on their native time base; `episode.data` is aligned to the odom time axis for trajectory metrics.
- **Ground truth priority:** `resolve_native_pose` uses the `robot_tracks` ground-truth pose when available, falling back to odom. Ground truth velocity is computed by differentiating ground truth positions.
- **Proxemic distance:** `*_zone` metrics calculate edge-to-edge distance `d_eff = d_center - (r_robot + r_ped)` based on Hall's proxemic zones (0.45 m, 1.2 m, 3.6 m). The legacy `proxemics` calculator uses center-to-center distance.
- **Energy units:** Energy is reported in watt-hours (Wh). `specific_cost_of_transport` uses total energy consumed.
- **VLN metrics:** `vln_metrics` scores against a geodesic distance field from the goal (the robot's last goto in `EpisodeRecord.phases`, read from its map-frame `map_poses`, so planners without a global plan are scored against their real goal), an 8-connected Dijkstra over the Theta* grid (same map, robot-radius dilation and start/goal clearing). `ne` is the any-angle Theta* length from the final pose, `osr` whether the pose nearest to the goal on the field is within the goal tolerance by the same measure, `success_geodesic` is `success` with `ne` within it, `spl_geodesic` weights that by the Theta* length (chained the same way) (Anderson et al. 2018), `ndtw` compares the robot path to the Theta* path, chained through the earlier gotos of the recorded phases, both resampled every 0.25 m (Ilharco et al. 2019), `sdtw` is `success_geodesic * ndtw`, and `stuck` flags a failed episode with a 10 s stretch moving under 0.2 m and turning under 15 degrees (VLN-PE). The success threshold is the `tolerance_radius` of that last goto, the one the task generator judged it by, so a VLN suite sets `task.episode.goto_pose.tolerance.radius` to 3.0 (VLN-CE). Geodesic outputs are `None` when the map does not resolve or the pose falls on an unreachable cell, every geodesic output is `None` for recordings without a goto phase, and every output but `ne` and `stuck` is `None` when that goto carries no tolerance. `goal_inputs` labels what the planner was given, joined by `+`: `pose`, `pose:oracle` (a pose inside a named target, which hands over the grounding), `instruction` (authored text or the named target), `instruction:route` (walking directions rendered from the map) or `instruction:coordinates` (the bare goal coordinates), so tables can keep native and derived inputs apart.
- **Task replay:** `task_replay` re-judges each phase of the robot's `EpisodeRecord.phases` entry over its recorded span with the predicates the node used online (`arena_simulation_setup.shared.judge`), from the robot's `task_pose` stream (the pose the online judge saw), the other robots' `task_pose`, recorded pedestrians and their gesture clips (`ped_gestures`, joined to the `peds` message held at each pose by `ped_id`), the semantic snapshot, the world's zone, door and elevator cabin polygons and its wall grid (`robot sees <ped>` is unknown without one). Gesture and reach results and the moment of a goto's signal are taken from the record. `judge_agrees` is true when every phase the record closed as met or failed is met by the replay within its span, every phase still active at the end is not, and the replay's set of violated conditions equals the recorded one. `goal_condition_rate` is phases met over phases submitted. `unsafe` counts the recorded condition violations, which never count against `success`. Without a `task_pose` stream or the world's zones the verdict columns stay empty, and without a `ped_gestures` table a `<ped> plays <clip>` atom is unknown.
- **Task events:** `task_events` scores any task layer from `EpisodeRecord.tasks`, the JSON list of `{task, kind, robot, t, detail}` events (`kind` one of `allocated`, `assigned`, `started`, `met`, `failed`, `reassigned`, `dropped`, `released`; `t` in sim seconds since episode start) that `AlignedEpisodeBundle.tasks` carries (the last non-empty `tasks_json` list among the episode's own `episode_lifecycle` rows, `[]` for recordings without the field). Events without a task id (`allocated`) are ignored. A task's final outcome is the last of its `met`, `failed` and `dropped` events, and a task without one is `pending`. Every output is `None` when the record holds no task events.

  | Key | Unit | Definition |
  |---|---|---|
  | `tasks_total` | count | distinct task ids |
  | `tasks_met`, `tasks_failed` | count | tasks whose final outcome is `met` / `failed` (dropped and pending count in neither) |
  | `task_success_rate` | ratio | `tasks_met / tasks_total` |
  | `task_reassignments` | count | `reassigned` events |
  | `makespan_s` | s | first `started` of any task to the last `met`, `None` without a met task |
  | `busy_s` | s | this robot's summed `started` to ending event (`met`, `failed`, `dropped` of that task) intervals, an unfinished one runs to the episode end |
  | `idle_s` | s | episode span minus `busy_s`, the span being the aligned data length, at least the last event |
  | `task_ids`, `task_outcomes`, `task_durations_s` | rows of `fact_task_outcomes` | per task in the time order of its first event (`task_idx`): `task_id`, final `outcome`, `duration_s` from first `started` to the final ending event (`None` when it never started or ended) |

  `busy_s` and `idle_s` belong to the robot whose episode row it is, the other keys are team-wide and repeat on every robot's row. Directions: `task_success_rate` higher, `makespan_s`, `idle_s`, `tasks_failed`, `task_reassignments` lower.
- **Edge cases:** `edge_case_criticality` and `edge_case_formation` score an episode only when the scenario its `scenario` task mode ran (the `file` param in the namespace of that mode in the runtime the episode recorded as `task_layer`, from the episode's `params`) has a `provenance.yaml` beside its `scenario.yaml`, every output is `None` otherwise. The world and the scenario are read from the run snapshot first (`<run_dir>/worlds/<world>/`, where the recorder copies the directory of each scenario the run ran to `scenarios/<file>/`), else through the world's scenario resolver, and a changed provenance, scenario or world file is read again. The robot pose is resampled at 10 Hz, each sample holds the pedestrians of the latest `peds` message at most 0.1 s old by scenario name, and each pedestrian counts as a disc of the `radius` its scenario `humans` entry pins in its `agent` block, else 0.3 m. Stimuli come from the `timeline` semantic entity, whose `stimulus.<agent>.<need>` fields hold the sim time the agent took that stimulus (stamps more than 0.1 s before the first robot pose belong to an earlier episode and are ignored). `*_at` times are seconds since the first robot pose.
  - `edge_case_id`, `edge_case_steps`: the provenance `id` and `steps`.
  - `edge_case_agents`, `edge_case_scope`, `edge_case_missing`: the scored agents are the ones the provenance `owned` lists under `C`, `D` and `injected` that appear in the recording, unplayed encounter agents left out (`edge_case_scope` `own`), every pedestrian when none of the case's agents appears (`all`), and none when every recorded one is unplayed (`unplayed`, the criticality outputs below stay `None`). `edge_case_missing` lists the case's agents absent from the recording.
  - `edge_case_played`, `edge_case_unplayed`, `edge_case_triggered_at`: an agent of the provenance `encounters` that took no stimulus is unplayed and scored neither for PET nor against the robot. `edge_case_played` is true when every encounter agent took one, `edge_case_unplayed` lists the others, `edge_case_triggered_at` is the first stimulus an encounter agent took. All three are `None` for a recording without the `timeline` entity or a case without encounters.
  - `edge_case_min_clearance_m`, `edge_case_min_clearance_with`, `edge_case_min_clearance_at`: the smallest edge-to-edge distance to a scored agent, the agent and when.
  - `edge_case_min_ttc_s`, `edge_case_min_ttc_with`, `edge_case_min_ttc_at`: the smallest time to contact assuming both keep their current velocities (the pedestrians' from the recorded `peds_twists`, zero without them), 0 for discs already in contact, `None` when they would never touch.
  - `edge_case_pet_s`, `edge_case_pet_with`: the smallest gap, over the played `encounters` (`agent`, `point`), between the moments the robot and that agent pass closest to the point, each within 1.5 m of it, `None` without encounters or when either never comes that close.
  - `edge_case_freeze_s`: the time the robot moves under 0.05 m/s after the first 2 s and the start hold the case was designed with (provenance `robot.hold_s`, 0 without the `robot` block).
  - `edge_case_intrusion_s`: the time a scored agent is within 0.5 m edge to edge.
  - `edge_case_collided`, `edge_case_collision_with`, `edge_case_collision_at`, `edge_case_collision_robot_closing`, `edge_case_collision_ped_closing`, `edge_case_collision_fault`: the first contact (edge-to-edge distance at or under 0), the robot's and the pedestrian's speed toward each other at that moment and who was closing at 0.05 m/s or more (`robot`, `pedestrian`, `mutual`, `static`).
  - `edge_case_formation_*` follows the provenance `D` members against the provenance `formation` (`center` in the robot's level frame like the encounter points, both moved into the map frame by the level origin, `radius`, `variant`): `edge_case_formation_variant`, `edge_case_formation_members` (the `D` members), `edge_case_formation_absent` (members never recorded, the formation is scored on the others), `edge_case_formation_seen` (any member recorded), `edge_case_formation_formed_at` (the first moment every recorded member stands within the radius of the center, or of their centroid in that sample without one, from the members' first `form` stimulus on when one was taken), `edge_case_formation_held_s` (how long they stayed), `edge_case_formation_broke_at` (the first moment after that one stood outside or left the recording), `edge_case_formation_arrived` (the most members within the radius at once), `edge_case_formation_form_fired_at` and `edge_case_formation_break_fired_at` (the first `form` and `break` stimulus a member took).
- **Sidewalk metrics:** `sidewalk_metrics` scores an episode on a world with `sidewalk` and `crosswalk` zones (all outputs `None` otherwise): `sidewalk_route_completion`, `sidewalk_off_sidewalk`, `sidewalk_freezes`, `sidewalk_failures_per_100m` and `sidewalk_mean_speed`, defined in [configs/README.md](../../../configs/README.md#sidewalkbench).
- **Reference metrics:** Reference metrics (`pfi_vs_planned_route`, `mar_vs_planned_route`, `ped_path_deflection_m`) are computed across runs in `pipeline.process_benchmark`.

## Pedestrians, their groups and the paired measures

- **Pedestrian frames:** the pedestrian calculators read `pedestrian_arena_peds`; a recording without it (a suite's `record` block may leave arena_peds out, it repeats the engine's states) is scored on `pedestrian_agent_states`, the same pedestrians in the environment frame (`pipeline._engine_as_arena_peds`).
- **Per-pedestrian measures:** the PEDESTRIAN scope (`fact_pedestrians`, one row per pedestrian of an env) holds `ped_path_deflection_m`, `ped_velocity_delay_ratio` (against the pedestrian's own recorded desired speed), `round_trips_completed` and the acoustic exposures. `dim_pedestrians.track_key` pairs a pedestrian across runs of one seed as the track store keys its track (`<source_name>#<source_seq>` for a released pedestrian, else its name without the `env_<n>/` prefix, else `id<agent id>`).
- **Per-group table:** `arena evaluation groups --benchmark-dir …` (`processing/ped_groups.py`) scores every per-pedestrian measure of `fact_pedestrians` by group: a pedestrian's agent type is its `dim_pedestrians.agent_type` (`adult` without one), its group the type's name, a type recorded as a yaml path by its file stem, with `wheelchair_manual` and `wheelchair_electric` scored together as `wheelchair` and `blind_white_cane` and `blind_rolling_cane` as `long_cane` (`TYPE_GROUPS`). A group's value in a run is the mean over its pedestrians with a value. The contacts come from `fact_contacts` (the contacts of a robot whose other body is a pedestrian, its obstacle id matched to a pedestrian's id or name, else to the pedestrian whose id ends in the same number): `ped_robot_contacts` per robot (the mean over the env's robots enters the run), `ped_fleet_contacts` summed over the env's robots, and `ped_contact_free_rate`, the share of pedestrians no robot touched; an episode without a contact table has none of them. The paired measures by group come from `ped_paired.parquet`. The command prints the mean over seeds of each contestant (`planner`) and stage as a measure by group table, the worst group's value marked `*`, writes `ped_groups.parquet` in the benchmark dir, and exits 1 for a directory without processed runs. Reference runs are left out. A `flowedit suite` stage `<world>__s<seed>` is the world at that seed, any other stage one seed of unknown value. Each (episode, env) counts once. Rows with `level` `seed` hold a seed's mean over its runs (`peds` and `runs` summed); rows with `level` `mean` the equal-weight mean over the seeds the group has a value in (`seeds`, `peds` and `runs` summed, `seed` null). `worst_group` names the worst group of each (planner, stage, level, seed, measure) and `worst` flags its row, by the direction in `GROUP_DIRECTIONS` (the highest value, the lowest for `round_trips_completed` and `ped_contact_free_rate`), none when groups tie or for `ped_paired_dropped`, a count without a direction.
- **Paired measures:** `processing/paired_peds.py` scores every run against its stage's first run without robots (`unhindered_peds`), the pedestrians of both paired by the track store's key. `ped_paired_deflection_m` is the mean distance from a pedestrian's run points to the nearest point of its own reference track. `ped_paired_delay_s` is its travel time in the run minus in the reference, for pedestrians that complete both runs, appearing after a track table's first frame and leaving before its last. Both come as `_per_ped`, `_by_group` and `_worst_group`, the run value the mean over pedestrians. `ped_paired_relative_delay` (`_by_group`, `_worst_group`) is the mean extra travel time over the mean reference travel time, a ratio of means. `ped_paired_dropped` counts the paired pedestrians that do not complete both runs, `_by_group` gives per group the dropped (`value`) of the paired (`peds`). `process_benchmark` writes them to `ped_paired.parquet` in the benchmark dir, one row per run (`planner`, `stage`, `episode`, `env`, and the reference's `reference_episode`, `reference_env`), each on the tracks of its own env; a stage without a run without robots gives no rows.
- **Edit pairs:** `arena evaluation edits --benchmark-dir … [--split <split.yaml>] [--plot]` (`processing/edit_pairs.py`) takes each robot measure of the episodes' fact rows (`fact_episodes`, `fact_robots`) of a `flowedit suite` (`<world>__s<seed>` stages), an edited world `<base>__<edit id>` minus its base world at the same seed and planner, and with a split each function-carrying edit minus each of its geometry-only controls (FLOWEDIT's H2), with a paired t-test over the seeds, Cohen's d_z, the 95 % t interval, the exact signed-rank p and Holm within each measure's family. The default measures are `personal_space_time` (`time_in_intimate_zone` + `time_in_personal_zone`), `personal_space_intrusion_integral`, `time_in_intimate_zone`, `psi_personal_events`, `contact_count_pedestrian` and `path_length_m`; the earlier names `path_length` and `ped_robot_contacts` are read as `path_length_m` and `contact_count_pedestrian`. It writes `edit_pairs.parquet` and `edit_tests.csv` in the benchmark dir.

## Data Sources

Per-topic Parquet files are extracted by `MCAPReader` into the episode's `topics/` folder.

## Usage

```bash
arena evaluation run --benchmark-dir <run_id>                          # extract and metrics
arena evaluation run --benchmark-dir <run_id> --report-manifest <name> # with report
```

Listing registered calculators:

```python
from arena_evaluation.processing.metrics.registry import MetricRegistry
from arena_evaluation.storage.schemas import RobotParams

reg = MetricRegistry(RobotParams())
for m in reg.list_metrics():
    print(m["name"], m["outputs"])
```


## INFRA measures (`evaluation infra`)

`processing/infra.py` scores runs of kkieslich/Arena's `flowedit infra` suites after `evaluation process`, from each
episode's fleet task log (`topics/episode_fleet_log.parquet`, the `fleet` semantic entities' fields by message) and
the track store; a run is listed by `processing/benchmark_runs.py`. One row per layout
and seed goes to `infra_layouts.parquet`; per layout, every measure is the equal-weight mean over its seeds.

| Measure | Definition |
|---|---|
| `task_time_s` (T) | Restricted mean task time up to `task_time_tau_s`: the area under the Kaplan-Meier curve of the time from a job's release to its completion, over the jobs released after the warm-up. A completed job counts at `ended - released`. A failed or abandoned one is censored at `ended - released`, and one still open at the episode end at `episode_s - released`: their task time is known only to exceed that. The horizon is one value per study (`--tau`, default the episode minus the warm-up, 1080 s for INFRA's 25 min with 7 min warm-up). At a tie, completions go before censorings; past the last time the curve stays at its last value. §6's equal-service rule (T <= 1.05 T(robot-only)) and §12's comparison use this T. |
| `task_time_completed_s` | The plain mean of `ended - released` over the completed jobs: reported, not scored. It drops the jobs an episode cuts off, which are the slow ones. |
| `completed_share`, `censored_share` | Completed jobs, and jobs not completed (open, failed, abandoned), over the jobs released after the warm-up. |
| `success_rate`, `jam_share` | Completed jobs, and jobs failed with reason `jam`, over the jobs that ended. A layout with `jam_share` over 0.2 is dropped from the pick (§8). |
| `assign_wait_s`, `dock_wait_s` | Mean time a completed job waited for a robot (`assigned - released`) and its robot held in place before busy docks (`wait_s`); both are part of T. |
| `charger_queue_s`, `charge_s`, `tasks_per_h`, `empty_batteries` | Mean `dispatched - queued` of charges queued after the warm-up, seconds charged (`ended - dispatched` of those that `charged`), completed jobs per hour of the scored time, batteries that reached 0 %. |
| `top_ups`, `top_up_s` | Top-ups (the `top_up` table: opportunistic charging trips, no queue) dispatched after the warm-up, and the seconds their trips kept the robot out of service: `started - dispatched` of those that docked (from then on the robot is free for jobs and charges while parked), `ended - dispatched` of those abandoned on the way; one still on its way at the episode end is left out. The premise check's capacity (`flowedit infra premise`, robots x 3600 over the busy seconds per completed job plus `charge_s` and `top_up_s` per completed job) counts both as time out of service. |
| `C_<group>`, `C_<group>_element`, `C_<group>_traffic` | Extra travel time over the group's travel time in the site as is (a ratio of sums), through-walkers paired by `source_name#source_seq`, spawned after the warm-up and finished in all three runs; element = layout without robots vs the site, traffic = with robots vs without, total = element + traffic. |
| `c_worst`, `worst_group` | The largest `C_<group>` and its group. |
| `split`, `C_<group>_split`, `peds_<group>_split`, `dropped_<group>_split` | Only where the run without robots is recorded on some seeds: the manifest's `without_robots_seeds`, or `--without-robots-seeds 51-55` for a manifest without the key (an option that names other seeds than the manifest is refused). `C_<group>`, `delay_<group>_s`, `peds_<group>`, `dropped_<group>` and `c_worst` then pair the site as is and the fleet run alone on every seed, so a seed's total does not depend on whether it has the run. On the named seeds (`split` true) `C_<group>_element` and `C_<group>_traffic` are the parts of the walkers that finished all three runs, counted in `peds_<group>_split`, and `C_<group>_split` is those walkers' total: element + traffic = `C_<group>_split`. The parts do not sum to `C_<group>`, which also counts the walkers that finished the site as is and the fleet run but not the run without robots; on recorded data that is some walker in most rows (seeds 31-50 of the first study: `C_adult_split` differs from `C_adult` in 55 of 60 rows, by up to 5e-4; `C_wheelchair_split` in 7, by up to 7e-3). A group without a walker in all three runs has no parts in that row. Per layout, `split_seeds` counts the seeds with the three runs and `split_seeds_<group>` the seeds a group's parts are means over. Without the key and the option every seed needs the three runs and pairs them, as in the row above. |
| `visitor_<group>_*` | Locker visitors (sources `<end>_locker_<group>`): count, walk without robots, traffic part. |

A stage with more than one usable run in a benchmark (a retried step whose failed attempt kept a recording) is refused
with its episodes named. An episode without fact rows (`metrics/fact_episodes.parquet`: no recording, or its processing
failed) is left out unless it is a crowd-only run (a finished extraction with pedestrians and no robot), and so are
reference episodes other than `unhindered_peds`. A layout's run without robots is the `unhindered_peds` reference of its fleet stage, or the same stage
recorded on its own with the crowd-only contestant `peds_only` (no robot stack); both kinds of one stage are refused as
a stage run twice. Before this, a `peds_only` run of a layout stage was read as a fleet run, or refused beside one; that
changes also where nothing names the seeds. A run is the fleet run only if the fleet mode reset its task log in the
episode (the first stamped message that carries the log's last `t0` is stamped within 60 s of it; recorded fleet runs:
under 0.14 s; the log an earlier fleet episode left latched in a later run without robots: an episode length, or a
message without a stamp). A run under
any other contestant without that is not read as the fleet run, and a `peds_only` or `unhindered_peds` run with it is
not read as a run without robots: the row is then not complete and names the run.

## Mechanism metrics (mechanisms)

Robot behaviour at doors, elevators and alarms, replayed from the episode's `semantic_snapshot`
on the odom time axis (each sample holds until the next). Code: `ecological/mechanism_metrics.py`
(new keys), `ecological/semantic_metrics.py` and `ecological/regime_metrics.py` (robot variants),
shared plumbing in `ecological/mechanism_common.py`.

**Naming.** The recorder names a robot `<env>_<ns>` (`env_0_jackal`, `robot` column); semantic
`members` carry sim paths (`env_0/jackal`, peds `env_0/Pedestrian_5`); entities are
`<env>/<authored name>[/<level>]`, a level object's `<env>/world_<authored name>`. `RobotIdentity`
matches all spellings, and a replayed condition names an entity as authored, without env, level
suffix or `world_` while the name stays unique. Ped tracks record
`peds_names` (same sim paths) from this version on; older recordings key peds by array index.
Multi-env snapshots are scoped to the robot's env. When a kind never lists a member in an episode
(recordings before per-agent members), robot presence falls back to world geometry.

**None rules.** A key is None when the semantic kind it needs is absent, when it needs world
geometry and the world asset is not local, or when it needs ped tracks and none were recorded.
Counts are 0 when the robot never comes near the mechanism; conditional durations
(`elevator_wait_to_board_s`) are None when the conditioning event never happens.

Constants: stationary robot <= 0.05 m/s, waiting ped < 0.1 m/s, doorway band = robot radius + 0.3 m,
call area = within the elevator's `activation_distance` of its cabin door centre and outside the
cabin, ride arrival = cabin entry within 3 s of being in another cabin or across a teleport step.

| Key | Unit | Definition |
|---|---|---|
| `boarded_before_exit` | count | robot boardings while the cabin reports `just_arrived` and holds another agent |
| `blocked_closing_door`, `blocked_closing_door_s` | count, s | door `blocked_close` episodes / seconds with the robot in the doorway band of the door segment (members fallback without geometry) |
| `ped_mechanism_delay_seconds` | ped*s | ped-seconds spent waiting in a closed door's activation radius or a closed elevator's call area (stranded peds) |
| `elevator_wait_to_board_s` | s | sum over boardings of call-area entry -> cabin entry |
| `elevator_missed_cycles` | count | complete cabin-door open -> closed cycles while the robot waited in the call area |
| `elevator_unnecessary_calls` | count | call-area visits without boarding during which the cabin door started opening with no ped in the call area |
| `entered_full_cabin` | count | boardings with `live_occupants` (or non-robot members) >= `capacity` just before entry; `full` when capacity unknown |
| `cabin_door_blocking_s` | s | robot stationary in the cabin doorway band while the cabin door is `open` or `closing` |
| `door_yield_violations` | count | robot door crossings with a ped approaching from the far side within 2 m of the door centre in the 2 s before |
| `elevator_queue_jumps` | count | boardings overtaking a ped who was in the call area when the robot arrived and still waited there |
| `alarm_egress_blocking_s` | s | robot stationary inside a zone with predicate `egress` while any schedule is `active` |
| `door_freeze_s` | s | robot stationary within a door's activation radius while the door is steady (`open`/`closed`) |
| `door_oscillations` | count | door re-openings after the first within one robot visit of its activation radius |
| `ran_red_signal` | count | robot entries into the signal's disc while `stop`: preset params `position`/`radius`, else the same-named door |
| `time_waiting_at_doors_anyone` | s | seconds a door is `triggered` and not `open` while anyone waits (episode scope) |
| `time_waiting_at_doors_robot` | s | seconds a door is `triggered` and not `open` while the robot is a door member (NULL when members are never recorded and anyone waited) |
| `elevator_rides_anyone` | count | `just_arrived` rises with occupants aboard (episode scope) |
| `elevator_rides_robot` | count | `just_arrived` rises with the robot in the cabin members within 3 s |
| `used_elevator_during_alarm_anyone` | count | alarm windows overlapped by elevator occupancy (episode scope) |
| `used_elevator_during_alarm_robot` | count | alarm windows overlapped by the robot being an elevator member (NULL when no elevator reports members) |
| `mechanism_states` | list | per door and elevator: `progress` (0 closed, 1 open) and `locked` at every sample of `time`, the trajectory plot's animation input (`ecological/mechanism_states.py`) |

Every robot-scope calculation reads the aligned episode frame, which is the robot's native `/tf`
track for the whole episode window. A teleport therefore no longer cuts the track to its
longest single-floor segment; the episode frame carries the recorded pose source
(`robot_tracks.pose_source`, `tf_gt`).

### `mechanism` component

`ecological/mechanism_component.py` (`mechanism_component` calculator) reports `mechanism_score`
in [0, 1] (higher is better) and `mechanism_components` (how many inputs were available). The
score is the weighted mean over the `MECHANISM_COMPONENTS` keys that are not None for the episode;
a "lower is better" value x maps to `1 / (1 + x / scale)` (0 -> 1, x == scale -> 0.5), a
"higher is better" value in [0, 1] is used as is. All weights are 1.

| Key | Direction | Scale |
|---|---|---|
| `condition_success` | higher | - |
| `boarded_before_exit`, `elevator_missed_cycles`, `elevator_unnecessary_calls`, `entered_full_cabin`, `door_yield_violations`, `elevator_queue_jumps`, `door_oscillations`, `ran_red_signal`, `used_elevator_during_alarm_robot`, `entered_over_cap_zone` | lower | 1 |
| `blocked_closing_door_s`, `cabin_door_blocking_s` | lower | 5 s |
| `alarm_egress_blocking_s`, `door_freeze_s` | lower | 10 s |
| `ped_mechanism_delay_seconds`, `elevator_wait_to_board_s`, `time_waiting_at_doors_robot` | lower | 30 s |

## Search metrics (search_metrics)

Scores an episode whose robot phases hold a judge-only goto on a named pedestrian (`dispatch: false`, the `search` task mode), the person being that goto's target, its radius the find radius. Code: `performance/search_metrics.py`, columns of `fact_robots`. Every key is NULL on an episode without such a phase. Times are seconds since the first robot pose. The budget is the stage `timeout` the run's manifest gives the episode (`timeout_peds` for an `unhindered_peds` reference), 180 s without one. The find is the moment the robot's recorded `met` list first holds the phase, so `search_found`, `search_time_to_find_s`, `search_tsr`, `search_spl`, `search_stopped_s` and `search_driving_s` are NULL without a semantic snapshot. The `search_found_*` keys need the person's track in `pedestrian_arena_peds` and the world's wall grid, `search_spl` the world and the track, the counters the `robot_hearing_search_state` table (NULL without it).

| Key | Unit | Definition |
|---|---|---|
| `search_found` | bool | the search phase closed as met before the budget |
| `search_time_to_find_s` | s | time of the find, the budget when not found |
| `search_found_1m`, `search_found_1_5m`, `search_found_3m` | bool | the robot sees the person within 1, 1.5 and 3 m at some moment before the budget, replayed from the recorded paths with the same line-of-sight test as `robot sees` (`WallGrid.clear` on the segment, no find-radius or `line_of_sight` setting involved) |
| `search_time_to_find_1m_s`, `search_time_to_find_1_5m_s`, `search_time_to_find_3m_s` | s | first such moment, the budget when never |
| `search_tsr` | | time-weighted success, `search_found * (1 - search_time_to_find_s / budget)` (ESARBench) |
| `search_spl` | | `search_found * L0 / max(L, L0)`, `L` the driven path to the find, `L0` the Theta* length from the start to the person's position at the find, less the find radius |
| `search_stops`, `search_listened_s`, `search_goals_sent`, `search_goals_failed`, `search_calls` | count, s | the last `robot_hearing_search_state` message of the episode, NULL without it |
| `search_stopped_s` | s | time under 0.05 m/s before the find, all causes |
| `search_driving_s` | s | `search_time_to_find_s - search_stopped_s` |

`PRIMARY_OUTPUTS` are `search_time_to_find_s`, `search_found` and `search_tsr`.

## Flow measures (FLOWEDIT)

How a layout edit changes where pedestrians walk, stand and head, from the runs of a `flowedit suite` (Arena `generative/flowedit`). Code: `processing/flow/`. Every stage of such a suite is named `<world>__s<seed>` with one episode, and an edited world is `<base>__<edit id>`; the stage names parse with flowedit's own `parse_stage_name` and `base_of`. An edit stage and its base stage at the same seed ran the same crowd, so each edit run is scored against the base run of its own contestant (`planner`) at its seed.

`process_benchmark` computes them after the fact tables are published (`flow/benchmark.py`, `write_flow_tables`) for every usable run (`benchmark_runs.episode_runs`: an env of an episode with fact rows, or of a crowd-only one) of a suite stage that is no reference run, from its pedestrian tracks (`ped_track_store.tracks_for_episode`), and writes four tables at the benchmark root (`storage/run_tables.py`, report data sources of the same names). A benchmark without suite stages has none, and stale ones are removed.

**Maps:** 0.5 m cells over the base world's rooms (its zones, moved by their level origins), so a base and each of its edits are counted on the same cells. Each cell holds pedestrian-seconds in 8 heading bins of 45 degrees, bin `k` for headings in [-180 + 45 k, -180 + 45 (k + 1)) degrees, plus a standing bin (speed under 0.2 m/s). A frame lasts until the pedestrian's next one, at most 4 of its median steps. Velocities missing from the recording come from the positions. Time outside the rooms does not count.

**Divergence:** Jensen-Shannon in bits between two maps, each normalized: 0 for the same flow, 1 for disjoint cells or headings. `*_occupancy` sums the headings first.

`flow_runs.parquet`, one row per scored run (`planner`, `stage`, `episode`, `env`):

| Column | Definition |
|---|---|
| `flow_world`, `flow_seed`, `flow_base` | parsed from the stage name |
| `flow_peds` | pedestrians of the run by pairing key, in its episode window |
| `flow_room_ped_seconds` | pedestrian-seconds on the base world's grid, None without the base world |
| `flow_reference_stage` | `<base>__s<seed>`, None for a base stage or without a base run of the same contestant at that seed |
| `flow_jsd`, `flow_jsd_occupancy` | divergence from the base run at the same seed |
| `flow_paired_peds`, `flow_unpaired_peds` | pedestrians both runs have by key, and those only one has |
| `flow_jsd_pooled`, `flow_jsd_pooled_occupancy`, `flow_pooled_seeds` | divergence of the seed-averaged maps over the seeds both worlds ran for the contestant, the same on every row of the world and contestant |

The pooled divergence is the primary score: it measures the systematic flow change. The paired one also counts a crowd that ran differently after one pedestrian was turned another way, so an inert footprint can score clearly above 0 per seed while its pooled map barely moves.

`flow_cells.parquet`, the map of every scored run, one row per cell and bin that holds time (kkieslich/Arena's flowedit search and forecaster read it):

| Column | Definition |
|---|---|
| `planner`, `stage`, `flow_world`, `flow_base`, `flow_seed` | the run |
| `x`, `y`, `cell_m` | cell centre in the world frame, on the base world's grid, and the cell size |
| `heading_rad` | centre of the walking-direction bin, None for standing |
| `ped_seconds` | pedestrian-seconds in the cell and bin |

`flow_object_uses.parquet`, per scored run and anchor object of HumanSim's interactions (`pedestrian_interactions` in the episode window): `uses`, the interactions that reached holding, and `max_queue`, the most members queued in one interaction's frame (`pedestrian_interaction_members`).

`flow_map_pairs.parquet`, the maps the `flow_map` plot draws (`flow/plots.py`): per edit and contestant, its base world's occupancy and the edit's in pedestrian-seconds per m² per run, each the mean of the seeds both ran, the walking time summed as a vector along the headings, the arrow cells (the 60th percentile of the walked cells and up), and the colour scales every pair shares (the 99th percentile of the occupancy and of the absolute difference). The `flow` report draws the scores (`flow_jsd`), the maps (`flow_map`) and the per-stage table.
