from __future__ import annotations

import itertools
import logging
import re
import typing

import attrs

if typing.TYPE_CHECKING:
    from arena_runtime.env.task_layer import TaskLayer, TaskModes

_DUR_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)?")

_DEFAULT_TIMEOUT_S = 60.0


def _parse_duration(s: str) -> float:
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        pass
    total = 0.0
    for n, unit in _DUR_RE.findall(s):
        total += float(n) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "": 1}[unit]
    if total == 0:
        raise ValueError(f"unparseable duration: {s!r}")
    return total


def _yamlable(v: object) -> object:
    if isinstance(v, (str, int, float, bool)):
        return v
    return repr(v)


_STAGE_OWNED_KEYS = frozenset({"world", "robot", "run_seed", "task_layer"})
_STAGE_OWNED_PREFIXES = ("task.", "record.")

_SUITE_METRIC_KEYS = frozenset({"max_collisions", "barn"})

_LEGACY_MODE_PREFIX = "tm_"

# Keys a stage carries that are not fields of Suite.Stage: they are parsed separately.
_STAGE_EXTRA_KEYS = ("timeout", "timeout_peds", "optim")

_SUITE_KEYS = frozenset({"name", "stages", "launch", "references", "metrics", "task_layer", "record", "metadata"})

METADATA_TEXT_KEYS = ("title", "project", "group", "purpose", "target")
METADATA_KEYS = (*METADATA_TEXT_KEYS, "tags")


def parse_metadata(obj: object) -> dict[str, typing.Any]:
    """Normalize structured experiment metadata (`title`, `project`, `group`, `purpose`, `target`, `tags`) plus custom scalar fields."""
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise ValueError(f"metadata must be a mapping, got {obj!r}")
    out: dict[str, typing.Any] = {}
    for raw_key, value in obj.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(f"metadata keys must be non-empty strings, got {raw_key!r}")
        key = raw_key.strip()
        if value is None:
            continue
        if key == "tags":
            if isinstance(value, str):
                tags = [part.strip() for part in value.split(",") if part.strip()]
            elif isinstance(value, (list, tuple)) and all(isinstance(item, (str, int, float)) and not isinstance(item, bool) for item in value):
                tags = [str(item).strip() for item in value if str(item).strip()]
            else:
                raise ValueError(f"metadata.tags must be a list of strings or comma-separated text, got {value!r}")
            if tags:
                out["tags"] = list(dict.fromkeys(tags))
        elif key in METADATA_TEXT_KEYS:
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ValueError(f"metadata.{key} must be text, got {value!r}")
            text = str(value).strip()
            if text:
                out[key] = text
        else:
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"metadata.{key} must be a scalar (str, int, float, bool), got {value!r}")
            if isinstance(value, str):
                text = value.strip()
                if text:
                    out[key] = text
            else:
                out[key] = value
    return out


def parse_meta_items(items: typing.Sequence[str] | None) -> dict[str, typing.Any]:
    """Parse repeatable `--meta KEY=VALUE` CLI flags (`tags=a,b` splits comma-separated tags)."""
    if not items:
        return {}
    raw: dict[str, typing.Any] = {}
    tags: list[str] = []
    saw_tags = False
    for item in items:
        key, sep, value = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"--meta expects KEY=VALUE, got {item!r}")
        if key == "tags":
            saw_tags = True
            tags.extend(part.strip() for part in value.split(",") if part.strip())
        else:
            raw[key] = value
    if saw_tags:
        raw["tags"] = tags
    return parse_metadata(raw)


#: The keys of a suite's `record` block, what the recorder keeps of a run (see `parse_record`)
RECORD_KEYS = frozenset({"exclude", "tf_frames", "rates_hz"})


def parse_record(obj: object) -> dict[str, typing.Any]:
    """A suite's `record` block, overrides of the recorder's config (`config/data_recorder_config.yaml`) for its runs:

    - `exclude`: recorder topic keys (`ingestion.topics.get_topics`) not recorded at all, e.g. `peds` (`arena_peds`,
      which processing rebuilds from the engine's `agent_states`) or `animation_states`;
    - `tf_frames`: `[regex, ms]` pairs matched against a transform's child frame before the config's own, a negative
      interval drops the frame, e.g. `["_agent_\\d+$", -1]` for the pedestrians' skeleton and body frames;
    - `rates_hz`: throttle rates in Hz by exact topic name, over the config's `record_rates_hz` (0 = unthrottled).
    """
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise ValueError(f"suite record: a mapping of {sorted(RECORD_KEYS)}, got {obj!r}")
    if "frequencies" in obj:
        raise ValueError("suite record: frequencies (ms by topic substring) is no longer read, the recorder throttles by rate: use rates_hz (exact topic name -> Hz, 0 = unthrottled)")
    unknown = sorted(set(obj) - RECORD_KEYS)
    if unknown:
        raise ValueError(f"suite record: unknown keys {unknown}, known: {sorted(RECORD_KEYS)}")
    out: dict[str, typing.Any] = {}
    if "exclude" in obj:
        exclude = obj["exclude"]
        if not isinstance(exclude, list) or not all(isinstance(k, str) for k in exclude):
            raise ValueError(f"suite record: exclude must be a list of topic keys, got {exclude!r}")
        out["exclude"] = list(dict.fromkeys(exclude))
    if "tf_frames" in obj:
        frames = []
        for entry in obj["tf_frames"] or []:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2 or not isinstance(entry[0], str):
                raise ValueError(f"suite record: tf_frames entries are [regex, ms], got {entry!r}")
            try:
                re.compile(entry[0])
            except re.error as exc:
                raise ValueError(f"suite record: tf_frames regex {entry[0]!r}: {exc}") from None
            frames.append([entry[0], float(entry[1])])
        out["tf_frames"] = frames
    if "rates_hz" in obj:
        rates = obj["rates_hz"]
        if not isinstance(rates, dict):
            raise ValueError(f"suite record: rates_hz must map topic names to Hz, got {rates!r}")
        out["rates_hz"] = {}
        for topic, rate in rates.items():
            value = float(rate)
            if value < 0:
                raise ValueError(f"suite record: rates_hz[{topic!r}] is {value}: a throttle rate is >= 0 Hz, 0 meaning unthrottled")
            out["rates_hz"][str(topic)] = value
    return out


_log = logging.getLogger(__name__)


#: The reference runs a suite's `references` can ask for: per stage and contestant the robot without pedestrians, and
#: per stage the pedestrians without the robot (its robots parked)
REFERENCE_TYPES = ("unobstructed_robot", "unhindered_peds")


def parse_references(value: object) -> tuple[bool, tuple[str, ...]]:
    """A suite's `references`: `true` (both reference runs), `false` (none), or a list of `REFERENCE_TYPES` (only those),
    as (any reference runs, which ones in `REFERENCE_TYPES` order)."""
    if value is None or isinstance(value, bool):
        return bool(value), REFERENCE_TYPES if value else ()
    names = [value] if isinstance(value, str) else value
    if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"suite references: true, false or a list of {list(REFERENCE_TYPES)}, got {value!r}")
    unknown = sorted(set(names) - set(REFERENCE_TYPES))
    if unknown:
        raise ValueError(f"suite references: unknown reference types {unknown}, known: {list(REFERENCE_TYPES)}")
    chosen = tuple(name for name in REFERENCE_TYPES if name in names)
    return bool(chosen), chosen


def _layer(task_layer_key: str = "") -> TaskLayer:
    from arena_runtime.env.task_layer import task_layer

    return task_layer(task_layer_key)


def _expand_modes(obj: dict, layer: TaskLayer) -> dict:
    """obj with its validated `modes` selection and every legacy `tm_<axis>` key removed."""
    out: dict = {}
    modes: dict[str, str] = {}
    for key, value in obj.items():
        if key == "modes":
            if not isinstance(value, dict):
                raise ValueError(f"invalid modes type: {type(value)}")
            pairs = [(str(axis), name) for axis, name in value.items()]
        elif key.startswith(_LEGACY_MODE_PREFIX):
            pairs = [(key.removeprefix(_LEGACY_MODE_PREFIX), value)]
        else:
            out[key] = value
            continue
        for axis, name in pairs:
            if not isinstance(name, str):
                raise ValueError(f"invalid {axis} type: {type(name)}")
            if axis in modes:
                raise ValueError(f"stage sets the {axis!r} mode twice")
            given = [part.strip() for part in name.split(",") if part.strip()]
            modes[axis] = ",".join(layer.validate_modes({axis: given})[axis])
    if modes:
        out["modes"] = modes
    return out


def stage_modes(stage: Suite.Stage, vocabulary: TaskModes) -> TaskModes:
    """The mode names the stage selects on every axis of the vocabulary, empty for an axis it leaves out."""
    return {axis: [name for name in stage.modes.get(axis, "").split(",") if name] for axis in vocabulary}


def _launch_value(key: str, value: object) -> str:
    """Canonical `key:=value` text of a suite launch value; only bool, number and string are launchable."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    raise ValueError(f"suite launch: {key!r} must be a bool, number or string, got {type(value).__name__}")


class Suite(typing.NamedTuple):
    @classmethod
    def parse(cls, name: str, obj: dict) -> Suite:
        unknown = sorted(set(obj) - _SUITE_KEYS)
        if unknown:
            _log.warning(
                "suite %r: unknown top-level keys %s ignored, known: %s",
                name,
                unknown,
                sorted(_SUITE_KEYS),
            )
        task_layer_key = str(obj.get("task_layer") or "")
        layer = _layer(task_layer_key)
        references, reference_types = parse_references(obj.get("references", False))
        return cls(
            name=name,
            stages=[cls.Stage.parse(stage, layer) for stage in obj["stages"]],
            launch_args=cls._parse_launch(obj.get("launch") or {}),
            references=references,
            reference_types=reference_types,
            metrics=cls._parse_metrics(obj.get("metrics") or {}),
            record=parse_record(obj.get("record")),
            task_layer=task_layer_key,
            metadata=parse_metadata(obj.get("metadata")),
        )

    @staticmethod
    def _parse_launch(obj: dict) -> dict[str, str]:
        launch = {str(k): _launch_value(str(k), v) for k, v in obj.items()}
        owned = [k for k in launch if k in _STAGE_OWNED_KEYS or k.startswith(_STAGE_OWNED_PREFIXES)]
        if owned:
            raise ValueError(f"suite launch: {owned} are set per stage, not suite-wide")
        return launch

    @staticmethod
    def _parse_metrics(obj: dict) -> dict[str, typing.Any]:
        unknown = sorted(set(obj) - _SUITE_METRIC_KEYS)
        if unknown:
            raise ValueError(f"suite metrics: unknown keys {unknown}, known: {sorted(_SUITE_METRIC_KEYS)}")
        metrics: dict[str, typing.Any] = {}
        if "max_collisions" in obj:
            v = int(obj["max_collisions"])
            if v < 1:
                raise ValueError(f"suite metrics: max_collisions must be >= 1, got {v}")
            metrics["max_collisions"] = v
        if "barn" in obj:
            from arena_evaluation.processing.metrics.performance.barn_metrics import (
                parse_reference,
            )

            try:
                metrics["barn"] = parse_reference(obj["barn"])
            except ValueError as e:
                raise ValueError(f"suite metrics: {e}") from None
        return metrics

    class Index(int):
        pass

    class Stage(typing.NamedTuple):
        name: str
        episodes: int
        robot: str
        map: str
        modes: dict[str, str]
        config: dict
        seed: int | None
        timeout: float
        optim: dict | None = None
        timeout_peds: float | None = None

        @classmethod
        def parse(cls, obj: dict, layer: TaskLayer | None = None) -> Suite.Stage:
            obj = _expand_modes(obj, _layer() if layer is None else layer)
            obj.setdefault("config", {})
            raw_timeout, raw_timeout_peds, optim = (obj.pop(key, None) for key in _STAGE_EXTRA_KEYS)
            timeout_f = _DEFAULT_TIMEOUT_S if raw_timeout is None else _parse_duration(str(raw_timeout))
            timeout_peds_f = _parse_duration(str(raw_timeout_peds)) if raw_timeout_peds is not None else None
            modes = obj.pop("modes", {})
            obj.setdefault("seed", None)
            return cls(
                timeout=timeout_f,
                optim=optim,
                timeout_peds=timeout_peds_f,
                modes=modes,
                **obj,
            )

    name: str
    stages: list[Suite.Stage]
    launch_args: dict[str, str] = {}
    references: bool = False
    metrics: dict[str, typing.Any] = {}
    task_layer: str = ""
    #: overrides of the recorder's config for this suite's runs (`parse_record`), {} for none
    record: dict[str, typing.Any] = {}
    #: which reference runs `references` adds (`REFERENCE_TYPES`); a suite built with `references=True` gets both
    reference_types: tuple[str, ...] = REFERENCE_TYPES
    metadata: dict[str, typing.Any] = {}

    def adds_reference(self, reference_type: str) -> bool:
        """Whether the runner adds the `reference_type` runs (`REFERENCE_TYPES`) to this suite's steps."""
        return self.references and reference_type in self.reference_types

    def config(self, index: Suite.Index) -> Suite.Stage:
        return self.stages[index]


def robot_with_parts(robot: str, parts: typing.Mapping[str, str]) -> str:
    """`robot:=` value whose every entry carries `parts` as bracket items, in place of its own items of the same key."""
    if not parts:
        return robot
    from arena_runtime.env.robot_manager.robots_manager import split_robot_arg  # noqa: PLC0415

    entries = []
    for entry in split_robot_arg(robot):
        model, _, body = entry.partition("[")
        kept = [item for item in split_robot_arg(body.rpartition("]")[0]) if item.partition("=")[0].strip() not in parts]
        entries.append(f"{model.strip()}[{','.join([*kept, *(f'{k}={v}' for k, v in parts.items())])}]")
    return ",".join(entries)


def _parse_parts(name: str, obj: object) -> dict[str, str]:
    if obj is None:
        return {}
    if not isinstance(obj, dict) or not all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in obj.values()):
        raise ValueError(f"contestant {name!r}: parts must map a part key to one value, e.g. {{camera: vln_rgbd}}, got {obj!r}")
    return {str(k): str(v) for k, v in obj.items()}


@attrs.frozen
class Contestant:
    name: str
    args: dict[str, typing.Any] = attrs.field(factory=dict)
    parts: dict[str, str] = attrs.field(factory=dict)


@attrs.frozen
class Contest:
    name: str
    description: str | None
    contestants: list[Contestant]
    metadata: dict[str, typing.Any] = attrs.field(factory=dict)

    def config(self, index: int) -> Contestant:
        return self.contestants[index]

    @classmethod
    def parse(cls, name: str, obj: list | dict) -> Contest:
        if isinstance(obj, list):
            return cls._parse_list(name, obj)
        if isinstance(obj, dict):
            if "contestants" in obj and isinstance(obj["contestants"], list):
                contest_name = str(obj.get("name") or name)
                description = obj.get("description")
                metadata = parse_metadata(obj.get("metadata"))
                sub = cls._parse_list(contest_name, obj["contestants"])
                return cls(
                    name=contest_name,
                    description=description,
                    contestants=sub.contestants,
                    metadata=metadata,
                )
            return cls._parse_sweep(name, obj)
        raise ValueError(f"contest must be list or dict, got {type(obj).__name__}")

    @classmethod
    def _parse_list(cls, name: str, items: list[dict]) -> Contest:
        contestants = []
        for item in items:
            if "name" not in item:
                raise ValueError(f"contestant in list-form requires 'name': {item!r}")
            entry_name = item["name"]
            args = {k: v for k, v in item.items() if k not in ("name", "parts")}
            contestants.append(
                Contestant(
                    name=entry_name,
                    args=args,
                    parts=_parse_parts(entry_name, item.get("parts")),
                )
            )
        cls._reject_duplicate_names(contestants)
        return cls(name=name, description=None, contestants=contestants)

    @classmethod
    def _parse_sweep(cls, name: str, spec: dict) -> Contest:
        spec = dict(spec)
        description = spec.pop("description", None)
        metadata = parse_metadata(spec.pop("metadata", None))
        prefix = spec.pop("name", None)
        robot_parts = _parse_parts(prefix or name, spec.pop("parts", None))

        axes: list[tuple[str, str | None, list]] = []
        consts: dict[str, typing.Any] = {}
        cap_templates: dict[str, dict] = {}

        for k, v in spec.items():
            if isinstance(v, list):
                axes.append((k, None, v))
            elif isinstance(v, dict):
                inner_consts: dict[str, typing.Any] = {}
                for ik, iv in v.items():
                    if isinstance(iv, list):
                        axes.append((k, ik, iv))
                    else:
                        inner_consts[ik] = iv
                cap_templates[k] = inner_consts
            else:
                consts[k] = v

        if axes:
            combos = list(itertools.product(*[vs for _, _, vs in axes]))
        else:
            combos = [()]

        varying_idx = [i for i, (_, _, vs) in enumerate(axes) if len({_yamlable(v) for v in vs}) > 1]

        contestants = []
        for combo in combos:
            args: dict[str, typing.Any] = dict(consts)
            cap_dicts: dict[str, dict] = {k: dict(v) for k, v in cap_templates.items()}

            for (outer, inner, _), value in zip(axes, combo, strict=True):
                if inner is None:
                    args[outer] = value
                else:
                    cap_dicts.setdefault(outer, {})[inner] = value

            for cap_key, cap_dict in cap_dicts.items():
                args[cap_key] = cap_dict

            if varying_idx:
                parts = [str(combo[i]) for i in varying_idx]
                derived = "-".join(parts)
            else:
                derived = "single"
            entry_name = f"{prefix}-{derived}" if prefix else derived
            contestants.append(Contestant(name=entry_name, args=args, parts=robot_parts))

        cls._reject_duplicate_names(contestants)
        return cls(name=name, description=description, contestants=contestants, metadata=metadata)

    @staticmethod
    def _reject_duplicate_names(contestants: list[Contestant]) -> None:
        seen: set[str] = set()
        for c in contestants:
            if c.name in seen:
                raise ValueError(f"duplicate contestant name: {c.name!r}")
            seen.add(c.name)
