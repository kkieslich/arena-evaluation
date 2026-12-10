"""Single-port Rerun web viewer server, episode .mcap -> .rrd replay streaming, and SSRF-safe live gRPC-Web relay."""

from __future__ import annotations

import contextlib
import dataclasses
import html
import http.server
import importlib
import inspect
import io
import mimetypes
import os
import pathlib
import re
import select
import socket
import subprocess
import sys
import threading
import time
import typing
import urllib.error
import urllib.parse
import urllib.request

import yaml


class ControlError(Exception):
    """A runtime or dashboard control request answered with an HTTP error status, a message and an optional next step."""

    def __init__(self, status: int, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.hint = hint


LOOPBACK = "127.0.0.1"
CHUNK_BYTES = 65536
MAX_DOMAIN_ID = 232
RERUN_GRPC_SERVICE = "rerun.sdk_comms.v1alpha1.MessageProxyService"
LIVE_VIEWER_COOKIE = "arena_rerun_live"
_NS_RE = re.compile(r"^/[A-Za-z0-9_/]+$")
_EP_DIR_RE = re.compile(r"^episode_[A-Za-z0-9._-]+$")
_ENV_NS_ID_RE = re.compile(r"(?:^|/)env_(\d+)(?:/|$)")
_FONT_LINK_RE = re.compile(r"<link\b[^>]*fonts\.g(?:oogleapis|static)\.com[^>]*>", re.IGNORECASE)
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_VIEWER_FORWARD_HEADERS = ("Content-Type", "Content-Encoding", "Rerun-Final-Length", "ETag", "Cache-Control")

_VIEWER_LOCK = threading.Lock()
_VIEWER_PORT: int | None = None
_EPISODE_INDEX_LOCK = threading.Lock()
_EPISODE_INDEX_CACHE: dict[
    pathlib.Path,
    tuple[
        tuple[int, tuple[tuple[str, int, int], ...]],
        dict[tuple[str, str, int, bool, str | None], tuple[_EpisodeMetaEntry, ...]],
    ],
] = {}


@dataclasses.dataclass(frozen=True, slots=True)
class _EpisodeMetaEntry:
    folder: str
    planner: str
    stage: str
    task_episode_id: int
    env_id: int | None
    is_reference: bool
    reference_type: str | None


_EXTRA_MIMES: dict[str, str] = {
    ".wasm": "application/wasm",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".rrd": "application/octet-stream",
}


def guess_content_type(name: str) -> str:
    ext = pathlib.Path(name).suffix.lower()
    if ext in _EXTRA_MIMES:
        return _EXTRA_MIMES[ext]
    guessed, _ = mimetypes.guess_type(name)
    return guessed or "application/octet-stream"


def current_domain_id() -> int:
    try:
        value = int(os.environ.get("ROS_DOMAIN_ID", "0"))
    except ValueError:
        return 0
    return value if 0 <= value <= MAX_DOMAIN_ID else 0


def parse_domain_id(value: object, *, default: int | None = None) -> int:
    if value is None and default is not None:
        return default
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
    elif isinstance(value, int) and not isinstance(value, bool):
        parsed = value
    else:
        raise ControlError(400, f"ros_domain_id must be an integer from 0 to {MAX_DOMAIN_ID}, got {value!r}")
    if not 0 <= parsed <= MAX_DOMAIN_ID:
        raise ControlError(400, f"ros_domain_id must be from 0 to {MAX_DOMAIN_ID}, got {parsed}")
    return parsed


def parse_env_id(value: object) -> int:
    if isinstance(value, str) and value.isdigit():
        return int(value)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    raise ControlError(400, f"env_id must be a non-negative integer, got {value!r}")


def parse_ns(value: object, env_id: int) -> str:
    if value is None or value == "":
        return f"/env_{env_id}"
    if not isinstance(value, str) or not _NS_RE.match(value.strip()):
        raise ControlError(400, f"ns must be a ROS namespace starting with '/', got {value!r}")
    return value.strip()


def match_root_grpc_parts(parts: list[str]) -> list[str] | None:
    """Match root-level Rerun gRPC-Web service paths (`/rerun.sdk_comms.../Method` or `/proxy/...`)."""
    if len(parts) == 2 and parts[0] == RERUN_GRPC_SERVICE:
        return parts
    if len(parts) == 3 and parts[0] == "proxy" and parts[1] == RERUN_GRPC_SERVICE:
        return parts[1:]
    if parts == ["proxy"]:
        return parts
    return None


def _cookie_value(cookie_header: str | None, name: str) -> str | None:
    if not cookie_header:
        return None
    for item in cookie_header.split(";"):
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        if key.strip() == name:
            return val.strip()
    return None


def viewer_live_cookie_header(query: str) -> str | None:
    if not query:
        return None
    qs = urllib.parse.parse_qs(query)
    dom_vals, env_vals = qs.get("domain_id"), qs.get("env_id")
    if not dom_vals or not env_vals:
        return None
    try:
        dom = parse_domain_id(dom_vals[0])
        env = parse_env_id(env_vals[0])
    except ControlError:
        return None
    return f"{LIVE_VIEWER_COOKIE}={dom}:{env}; Path=/; HttpOnly; SameSite=Lax"


def resolve_live_route(query: str, *, referer: str | None = None, cookie: str | None = None) -> tuple[int, int]:
    """Resolve `(domain_id, env_id)` for a root gRPC-Web request from query, viewer Referer, or viewer session cookie."""
    if query:
        qs = urllib.parse.parse_qs(query)
        if (dom_vals := qs.get("domain_id")) and (env_vals := qs.get("env_id")):
            return parse_domain_id(dom_vals[0]), parse_env_id(env_vals[0])
    if referer:
        ref = urllib.parse.urlsplit(referer)
        ref_qs = urllib.parse.parse_qs(ref.query)
        if (dom_vals := ref_qs.get("domain_id")) and (env_vals := ref_qs.get("env_id")):
            return parse_domain_id(dom_vals[0]), parse_env_id(env_vals[0])
    cookie_raw = _cookie_value(cookie, LIVE_VIEWER_COOKIE)
    if cookie_raw and ":" in cookie_raw:
        dom_part, env_part = cookie_raw.split(":", 1)
        return parse_domain_id(dom_part), parse_env_id(env_part)
    raise ControlError(
        400,
        "missing live Rerun target (domain_id, env_id)",
        "open Watch Live from a run or runtime environment",
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((LOOPBACK, 0))
        return int(sock.getsockname()[1])


def _port_accepts(port: int) -> bool:
    with contextlib.suppress(OSError), socket.create_connection((LOOPBACK, port), timeout=0.5):
        return True
    return False


def ensure_viewer_port() -> int:
    """Lazily start one shared local Rerun web-viewer HTTP server and return its loopback port."""
    global _VIEWER_PORT
    with _VIEWER_LOCK:
        if _VIEWER_PORT is not None and _port_accepts(_VIEWER_PORT):
            return _VIEWER_PORT
        try:
            import rerun as rr
        except ImportError as exc:
            raise ControlError(
                409,
                "rerun-sdk is not installed in this environment",
                "install rerun-sdk to use the embedded 3D Rerun viewer",
            ) from exc
        for _ in range(3):
            port = _free_port()
            try:
                rr.serve_web_viewer(web_port=port, open_browser=False)
            except Exception as exc:
                raise ControlError(502, f"cannot start Rerun web viewer server: {exc}") from exc
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if _port_accepts(port):
                    _VIEWER_PORT = port
                    return port
                time.sleep(0.05)
        raise ControlError(502, "local Rerun web viewer server did not accept connections within 5s")


def viewer_error_html(message: str, hint: str | None) -> bytes:
    hint_line = f"<p style='color:#9e9e9e;font-size:13px'>{html.escape(hint)}</p>" if hint else ""
    doc = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Rerun Viewer Unavailable</title></head>"
        "<body style='margin:0;background:#121212;color:#e6e6e6;font:14px/1.5 system-ui,sans-serif;"
        "display:flex;align-items:center;justify-content:center;height:100vh;padding:24px;text-align:center'>"
        f"<div><h2 style='margin:0 0 8px;font-size:18px;font-weight:500'>{html.escape(message)}</h2>{hint_line}</div>"
        "</body></html>"
    )
    return doc.encode("utf-8")


def proxy_viewer_asset(
    handler: http.server.BaseHTTPRequestHandler,
    subparts: list[str],
    *,
    query: str = "",
    head_only: bool = False,
) -> None:
    """Proxy a static Rerun Web Viewer asset (`index.html`, `.js`, `.wasm`) from the local viewer server."""
    if any(part in ("", ".", "..") or "/" in part or "\\" in part or "\x00" in part for part in subparts):
        raise ControlError(404, "invalid Rerun viewer asset path")
    rel = "/".join(subparts) if subparts else "index.html"
    is_index = rel in ("", "index.html")
    port = ensure_viewer_port()
    quoted = urllib.parse.quote(rel, safe="/._-~")
    upstream_url = f"http://{LOOPBACK}:{port}/{quoted}"
    req_headers: dict[str, str] = {}
    if not is_index and (accept_enc := handler.headers.get("Accept-Encoding")):
        req_headers["Accept-Encoding"] = accept_enc
    method = "GET" if is_index else ("HEAD" if head_only else "GET")
    request = urllib.request.Request(upstream_url, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30.0) as resp:
            status = resp.status
            resp_headers = {hdr: val for hdr in _VIEWER_FORWARD_HEADERS if (val := resp.headers.get(hdr))}
            content_type = resp_headers.pop("Content-Type", None) or guess_content_type(rel)
            if is_index:
                raw = resp.read()
                cleaned = _FONT_LINK_RE.sub("", raw.decode("utf-8", errors="replace")).encode("utf-8")
                handler.send_response(status)
                handler.send_header("Content-Type", content_type)
                handler.send_header("Content-Length", str(len(cleaned)))
                handler.send_header("Cache-Control", "no-cache")
                if (cookie_hdr := viewer_live_cookie_header(query)) is not None:
                    handler.send_header("Set-Cookie", cookie_hdr)
                handler.end_headers()
                if not head_only:
                    handler.wfile.write(cleaned)
                return
            content_len = resp.headers.get("Content-Length")
            handler.send_response(status)
            handler.send_header("Content-Type", content_type)
            if content_len is not None:
                handler.send_header("Content-Length", content_len)
            for hdr, val in resp_headers.items():
                handler.send_header(hdr, val)
            if "Cache-Control" not in resp_headers:
                handler.send_header("Cache-Control", "public, max-age=3600")
            handler.end_headers()
            if not head_only:
                while chunk := resp.read(CHUNK_BYTES):
                    handler.wfile.write(chunk)
    except urllib.error.HTTPError as exc:
        raise ControlError(exc.code, f"Rerun viewer asset {rel!r} returned HTTP {exc.code}") from exc
    except OSError as exc:
        raise ControlError(502, f"Rerun viewer server did not answer: {exc}") from exc


def _parse_int_or_none(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and (stripped.isdigit() or (stripped.startswith("-") and stripped[1:].isdigit())):
            return int(stripped)
    return None


def _parse_bool_flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return False


def _extract_yaml_env_id(meta: typing.Mapping[str, object]) -> int | None:
    direct = _parse_int_or_none(meta.get("env_id"))
    if direct is not None and direct >= 0:
        return direct
    ns_root = meta.get("env_ns_root")
    if isinstance(ns_root, str) and (match := _ENV_NS_ID_RE.search(ns_root)):
        return int(match.group(1))
    return None


def _episode_recording_index(
    run_dir: pathlib.Path,
) -> dict[tuple[str, str, int, bool, str | None], tuple[_EpisodeMetaEntry, ...]]:
    episodes_dir = run_dir / "episodes"
    try:
        dir_mtime = episodes_dir.stat().st_mtime_ns
        yaml_files: list[tuple[str, pathlib.Path, int, int]] = []
        with os.scandir(episodes_dir) as it:
            for entry in it:
                if not entry.is_dir(follow_symlinks=False) or not _EP_DIR_RE.match(entry.name):
                    continue
                yaml_path = pathlib.Path(entry.path) / f"{entry.name}.yaml"
                with contextlib.suppress(OSError):
                    yst = yaml_path.stat()
                    yaml_files.append((entry.name, yaml_path, yst.st_mtime_ns, yst.st_size))
    except OSError:
        return {}

    yaml_files.sort(key=lambda item: item[0])
    stamp = (
        dir_mtime,
        tuple((name, mtime, size) for name, _, mtime, size in yaml_files),
    )
    cache_key = episodes_dir.resolve()
    with _EPISODE_INDEX_LOCK:
        cached = _EPISODE_INDEX_CACHE.get(cache_key)
        if cached is not None and cached[0] == stamp:
            return cached[1]

    buckets: dict[tuple[str, str, int, bool, str | None], list[_EpisodeMetaEntry]] = {}
    for folder, yaml_path, _, _ in yaml_files:
        try:
            loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(loaded, dict):
            continue
        planner = str(loaded.get("planner") or "").strip()
        stage = str(loaded.get("stage") or "").strip()
        task_ep = _parse_int_or_none(loaded.get("task_generator_episode_id"))
        if not planner or not stage or task_ep is None:
            continue
        is_ref = _parse_bool_flag(loaded.get("is_reference", False))
        ref_type = (str(loaded.get("reference_type") or "").strip() or None) if is_ref else None
        meta_entry = _EpisodeMetaEntry(
            folder=folder,
            planner=planner,
            stage=stage,
            task_episode_id=task_ep,
            env_id=_extract_yaml_env_id(loaded),
            is_reference=is_ref,
            reference_type=ref_type,
        )
        key = (planner, stage, task_ep, is_ref, ref_type)
        buckets.setdefault(key, []).append(meta_entry)

    frozen = {key: tuple(items) for key, items in buckets.items()}
    with _EPISODE_INDEX_LOCK:
        _EPISODE_INDEX_CACHE[cache_key] = (stamp, frozen)
    return frozen


def resolve_episode_recording(
    run_dir: pathlib.Path,
    *,
    contestant: object,
    stage: object,
    task_episode_id: object,
    env_id: object = None,
    is_reference: object = False,
    reference_type: object = None,
) -> str | None:
    """Resolve an `episode_NNN` recording directory from its `episode_NNN.yaml` metadata, or `None` if missing/ambiguous."""
    planner_key = str(contestant or "").strip()
    stage_key = str(stage or "").strip()
    task_ep = _parse_int_or_none(task_episode_id)
    if not planner_key or not stage_key or task_ep is None:
        return None

    req_env: int | None = None
    if env_id is not None and str(env_id).strip() != "":
        parsed_env = _parse_int_or_none(env_id)
        if parsed_env is None or parsed_env < 0:
            return None
        req_env = parsed_env

    is_ref = _parse_bool_flag(is_reference)
    ref_type = (str(reference_type or "").strip() or None) if is_ref else None
    candidates = list(_episode_recording_index(run_dir).get((planner_key, stage_key, task_ep, is_ref, ref_type), ()))
    if not candidates:
        return None
    if any(item.env_id is None for item in candidates):
        return candidates[0].folder if len(candidates) == 1 else None
    if req_env is not None:
        candidates = [item for item in candidates if item.env_id == req_env]
    return candidates[0].folder if len(candidates) == 1 else None


def resolve_episode_dir(run_dir: pathlib.Path, episode_token: str) -> pathlib.Path:
    """Resolve an `episode_NNN` folder token (or legacy 0-based numeric folder index) under `<run_dir>/episodes`."""
    episodes_root = (run_dir / "episodes").resolve()
    if _EP_DIR_RE.match(episode_token):
        names = (episode_token,)
    elif episode_token.isdigit():
        num = int(episode_token)
        names = (f"episode_{num:03d}", f"episode_{num}")
    else:
        raise ControlError(404, f"invalid episode id {episode_token!r}")
    for name in names:
        candidate = (episodes_root / name).resolve()
        if candidate.is_relative_to(episodes_root) and candidate.is_dir():
            return candidate
    raise ControlError(404, f"no episode {episode_token!r} in run {run_dir.name!r}")


def convert_episode_rrd(episode_dir: pathlib.Path) -> pathlib.Path:
    """Convert an episode directory's `.mcap` recording into `.rrd` via `rerun_utils`, with CLI fallback."""
    try:
        replay_mod = importlib.import_module("rerun_utils.mcap_replay")
        ensure_episode_rrd = typing.cast(
            "typing.Callable[[pathlib.Path], pathlib.Path | str] | None",
            getattr(replay_mod, "ensure_episode_rrd", None),
        )
    except ImportError:
        ensure_episode_rrd = None

    if ensure_episode_rrd is not None:
        try:
            rrd = pathlib.Path(ensure_episode_rrd(episode_dir))
        except Exception as exc:
            raise ControlError(
                409,
                f"failed to convert {episode_dir.name} to Rerun .rrd: {exc}",
                "verify the episode .mcap recording is intact",
            ) from exc
    else:
        commands = (
            ["ros2", "run", "rerun_utils", "mcap_to_rrd", str(episode_dir)],
            [sys.executable, "-m", "rerun_utils.scripts.mcap_to_rrd", str(episode_dir)],
            *([["python3", "-m", "rerun_utils.scripts.mcap_to_rrd", str(episode_dir)]] if pathlib.Path(sys.executable).name != "python3" else []),
        )
        rrd = None
        last_error = "mcap_to_rrd unavailable"
        for argv in commands:
            try:
                proc = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=300)
            except FileNotFoundError as exc:
                last_error = str(exc)
                continue
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or exc.stdout or "").strip()
                last_error = detail.splitlines()[-1] if detail else f"exit code {exc.returncode}"
                continue
            except subprocess.TimeoutExpired:
                raise ControlError(504, f"converting {episode_dir.name} to .rrd timed out after 300s") from None
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            if lines:
                cand = pathlib.Path(lines[-1])
                if cand.is_file():
                    rrd = cand
                    break
                last_error = f"converter output {lines[-1]!r} is not a file"
        if rrd is None:
            raise ControlError(
                409,
                f"cannot build Rerun replay for {episode_dir.name}: {last_error}",
                "ensure rerun_utils (mcap_replay / mcap_to_rrd) is installed and the episode has a .mcap file",
            )
    if not rrd.is_file():
        raise ControlError(409, f"Rerun replay file {rrd} was not produced for {episode_dir.name}")
    return rrd


def prepare_episode_replay(run_dir: pathlib.Path, episode_token: str) -> dict[str, typing.Any]:
    ep_dir = resolve_episode_dir(run_dir, episode_token)
    rrd = convert_episode_rrd(ep_dir)
    quoted_run = urllib.parse.quote(run_dir.name, safe="")
    quoted_ep = urllib.parse.quote(episode_token, safe="")
    return {
        "rrd_path": f"/api/runs/{quoted_run}/episodes/{quoted_ep}/replay.rrd",
        "viewer_path": "/api/rerun/viewer/",
        "size_bytes": rrd.stat().st_size,
    }


def stream_file_with_range(
    handler: http.server.BaseHTTPRequestHandler,
    file_path: pathlib.Path,
    content_type: str,
    *,
    head_only: bool = False,
) -> None:
    """Stream a local file with `Accept-Ranges: bytes`, full `200`, or single-range `206 Partial Content`."""
    try:
        total = file_path.stat().st_size
    except OSError as exc:
        raise ControlError(404, f"file not readable: {exc}") from exc

    range_header = handler.headers.get("Range")
    start, end, partial = 0, total - 1, False
    if range_header:
        match = _RANGE_RE.match(range_header.strip())
        if match is None or total == 0:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{total}")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        raw_start, raw_end = match.group(1), match.group(2)
        if not raw_start and not raw_end:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{total}")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        if not raw_start:
            suffix = int(raw_end)
            if suffix <= 0:
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{total}")
                handler.send_header("Content-Length", "0")
                handler.end_headers()
                return
            start = max(total - suffix, 0)
            end = total - 1
        else:
            start = int(raw_start)
            end = min(int(raw_end), total - 1) if raw_end else total - 1
            if start >= total or start > end:
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{total}")
                handler.send_header("Content-Length", "0")
                handler.end_headers()
                return
        partial = True

    length = (end - start + 1) if total > 0 else 0
    handler.send_response(206 if partial else 200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Accept-Ranges", "bytes")
    if partial:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{total}")
    handler.send_header("Content-Length", str(length))
    handler.send_header("Cache-Control", "no-cache")
    handler.end_headers()
    if head_only or length <= 0:
        return
    with file_path.open("rb") as fh:
        fh.seek(start)
        remaining = length
        while remaining > 0:
            chunk = fh.read(min(CHUNK_BYTES, remaining))
            if not chunk:
                break
            handler.wfile.write(chunk)
            remaining -= len(chunk)


class _LiveView(typing.Protocol):
    grpc_port: int
    web_port: int
    alive: bool


def _supports_kwarg(fn: typing.Callable[..., object], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def load_live_view(env_id: int, domain_id: int) -> _LiveView | None:
    try:
        from rerun_utils import views
    except ImportError:
        return None
    load_fn = typing.cast("typing.Callable[..., _LiveView | None]", views.load)
    if _supports_kwarg(load_fn, "domain_id"):
        return load_fn(env_id, domain_id=domain_id)
    if domain_id == current_domain_id():
        return load_fn(env_id)
    return None


def spawn_live_view(env_id: int, ns: str, domain_id: int) -> _LiveView:
    existing = load_live_view(env_id, domain_id)
    if existing is not None and existing.alive:
        return existing
    try:
        from rerun_utils import views
    except ImportError as exc:
        raise ControlError(409, "rerun_utils is not installed", "build rerun_utils in this workspace") from exc
    spawn_fn = typing.cast("typing.Callable[..., _LiveView]", views.spawn)
    try:
        if _supports_kwarg(spawn_fn, "domain_id"):
            return spawn_fn(env_id, ns, web_port=0, grpc_port=0, domain_id=domain_id)
        if domain_id != current_domain_id():
            raise ControlError(
                409,
                f"installed rerun_utils does not support cross-domain views (requested domain {domain_id})",
                "update rerun_utils to the multi-domain views implementation",
            )
        return spawn_fn(env_id, ns, 0, 0)
    except ControlError:
        raise
    except (TimeoutError, RuntimeError, OSError) as exc:
        raise ControlError(
            409,
            f"cannot start live Rerun bridge for env_{env_id} on domain {domain_id}: {exc}",
            "verify the runtime and environment have finished spawning",
        ) from exc


def stop_live_view(env_id: int, domain_id: int) -> bool:
    try:
        from rerun_utils import views
    except ImportError:
        return False
    stop_fn = typing.cast("typing.Callable[..., object] | None", getattr(views, "stop", None))
    if stop_fn is not None and callable(stop_fn):
        if _supports_kwarg(stop_fn, "domain_id"):
            return bool(stop_fn(env_id, domain_id=domain_id))
        if domain_id == current_domain_id():
            return bool(stop_fn(env_id))
        return False
    return False


def start_live_view_payload(body: dict[str, typing.Any]) -> dict[str, typing.Any]:
    env_id = parse_env_id(body.get("env_id"))
    domain_id = parse_domain_id(body.get("ros_domain_id"), default=current_domain_id())
    ns = parse_ns(body.get("ns"), env_id)
    view = spawn_live_view(env_id, ns, domain_id)
    grpc_port = int(view.grpc_port)
    web_port = int(view.web_port)
    return {
        "domain_id": domain_id,
        "env_id": env_id,
        "grpc_port": grpc_port,
        "web_port": web_port,
        "proxy_path": "/proxy",
        "live_path": f"/api/rerun/live/{domain_id}/{env_id}/proxy",
        "viewer_path": f"/api/rerun/viewer/?domain_id={domain_id}&env_id={env_id}",
    }


def stop_live_view_payload(body: dict[str, typing.Any]) -> dict[str, typing.Any]:
    env_id = parse_env_id(body.get("env_id"))
    domain_id = parse_domain_id(body.get("ros_domain_id"), default=current_domain_id())
    return {
        "domain_id": domain_id,
        "env_id": env_id,
        "stopped": stop_live_view(env_id, domain_id),
    }


def _forward_request_body(rfile: io.BufferedIOBase, transfer_encoding: str, content_length: int, upstream: socket.socket) -> None:
    if "chunked" in transfer_encoding.lower():
        while True:
            size_line = rfile.readline(65536)
            if not size_line:
                break
            upstream.sendall(size_line)
            chunk_hex = size_line.split(b";", 1)[0].strip()
            try:
                chunk_len = int(chunk_hex, 16)
            except ValueError:
                break
            if chunk_len == 0:
                while True:
                    trailer = rfile.readline(65536)
                    if not trailer:
                        break
                    upstream.sendall(trailer)
                    if trailer in (b"\r\n", b"\n"):
                        break
                break
            to_read = chunk_len + 2
            while to_read > 0:
                piece = rfile.read(min(CHUNK_BYTES, to_read))
                if not piece:
                    return
                upstream.sendall(piece)
                to_read -= len(piece)
        return

    remaining = max(content_length, 0)
    while remaining > 0:
        piece = rfile.read(min(CHUNK_BYTES, remaining))
        if not piece:
            break
        upstream.sendall(piece)
        remaining -= len(piece)


def relay_live_grpc(
    handler: http.server.BaseHTTPRequestHandler,
    domain_id: int,
    env_id: int,
    upstream_path: str,
    stopping: threading.Event,
) -> None:
    """SSRF-safe raw TCP HTTP/1.1 & tonic gRPC-Web streaming relay to `127.0.0.1:<view.grpc_port>`."""
    view = load_live_view(env_id, domain_id)
    if view is None:
        raise ControlError(
            404,
            f"no active Rerun live view for env_{env_id} on ROS domain {domain_id}",
            "click Watch Live to start the environment's Rerun bridge",
        )
    grpc_port = int(view.grpc_port)
    if not 1 <= grpc_port <= 65535:
        raise ControlError(502, f"invalid grpc_port {grpc_port!r} in live view state")

    try:
        upstream = socket.create_connection((LOOPBACK, grpc_port), timeout=10.0)
    except OSError as exc:
        raise ControlError(
            502,
            f"live Rerun bridge on {LOOPBACK}:{grpc_port} did not answer: {exc}",
            "restart Watch Live on the environment",
        ) from exc

    with upstream:
        with contextlib.suppress(OSError):
            upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            handler.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        path = upstream_path if upstream_path.startswith("/") else f"/{upstream_path}"
        head_lines = [
            f"{handler.command} {path} HTTP/1.1\r\n",
            f"Host: {LOOPBACK}:{grpc_port}\r\n",
            "Connection: close\r\n",
        ]
        for key, val in handler.headers.items():
            if key.lower() not in ("host", "connection", "keep-alive"):
                head_lines.append(f"{key}: {val}\r\n")
        head_lines.append("\r\n")
        upstream.sendall("".join(head_lines).encode("latin-1", errors="replace"))
        transfer_enc = handler.headers.get("Transfer-Encoding") or ""
        content_len = int(handler.headers.get("Content-Length") or 0)
        _forward_request_body(handler.rfile, transfer_enc, content_len, upstream)

        handler.wfile.flush()
        handler.close_connection = True
        upstream.setblocking(False)
        client_sock = handler.connection
        watch_client = True
        while not stopping.is_set():
            watched = [upstream, client_sock] if watch_client else [upstream]
            readable, _, _ = select.select(watched, [], [], 0.5)
            if upstream in readable:
                try:
                    data = upstream.recv(CHUNK_BYTES)
                except BlockingIOError:
                    data = None
                except OSError:
                    break
                if data == b"":
                    break
                if data:
                    client_sock.sendall(data)
            if watch_client and client_sock in readable:
                try:
                    if not client_sock.recv(1, socket.MSG_PEEK):
                        break
                    watch_client = False
                except BlockingIOError:
                    pass
                except OSError:
                    break
