"""Helpers and CLI to register U-Net pieces, validate blueprints, and capture frames in Caliper App."""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import tomllib
from typing import Any, Mapping, Sequence

from .hosted_finetune import (
    ApiClient,
    CommandClient,
    CommandError,
    DEFAULT_FORK_ID,
    DEFAULT_PARENT_ID,
    HostedFinetuneController,
    HostedFinetuneError,
    McpClient,
    stop_process,
    wait_for_api_file,
    write_mcp_allow_all,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PIECES_DIR = PACKAGE_ROOT / "pieces"
INSTRUMENTS_DIR = PACKAGE_ROOT / "instruments"
UNET_INSTRUMENT_DIR = INSTRUMENTS_DIR / "unet"
UNET_BLUEPRINT_PATH = UNET_INSTRUMENT_DIR / "unet.blueprint.toml"
WORD_ATTRIBUTION_INSTRUMENT_DIR = INSTRUMENTS_DIR / "word_attribution"
WORD_ATTRIBUTION_BLUEPRINT_PATH = WORD_ATTRIBUTION_INSTRUMENT_DIR / "word_attribution.blueprint.toml"
FINETUNE_INSTRUMENT_DIR = INSTRUMENTS_DIR / "finetune"
FINETUNE_BLUEPRINT_PATH = FINETUNE_INSTRUMENT_DIR / "finetune.blueprint.toml"
REPLAY_FINETUNE_SCRIPT_PATH = Path(__file__).resolve().parent / "replay_finetune.py"

INSTRUMENT_VIEWS: dict[str, dict[str, Any]] = {
    "unet": {
        "blueprint_path": UNET_BLUEPRINT_PATH,
        "title": "Model 3D",
        "program_id": "unet_slabs",
        "ui_program_id": "unet_stage",
    },
    "word_attribution": {
        "blueprint_path": WORD_ATTRIBUTION_BLUEPRINT_PATH,
        "title": "Word Attribution",
        "program_id": "word_attribution_layers",
        "ui_program_id": "word_attribution_stage",
    },
    "finetune": {
        "blueprint_path": FINETUNE_BLUEPRINT_PATH,
        "title": "Fine-Tune",
        "program_id": "finetune_stage",
        "ui_program_id": "finetune_stage",
    },
}

_PIECE_FILE_MAP: tuple[tuple[str, str], ...] = (
    ("common", "common.wgsl"),
    ("derive", "derive.wgsl"),
    ("draw", "draw.wgsl"),
    ("ui", "ui.luau"),
)
_HASH_LINE_RE = re.compile(r'^hash\s*=\s*"sha256:[0-9a-f]{64}"\s*$', re.MULTILINE)
_PIN_PIECE_RE = re.compile(r'(piece\s*=\s*\{[^}\n]*\})')
_PIN_NAME_RE = re.compile(r'name\s*=\s*"([^"]+)"')
_PIN_HASH_RE = re.compile(r'hash\s*=\s*"sha256:[0-9a-f]{64}"')
_FINETUNE_RUN_PREFIX_RE = re.compile(
    rf"run:(?:{re.escape(DEFAULT_PARENT_ID)}|{re.escape(DEFAULT_FORK_ID)})/"
)


class UnetAppError(HostedFinetuneError):
    """Raised when registering pieces, validating a blueprint, or capturing a frame fails."""


def discover_pieces(pieces_dir: Path = PIECES_DIR) -> list[Path]:
    """Return sorted ``pieces/<name>/<version>/`` directories containing ``piece.toml``."""
    root = Path(pieces_dir)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for manifest in sorted(root.glob("*/*/piece.toml")):
        if manifest.is_file() and not manifest.is_symlink():
            found.append(manifest.parent)
    return found


def load_piece_payload(piece_dir: str | Path, *, include_hash: bool = False) -> dict[str, Any]:
    """Load a workspace piece folder into the JSON payload expected by ``piece.check`` / ``piece.update``."""
    folder = Path(piece_dir)
    manifest_path = folder / "piece.toml"
    if not manifest_path.is_file():
        raise UnetAppError(f"Piece manifest not found: {manifest_path}")
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    if not include_hash:
        manifest.pop("hash", None)

    files: dict[str, str] = {}
    for key, filename in _PIECE_FILE_MAP:
        file_path = folder / filename
        if file_path.is_file():
            files[key] = file_path.read_text(encoding="utf-8")
    if files:
        manifest["files"] = files
    return manifest


def check_piece(client: CommandClient, piece_dir: str | Path) -> dict[str, Any]:
    """Run ``piece.check`` on ``piece_dir`` and return the check result."""
    payload = load_piece_payload(piece_dir, include_hash=False)
    return client.call("piece.check", piece=payload)


def _stamp_manifest_hash(manifest_text: str, digest: str) -> str:
    """Insert or update ``hash = "sha256:..."`` in a ``piece.toml`` text."""
    line = f'hash = "{digest}"'
    if _HASH_LINE_RE.search(manifest_text):
        return _HASH_LINE_RE.sub(line, manifest_text, count=1)
    lines = manifest_text.splitlines(keepends=True)
    insert_at = 0
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if stripped.startswith("["):
            break
        if stripped and not stripped.startswith("#"):
            insert_at = idx + 1
    lines.insert(insert_at, line + "\n")
    return "".join(lines)


def render_blueprint_with_hashes(blueprint_text: str, piece_hashes: Mapping[str, str]) -> str:
    """Update pinned workspace piece hashes in blueprint TOML text."""
    def _replace_pin(match: re.Match[str]) -> str:
        block = match.group(1)
        name_match = _PIN_NAME_RE.search(block)
        if not name_match:
            return block
        piece_name = name_match.group(1)
        digest = piece_hashes.get(piece_name)
        if not digest:
            return block
        if _PIN_HASH_RE.search(block):
            return _PIN_HASH_RE.sub(f'hash = "{digest}"', block, count=1)
        return block[:-1].rstrip() + f', hash = "{digest}" }}'

    return _PIN_PIECE_RE.sub(_replace_pin, blueprint_text)


def _install_piece_files(src_dir: Path, dst_dir: Path, digest: str) -> None:
    """Copy a validated piece folder as regular files with its verified hash stamped into ``piece.toml``."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    manifest_text = (src_dir / "piece.toml").read_text(encoding="utf-8")
    (dst_dir / "piece.toml").write_text(_stamp_manifest_hash(manifest_text, digest), encoding="utf-8")
    for _, filename in _PIECE_FILE_MAP:
        src_file = src_dir / filename
        dst_file = dst_dir / filename
        if src_file.is_file():
            shutil.copyfile(src_file, dst_file)
        elif dst_file.exists():
            dst_file.unlink()


def register_workspace_pieces(
    client: CommandClient,
    workspace_dir: str | Path,
    pieces_dir: str | Path = PIECES_DIR,
    *,
    sync_source_hashes: bool = False,
) -> dict[str, str]:
    """Validate every piece under ``pieces_dir`` via ``piece.check`` and install into ``workspace_dir/pieces``."""
    ws = Path(workspace_dir)
    piece_dirs = discover_pieces(Path(pieces_dir))
    if not piece_dirs:
        raise UnetAppError(f"No pieces found under {pieces_dir}")

    hashes: dict[str, str] = {}
    for folder in piece_dirs:
        result = check_piece(client, folder)
        messages = result.get("messages") or []
        errors = [m for m in messages if isinstance(m, dict) and m.get("severity") == "error"]
        if not result.get("ok") or errors:
            detail = json.dumps(messages, indent=2)
            raise UnetAppError(f"piece.check failed for {folder.parent.name}@{folder.name}:\n{detail}")
        digest = str(result.get("hash") or "")
        if not digest.startswith("sha256:") or len(digest) != 71:
            raise UnetAppError(f"piece.check returned invalid hash for {folder}: {digest!r}")
        manifest = tomllib.loads((folder / "piece.toml").read_text(encoding="utf-8"))
        name = str(manifest["name"])
        version = int(manifest.get("version", 1))
        hashes[name] = digest

        if sync_source_hashes:
            src_manifest = folder / "piece.toml"
            updated = _stamp_manifest_hash(src_manifest.read_text(encoding="utf-8"), digest)
            src_manifest.write_text(updated, encoding="utf-8")

        dst_dir = ws / "pieces" / name / str(version)
        if dst_dir.resolve() != folder.resolve():
            _install_piece_files(folder, dst_dir, digest)
        else:
            src_manifest = folder / "piece.toml"
            updated = _stamp_manifest_hash(src_manifest.read_text(encoding="utf-8"), digest)
            src_manifest.write_text(updated, encoding="utf-8")

    return hashes


def render_finetune_blueprint(
    blueprint_text: str,
    *,
    parent_id: str = DEFAULT_PARENT_ID,
    fork_id: str = DEFAULT_FORK_ID,
) -> str:
    """Substitute parent and fork managed run IDs into ``finetune.blueprint.toml`` text in one pass."""
    if parent_id == DEFAULT_PARENT_ID and fork_id == DEFAULT_FORK_ID:
        return blueprint_text
    mapping = {
        f"run:{DEFAULT_PARENT_ID}/": f"run:{parent_id}/",
        f"run:{DEFAULT_FORK_ID}/": f"run:{fork_id}/",
    }
    return _FINETUNE_RUN_PREFIX_RE.sub(lambda match: mapping[match.group(0)], blueprint_text)


def load_instrument(
    client: CommandClient,
    *,
    view: str = "unet",
    blueprint_path: str | Path | None = None,
    piece_hashes: Mapping[str, str] | None = None,
    staged: bool = False,
    parent_id: str = DEFAULT_PARENT_ID,
    fork_id: str = DEFAULT_FORK_ID,
    settle_frames: int = 3,
) -> dict[str, Any]:
    """Load a diffusion instrument blueprint into Caliper App via ``blueprint.new`` + ``blueprint.set_text``."""
    spec = INSTRUMENT_VIEWS.get(view)
    if spec is None:
        known = ", ".join(sorted(INSTRUMENT_VIEWS))
        raise UnetAppError(f"Unknown instrument view {view!r}; expected one of: {known}")
    target_path = Path(blueprint_path) if blueprint_path is not None else Path(spec["blueprint_path"])
    raw_text = target_path.read_text(encoding="utf-8")
    text = render_blueprint_with_hashes(raw_text, piece_hashes) if piece_hashes else raw_text
    if view == "finetune":
        text = render_finetune_blueprint(text, parent_id=parent_id, fork_id=fork_id)
    state = client.call("blueprint.get")
    if not state.get("open"):
        client.call("blueprint.new", title=str(spec["title"]))
    reply = client.call("blueprint.set_text", text=text, staged=bool(staged))
    if view == "finetune" and not staged and int(settle_frames) > 0:
        wait_for_ui_frames(client, program_id=str(spec["ui_program_id"]), min_frames=int(settle_frames))
    return reply


def _nearest_step_index(steps: Sequence[int], target: int) -> int:
    best_idx = 0
    best_dist = float("inf")
    for idx, step in enumerate(steps):
        dist = abs(int(step) - int(target))
        if dist < best_dist or (dist == best_dist and int(step) <= int(target)):
            best_dist = dist
            best_idx = idx
    return best_idx


def set_finetune_step(
    client: CommandClient,
    step: int | None,
    *,
    parent_steps: Sequence[int] | None = None,
    fork_steps: Sequence[int] | None = None,
    wait_frames: int = 3,
) -> None:
    """Scrub the Fine-Tune view to ``step`` (or latest when ``None`` or ``< 0``) and wait for UI settle."""
    if step is None or int(step) < 0:
        client.call("state.set", id="selected_step", value=-1)
        client.call("state.set", id="parent_sample_idx", value=-1)
        client.call("state.set", id="fork_sample_idx", value=-1)
    else:
        target = int(step)
        client.call("state.set", id="selected_step", value=target)
        if parent_steps:
            client.call("state.set", id="parent_sample_idx", value=_nearest_step_index(parent_steps, target))
        if fork_steps:
            fork_start = int(fork_steps[0])
            if target >= fork_start:
                client.call("state.set", id="fork_sample_idx", value=_nearest_step_index(fork_steps, target))
            else:
                client.call("state.set", id="fork_sample_idx", value=0)
    if int(wait_frames) > 0:
        wait_for_ui_frames(client, program_id="finetune_stage", min_frames=int(wait_frames))


def start_finetune_replay_runs(
    client: CommandClient,
    workspace_dir: str | Path,
    *,
    parent_source: str | Path | None = None,
    fork_source: str | Path | None = None,
    parent_id: str = DEFAULT_PARENT_ID,
    fork_id: str | None = DEFAULT_FORK_ID,
    synthetic: bool = False,
    fork_step: int = 800,
    steps: int = 1000,
    sample_every: int = 50,
    sample_delay: float = 0.035,
    step_delay: float = 0.0,
    checkpoint_at: Sequence[int] = (),
    hold_after: float = 0.0,
    wait: bool = True,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Replay recorded or synthetic parent/fork fine-tune runs via ``run.start`` in Caliper App."""
    ws = Path(workspace_dir).resolve()
    try:
        rel_script = REPLAY_FINETUNE_SCRIPT_PATH.resolve().relative_to(ws).as_posix()
    except ValueError:
        dst = ws / "scripts" / "replay_finetune.py"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPLAY_FINETUNE_SCRIPT_PATH, dst)
        rel_script = "scripts/replay_finetune.py"

    ctl = HostedFinetuneController(client)
    started_ids: list[str] = []

    parent_args: list[str] = [
        "--steps",
        str(int(steps)),
        "--sample-delay",
        f"{float(sample_delay):.4f}",
        "--step-delay",
        f"{float(step_delay):.4f}",
    ]
    if float(hold_after) > 0.0:
        parent_args.extend(["--hold-after", f"{float(hold_after):.3f}"])
    if synthetic:
        parent_args.extend(["--synthetic", "--start-step", "1", "--sample-every", str(int(sample_every)), "--lr", "1e-4"])
        if checkpoint_at:
            parent_args.extend(["--checkpoint-at", ",".join(str(int(st)) for st in checkpoint_at)])
    else:
        if parent_source is None:
            raise UnetAppError("parent_source is required when synthetic=False")
        parent_args.extend(["--source-dir", str(Path(parent_source).resolve())])

    ctl.start_finetune(script=rel_script, run_id=parent_id, extra_args=parent_args)
    started_ids.append(parent_id)

    if fork_id is not None and (synthetic or fork_source is not None):
        fork_args: list[str] = [
            "--steps",
            str(int(steps)),
            "--sample-delay",
            f"{float(sample_delay):.4f}",
            "--step-delay",
            f"{float(step_delay):.4f}",
        ]
        if synthetic:
            fork_args.extend(
                [
                    "--synthetic",
                    "--is-fork",
                    "--start-step",
                    str(int(fork_step) + 1),
                    "--sample-every",
                    str(int(sample_every)),
                    "--lr",
                    "1e-3",
                ]
            )
        else:
            assert fork_source is not None
            fork_args.extend(["--source-dir", str(Path(fork_source).resolve())])
        ctl.start_finetune(script=rel_script, run_id=fork_id, extra_args=fork_args)
        started_ids.append(fork_id)

    runs = ctl.wait_for_completion(started_ids, timeout=timeout, poll_s=0.2) if wait else ctl.list_runs()
    result: dict[str, Any] = {"run_ids": started_ids, "runs": runs}
    if wait:
        p_steps = ctl.catalog_sample(f"run:{parent_id}/sample_128/steps").get("slice", {}).get("values") or []
        result["parent_sample_steps"] = [int(round(float(v))) for v in p_steps]
        if fork_id in started_ids:
            f_steps = ctl.catalog_sample(f"run:{fork_id}/sample_128/steps").get("slice", {}).get("values") or []
            result["fork_sample_steps"] = [int(round(float(v))) for v in f_steps]
    return result


def open_unet_blueprint(
    client: CommandClient,
    blueprint_path: str | Path = UNET_BLUEPRINT_PATH,
    *,
    piece_hashes: Mapping[str, str] | None = None,
    staged: bool = False,
) -> dict[str, Any]:
    """Load ``unet.blueprint.toml`` into Caliper App via ``blueprint.new`` + ``blueprint.set_text``."""
    return load_instrument(
        client,
        view="unet",
        blueprint_path=blueprint_path,
        piece_hashes=piece_hashes,
        staged=staged,
    )


def check_blueprint(
    client: CommandClient,
    *,
    width: int = 1440,
    height: int = 900,
    reveal: bool = True,
    text: str | None = None,
) -> dict[str, Any]:
    """Invoke ``blueprint.check`` on the open blueprint (or explicit ``text``)."""
    kwargs: dict[str, Any] = {
        "width": int(width),
        "height": int(height),
        "reveal": bool(reveal),
    }
    if text is not None:
        kwargs["text"] = text
    return client.call("blueprint.check", **kwargs)


def assert_clean_blueprint_check(
    report: Mapping[str, Any],
    *,
    max_frame_ms: float = 16.0,
    allow_missing_sources: bool = False,
) -> None:
    """Assert that a ``blueprint.check`` report has zero errors, lint, clipping, overlap, and meets frame budget."""
    failures: list[str] = []
    if not allow_missing_sources and not report.get("ok"):
        failures.append(f"ok={report.get('ok')!r}")
    for key in ("runtime_errors", "lint", "nan_values", "clipped_text", "overlapping_text"):
        items = report.get(key) or []
        if items:
            failures.append(f"{key}={items!r}")
    if not allow_missing_sources:
        for key in ("missing_sources", "empty_sources"):
            items = report.get(key) or []
            if items:
                failures.append(f"{key}={items!r}")
    frame_ms = float(report.get("total_frame_ms") or 0.0)
    if frame_ms > max_frame_ms:
        failures.append(f"total_frame_ms={frame_ms:.2f} > {max_frame_ms:.2f}")
    if failures:
        raise UnetAppError("blueprint.check failed: " + "; ".join(failures))


def capture_png(api_file: str | Path, out_path: str | Path, *, timeout: float = 30.0) -> Path:
    """Capture the current Caliper App frame as a PNG via ``GET /v0/capture.png``."""
    endpoint = json.loads(Path(api_file).read_text(encoding="utf-8"))
    port = int(endpoint["port"])
    token = str(endpoint["token"])
    base_url = str(endpoint.get("url") or f"http://127.0.0.1:{port}/v0").rstrip("/")
    prefix = "/" + base_url.split("://", 1)[-1].split("/", 1)[-1].strip("/")
    path = f"{prefix}/capture.png"

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Authorization": f"Bearer {token}"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise UnetAppError(f"GET {path} failed with HTTP {response.status}: {body[:300]!r}")
        if not body.startswith(b"\x89PNG\r\n\x1a\n"):
            raise UnetAppError(f"GET {path} did not return PNG data ({len(body)} bytes)")
    finally:
        conn.close()

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(body)
    os.replace(tmp, target)
    return target


def _find_program_panel(client: CommandClient, program_id: str) -> str | None:
    """Resolve the panel ID hosting ``program_id`` from the open blueprint or known views."""
    try:
        bp_info = client.call("blueprint.get")
    except (CommandError, KeyError, NotImplementedError):
        bp_info = {}
    bp_json = bp_info.get("json") if isinstance(bp_info, dict) else None
    if isinstance(bp_json, dict):
        for prog in bp_json.get("program", []):
            if isinstance(prog, dict) and prog.get("id") == program_id and prog.get("panel"):
                return str(prog["panel"])
    for view_name, spec in INSTRUMENT_VIEWS.items():
        if spec.get("ui_program_id") == program_id or spec.get("program_id") == program_id:
            return view_name
    return None


def _tensor_has_nonfinite(values: Any) -> bool:
    if not isinstance(values, list):
        return False
    for val in values:
        if val is None or isinstance(val, str):
            return True
        if isinstance(val, (int, float)) and not math.isfinite(float(val)):
            return True
    return False


def _finetune_state_settled(client: CommandClient, panel_id: str) -> bool:
    """Return True once the Fine-Tune panel has settled ``fork_loss_start`` and sample indices."""
    try:
        pd = client.call("panel.data", panel=panel_id)
    except (CommandError, KeyError, NotImplementedError):
        return True
    data = pd.get("data") if isinstance(pd, dict) else None
    if not isinstance(data, dict):
        return True

    ui_piece = data.get("ui_piece")
    if isinstance(ui_piece, dict):
        if ui_piece.get("state") == "refused" or ui_piece.get("error"):
            raise UnetAppError(f"UI piece on panel {panel_id!r} failed: {ui_piece!r}")
        if ui_piece.get("state") != "ready":
            return False

    try:
        state_resp = client.call("state.get")
    except (CommandError, KeyError, NotImplementedError):
        state_resp = {}
    states = {
        str(item["id"]): item.get("value")
        for item in (state_resp.get("states") or [])
        if isinstance(item, dict) and "id" in item
    }

    tensors = data.get("tensors") if isinstance(data.get("tensors"), dict) else {}
    series = data.get("series") if isinstance(data.get("series"), dict) else {}

    fork_tensor = tensors.get("fork_loss")
    if isinstance(fork_tensor, dict):
        vals = fork_tensor.get("values")
        if _tensor_has_nonfinite(vals):
            return False
        if isinstance(vals, list) and len(vals) == 0 and int(states.get("fork_loss_start") or 0) > 0:
            return False

    fork_series = series.get("fork_loss")
    if isinstance(fork_series, dict):
        xs = fork_series.get("x")
        if isinstance(xs, list) and xs and isinstance(xs[0], (int, float)) and float(xs[0]) >= 1.0:
            return False

    if "selected_step" in states:
        sel_step = int(states["selected_step"])
        p_steps_raw = (tensors.get("parent_sample_steps") or {}).get("values") if isinstance(tensors.get("parent_sample_steps"), dict) else None
        if isinstance(p_steps_raw, list) and p_steps_raw and "parent_sample_idx" in states:
            p_steps = [int(round(float(v))) for v in p_steps_raw if isinstance(v, (int, float)) and math.isfinite(float(v))]
            if p_steps:
                want_p = -1 if sel_step < 0 else _nearest_step_index(p_steps, sel_step)
                if int(states["parent_sample_idx"]) != want_p:
                    return False

        f_steps_raw = (tensors.get("fork_sample_steps") or {}).get("values") if isinstance(tensors.get("fork_sample_steps"), dict) else None
        if isinstance(f_steps_raw, list) and f_steps_raw and "fork_sample_idx" in states:
            f_steps = [int(round(float(v))) for v in f_steps_raw if isinstance(v, (int, float)) and math.isfinite(float(v))]
            if f_steps:
                if sel_step < 0:
                    want_f = -1
                elif sel_step >= f_steps[0]:
                    want_f = _nearest_step_index(f_steps, sel_step)
                else:
                    want_f = 0
                if int(states["fork_sample_idx"]) != want_f:
                    return False

    return True


def wait_for_ui_frames(
    client: CommandClient,
    program_id: str = "finetune_stage",
    min_frames: int = 3,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Wait until a UI piece program renders at least ``min_frames`` settled frames.

    Polls ``program.status`` for ``ui.frames`` / ``ui.error`` when reported by the host,
    and otherwise verifies UI piece readiness via ``panel.data`` and advances live frames
    through ``capture.frame`` until state writes (such as ``fork_loss_start`` and sample
    indices) have settled.
    """
    need = max(1, int(min_frames))
    deadline = time.monotonic() + float(timeout)
    baseline_frames: int | None = None
    captured_frames = 0
    last_entry: dict[str, Any] | None = None
    panel_id: str | None = None
    panel_resolved = False

    while True:
        status = client.call("program.status")
        entry: dict[str, Any] | None = None
        for item in status.get("programs", []):
            if isinstance(item, dict) and item.get("id") == program_id:
                entry = item
                break
        last_entry = entry

        ui_status = entry.get("ui") if isinstance(entry, dict) else None
        if isinstance(ui_status, dict):
            if ui_status.get("error"):
                raise UnetAppError(f"{program_id} ui error: {ui_status['error']}")
            frames = int(ui_status.get("frames") or 0)
            if baseline_frames is None:
                baseline_frames = frames
            target_frames = max(need, baseline_frames + need)
            if frames >= target_frames:
                if not panel_resolved:
                    panel_id = _find_program_panel(client, program_id)
                    panel_resolved = True
                if panel_id != "finetune" or _finetune_state_settled(client, panel_id):
                    return entry
            if time.monotonic() >= deadline:
                raise UnetAppError(
                    f"Timed out waiting for {program_id} ui frames >= {target_frames}: {last_entry!r}"
                )
            time.sleep(0.02)
            continue

        if isinstance(entry, dict):
            err = entry.get("error")
            if isinstance(err, dict) and err.get("code") != "piece.bad_manifest":
                raise UnetAppError(f"{program_id} program error: {err}")

        if not panel_resolved:
            panel_id = _find_program_panel(client, program_id)
            panel_resolved = True

        if panel_id is not None:
            pd = client.call("panel.data", panel=panel_id)
            data = pd.get("data") if isinstance(pd, dict) else None
            ui_piece = data.get("ui_piece") if isinstance(data, dict) else None
            if isinstance(ui_piece, dict):
                if ui_piece.get("state") == "refused" or ui_piece.get("error"):
                    raise UnetAppError(f"{program_id} ui error: {ui_piece!r}")
                if ui_piece.get("state") != "ready":
                    if time.monotonic() >= deadline:
                        raise UnetAppError(f"Timed out waiting for {program_id} ui ready: {ui_piece!r}")
                    time.sleep(0.02)
                    continue

        client.call("capture.frame")
        captured_frames += 1

        if captured_frames >= need:
            if panel_id != "finetune" or _finetune_state_settled(client, panel_id):
                return {
                    **(entry if isinstance(entry, dict) else {"id": program_id}),
                    "ui": {"frames": captured_frames, "error": None},
                }

        if time.monotonic() >= deadline:
            raise UnetAppError(
                f"Timed out waiting for {program_id} to settle after {captured_frames} UI frames: {last_entry!r}"
            )


def wait_for_draw_running(
    client: CommandClient,
    program_id: str = "unet_slabs",
    *,
    min_resource_step: int = 1,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Wait until a piece program's draw half reaches ``running`` with resources at or above ``min_resource_step``."""
    deadline = time.monotonic() + timeout
    last_entry: dict[str, Any] | None = None
    while True:
        status = client.call("program.status")
        for entry in status.get("programs", []):
            if not isinstance(entry, dict) or entry.get("id") != program_id:
                continue
            last_entry = entry
            draw = entry.get("draw") or {}
            if draw.get("error"):
                raise UnetAppError(f"{program_id} draw error: {draw['error']}")
            if entry.get("error"):
                raise UnetAppError(f"{program_id} derive error: {entry['error']}")
            res_step = int(draw.get("resource_step") or 0)
            if draw.get("state") == "running" and res_step >= min_resource_step:
                return entry
        if time.monotonic() >= deadline:
            raise UnetAppError(
                f"Timed out waiting for {program_id} draw running at step >= {min_resource_step}: {last_entry!r}"
            )
        time.sleep(0.05)


class CaliperAppSession(AbstractContextManager):
    """Manage a hidden Caliper App process, its API/MCP client, and clean PID termination."""

    def __init__(
        self,
        caliper_bin: str | Path,
        *,
        workspace_dir: str | Path,
        data_dir: str | Path,
        live_url: str | None = None,
        instruments_dirs: Sequence[str | Path] = (),
        window_size: str = "1440x900",
        mcp_bin: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 90.0,
        log_path: str | Path | None = None,
    ) -> None:
        self.caliper_bin = Path(caliper_bin)
        self.workspace_dir = Path(workspace_dir)
        self.data_dir = Path(data_dir)
        self.live_url = live_url
        self.instruments_dirs = [Path(d) for d in instruments_dirs]
        self.window_size = str(window_size)
        self.mcp_bin = Path(mcp_bin) if mcp_bin is not None else None
        self.extra_env = dict(env or {})
        self.timeout = float(timeout)
        self.log_path = Path(log_path) if log_path is not None else None
        self.api_file = self.data_dir / "api.json"
        self.process: subprocess.Popen | None = None
        self.client: CommandClient | None = None
        self._log_file = None

    def __enter__(self) -> "CaliperAppSession":
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if self.api_file.exists():
            self.api_file.unlink()
        write_mcp_allow_all(self.data_dir)

        cmd = [
            str(self.caliper_bin),
            "--hidden",
            "--api",
            "--api-port",
            "0",
            "--workspace",
            str(self.workspace_dir),
        ]
        for inst_dir in self.instruments_dirs:
            cmd.extend(["--instruments", str(inst_dir)])
        if self.live_url:
            cmd.extend(["--url", self.live_url])

        proc_env = os.environ.copy()
        proc_env.pop("CALIPER_TEST_NO_WINDOW", None)
        proc_env["CALIPER_DATA_DIR"] = str(self.data_dir)
        proc_env["CALIPER_WINDOW_SIZE"] = self.window_size
        proc_env.update(self.extra_env)

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("wb")
            stdout_dst = self._log_file
            stderr_dst = subprocess.STDOUT
        else:
            stdout_dst = subprocess.DEVNULL
            stderr_dst = subprocess.DEVNULL

        self.process = subprocess.Popen(cmd, stdout=stdout_dst, stderr=stderr_dst, env=proc_env)
        try:
            wait_for_api_file(self.api_file, process=self.process, timeout=self.timeout)
            if self.mcp_bin is not None:
                self.client = McpClient(self.mcp_bin, self.api_file, env=proc_env, timeout=self.timeout)
            else:
                self.client = ApiClient(self.api_file, timeout=self.timeout)
        except BaseException:
            self.close()
            raise
        return self

    def capture(self, out_path: str | Path, *, timeout: float = 30.0) -> Path:
        """Capture the current frame as a PNG via HTTP API."""
        return capture_png(self.api_file, out_path, timeout=timeout)

    def close(self) -> None:
        client, self.client = self.client, None
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass
        proc, self.process = self.process, None
        stop_process(proc, timeout=15.0)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caliper-bin", type=Path, required=True, help="Path to the Caliper App binary")
    parser.add_argument("--mcp-bin", type=Path, default=None, help="Optional caliper-mcp binary for MCP transport")
    parser.add_argument("--workspace", type=Path, required=True, help="Workspace directory for pieces")
    parser.add_argument("--data-dir", type=Path, required=True, help="Caliper data directory for api.json")
    parser.add_argument("--url", type=str, default=None, help="Optional live Caliper stream URL")
    parser.add_argument("--size", type=str, default="1440x900", help="Hidden window size WxH")
    parser.add_argument(
        "--view",
        type=str,
        choices=tuple(sorted(INSTRUMENT_VIEWS)),
        default="unet",
        help="Diffusion instrument view to load",
    )
    parser.add_argument("--sync-hashes", action="store_true", help="Write computed piece hashes back into repo files")
    parser.add_argument("--check", action="store_true", help="Run blueprint.check and verify zero errors/lint")
    parser.add_argument("--pin-slab", type=int, default=None, help="Optional slab index 0..17 to pin before capture")
    parser.add_argument(
        "--focus-word",
        type=float,
        default=None,
        help="Optional continuous word focus -1.0..6.0 for word_attribution view",
    )
    parser.add_argument("--parent-id", type=str, default=DEFAULT_PARENT_ID, help="Parent run ID for finetune view")
    parser.add_argument("--fork-id", type=str, default=DEFAULT_FORK_ID, help="Fork run ID for finetune view")
    parser.add_argument("--step", type=int, default=None, help="Optional selected_step for finetune view")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG path to capture after loading")
    args = parser.parse_args(argv)

    width_s, _, height_s = args.size.lower().partition("x")
    width = int(width_s or 1440)
    height = int(height_s or 900)

    with CaliperAppSession(
        args.caliper_bin,
        workspace_dir=args.workspace,
        data_dir=args.data_dir,
        live_url=args.url,
        instruments_dirs=(INSTRUMENTS_DIR,),
        window_size=args.size,
        mcp_bin=args.mcp_bin,
    ) as session:
        assert session.client is not None
        hashes = register_workspace_pieces(
            session.client,
            args.workspace,
            PIECES_DIR,
            sync_source_hashes=args.sync_hashes,
        )
        if args.sync_hashes:
            for spec in INSTRUMENT_VIEWS.values():
                bp_path = Path(spec["blueprint_path"])
                if bp_path.is_file():
                    bp_text = bp_path.read_text(encoding="utf-8")
                    bp_path.write_text(render_blueprint_with_hashes(bp_text, hashes), encoding="utf-8")

        load_instrument(
            session.client,
            view=args.view,
            piece_hashes=hashes,
            parent_id=args.parent_id,
            fork_id=args.fork_id,
        )
        state_changed = False
        if args.pin_slab is not None:
            session.client.call("state.set", id="selected_slab", value=int(args.pin_slab))
            state_changed = True
        if args.focus_word is not None:
            session.client.call("state.set", id="focus_word", value=float(args.focus_word))
            state_changed = True
        if args.step is not None:
            if args.view == "finetune":
                set_finetune_step(session.client, int(args.step))
            else:
                session.client.call("state.set", id="selected_step", value=int(args.step))
                state_changed = True

        ui_prog = str(INSTRUMENT_VIEWS[args.view]["ui_program_id"])
        if state_changed or (args.out is not None and args.view != "finetune"):
            wait_for_ui_frames(session.client, program_id=ui_prog, min_frames=3)

        summary: dict[str, Any] = {"hashes": hashes}
        if args.check:
            report = check_blueprint(session.client, width=width, height=height, reveal=True)
            assert_clean_blueprint_check(report, allow_missing_sources=(args.url is None))
            summary["blueprint_check"] = {
                "ok": report.get("ok"),
                "total_frame_ms": report.get("total_frame_ms"),
                "lint": report.get("lint"),
                "clipped_text": report.get("clipped_text"),
                "overlapping_text": report.get("overlapping_text"),
            }
        if args.out is not None:
            captured = session.capture(args.out)
            summary["capture"] = str(captured)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
