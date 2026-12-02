"""Helpers and CLI to register U-Net pieces, validate blueprints, and capture frames in Caliper App."""

from __future__ import annotations

import argparse
from contextlib import AbstractContextManager
import http.client
import json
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

INSTRUMENT_VIEWS: dict[str, dict[str, Any]] = {
    "unet": {
        "blueprint_path": UNET_BLUEPRINT_PATH,
        "title": "Model 3D",
        "program_id": "unet_slabs",
    },
    "word_attribution": {
        "blueprint_path": WORD_ATTRIBUTION_BLUEPRINT_PATH,
        "title": "Word Attribution",
        "program_id": "word_attribution_layers",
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


def load_instrument(
    client: CommandClient,
    *,
    view: str = "unet",
    blueprint_path: str | Path | None = None,
    piece_hashes: Mapping[str, str] | None = None,
    staged: bool = False,
) -> dict[str, Any]:
    """Load a diffusion instrument blueprint into Caliper App via ``blueprint.new`` + ``blueprint.set_text``."""
    spec = INSTRUMENT_VIEWS.get(view)
    if spec is None:
        known = ", ".join(sorted(INSTRUMENT_VIEWS))
        raise UnetAppError(f"Unknown instrument view {view!r}; expected one of: {known}")
    target_path = Path(blueprint_path) if blueprint_path is not None else Path(spec["blueprint_path"])
    raw_text = target_path.read_text(encoding="utf-8")
    text = render_blueprint_with_hashes(raw_text, piece_hashes) if piece_hashes else raw_text
    state = client.call("blueprint.get")
    if not state.get("open"):
        client.call("blueprint.new", title=str(spec["title"]))
    return client.call("blueprint.set_text", text=text, staged=bool(staged))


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

        load_instrument(session.client, view=args.view, piece_hashes=hashes)
        if args.pin_slab is not None:
            session.client.call("state.set", id="selected_slab", value=int(args.pin_slab))
        if args.focus_word is not None:
            session.client.call("state.set", id="focus_word", value=float(args.focus_word))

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
            time.sleep(0.3)
            captured = session.capture(args.out)
            summary["capture"] = str(captured)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
