"""Offline tests for the hosted fine-tune and fork controller."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import stat
import threading
from typing import Any

import pytest

from caliper_diffusion.hosted_finetune import (
    REQUIRED_RUN_VIEWS,
    ApiClient,
    CommandError,
    HostedFinetuneController,
    HostedFinetuneError,
    format_run_params,
    inspect_run_checkpoints,
    wait_for_api_file,
    write_mcp_allow_all,
    write_test_approvals,
)


class _FakeClient:
    """In-memory stub simulating Caliper App's ModelRunner and RunSources."""

    def __init__(self, *, fail_fork: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.runs: dict[str, dict[str, Any]] = {}
        self.logs: dict[str, list[str]] = {}
        self.tick = 0
        self.fail_fork = fail_fork
        self.parent_steps = [0, 400, 800, 900, 1000]
        self.parent_idx = 0
        self.fork_ticks = 0

    def call(self, name: str, /, **args: Any) -> dict[str, Any]:
        self.calls.append((name, dict(args)))
        if name == "run.start":
            rid = args.get("id") or "finetune-1"
            entry = {
                "id": rid,
                "script": args["script"],
                "args": list(args.get("args", [])),
                "state": "running",
                "managed": True,
                "step": 0,
            }
            self.runs[rid] = entry
            self.logs[rid] = [f"started {rid}"]
            return {"run": dict(entry)}

        if name == "run.fork":
            parent = args["run"]
            rid = args.get("id") or "finetune-2"
            entry = {
                "id": rid,
                "parent": parent,
                "script": self.runs[parent]["script"],
                "args": list(self.runs[parent]["args"]),
                "state": "failed" if self.fail_fork else "running",
                "managed": True,
                "step": args.get("step", 800),
                "error": "simulated fork error" if self.fail_fork else None,
            }
            self.runs[rid] = entry
            self.logs[rid] = [f"forked {rid} from {parent}"]
            return {"run": dict(entry)}

        if name == "run.list":
            return {"runs": [dict(entry) for entry in self.runs.values()]}

        if name == "run.state":
            rid = args["run"]
            entry = self.runs[rid]
            return {"attached": True, "control": True, "state": entry["state"], "step": entry.get("step")}

        if name == "run.logs":
            rid = args["run"]
            return {"run": rid, "lines": list(self.logs.get(rid, []))}

        if name == "events.wait":
            self.tick += 1
            if "finetune-1" in self.runs and self.runs["finetune-1"]["state"] == "running":
                if self.parent_idx + 1 < len(self.parent_steps):
                    self.parent_idx += 1
                    step = self.parent_steps[self.parent_idx]
                    self.runs["finetune-1"]["step"] = step
                    if step >= 1000 and "finetune-2" in self.runs:
                        self.runs["finetune-1"]["state"] = "exited"
                        self.runs["finetune-1"]["exit_code"] = 0
                elif "finetune-2" in self.runs:
                    self.runs["finetune-1"]["state"] = "exited"
                    self.runs["finetune-1"]["exit_code"] = 0
            if "finetune-2" in self.runs and self.runs["finetune-2"]["state"] == "running":
                self.fork_ticks += 1
                self.runs["finetune-2"]["step"] = 800 + self.fork_ticks * 100
                if self.fork_ticks >= 2:
                    self.runs["finetune-2"]["state"] = "exited"
                    self.runs["finetune-2"]["exit_code"] = 0
            return {"cursor": self.tick, "events": [], "lost": False}

        if name == "catalog.list":
            entries = []
            for rid in sorted(self.runs):
                for view in REQUIRED_RUN_VIEWS:
                    entries.append({
                        "id": f"run:{rid}/{view}",
                        "kind": "run",
                        "name": f"{rid}/{view}",
                    })
            return {"entries": entries, "truncated": False, "warnings": []}

        raise CommandError(name, "command.unknown", f"unknown command {name}")


def test_format_run_params_variants():
    assert format_run_params(None) == []
    assert format_run_params({"lr": 1e-3}) == [{"name": "lr", "value": 1e-3}]
    assert format_run_params([{"name": "lr", "value": 1e-3}]) == [{"name": "lr", "value": 1e-3}]
    with pytest.raises(ValueError, match="Duplicate"):
        format_run_params([{"name": "lr", "value": 1e-3}, {"name": "lr", "value": 2e-3}])
    with pytest.raises(ValueError, match="non-empty"):
        format_run_params([{"name": " ", "value": 1}])


def test_controller_runs_parent_and_kept_fork_and_checks_catalog():
    stub = _FakeClient()
    ctl = HostedFinetuneController(stub)
    summary = ctl.run_finetune_and_fork(
        data_dir=Path("noaa"),
        steps=1000,
        sample_every=50,
        fork_step=800,
        fork_from_kept=True,
        fork_lr=1e-3,
        poll_s=0.01,
    )
    assert summary["parent_id"] == "finetune-1"
    assert summary["fork_id"] == "finetune-2"
    assert summary["fork_trigger_step"] == 800
    assert summary["fork_from_kept"] is True
    assert summary["missing_catalog_ids"] == []
    assert summary["runs"]["finetune-1"]["state"] == "exited"
    assert summary["runs"]["finetune-2"]["state"] == "exited"

    start_call = next(args for name, args in stub.calls if name == "run.start")
    assert start_call["script"] == "src/caliper_diffusion/finetune.py"
    assert "--data" in start_call["args"]
    assert "--steps" in start_call["args"]

    fork_call = next(args for name, args in stub.calls if name == "run.fork")
    assert fork_call == {
        "run": "finetune-1",
        "id": "finetune-2",
        "step": 800,
        "params": [{"name": "lr", "value": 1e-3}],
    }


def test_controller_supports_live_fork_without_step():
    stub = _FakeClient()
    ctl = HostedFinetuneController(stub)
    summary = ctl.run_finetune_and_fork(fork_from_kept=False, fork_step=800, poll_s=0.01)
    assert summary["fork_from_kept"] is False
    fork_call = next(args for name, args in stub.calls if name == "run.fork")
    assert "step" not in fork_call
    assert fork_call["params"] == [{"name": "lr", "value": 1e-3}]


def test_controller_catalog_sample_passes_axis_arrays():
    class _SampleStub:
        def __init__(self) -> None:
            self.last: tuple[str, dict[str, Any]] | None = None

        def call(self, name: str, /, **args: Any) -> dict[str, Any]:
            self.last = (name, dict(args))
            return {"id": args["id"], "slice": {"start": [0], "shape": [2], "values": [0.0, 50.0]}}

    stub = _SampleStub()
    ctl = HostedFinetuneController(stub)
    ctl.catalog_sample("run:finetune-1/sample/steps")
    assert stub.last == ("catalog.sample", {"id": "run:finetune-1/sample/steps"})
    ctl.catalog_sample("run:finetune-1/sample/steps", start=[0], count=[4])
    assert stub.last == ("catalog.sample", {"id": "run:finetune-1/sample/steps", "start": [0], "count": [4]})


def test_controller_surfaces_failed_run_logs():
    stub = _FakeClient(fail_fork=True)
    ctl = HostedFinetuneController(stub)
    with pytest.raises(HostedFinetuneError, match="simulated fork error"):
        ctl.run_finetune_and_fork(poll_s=0.01)


def test_api_client_loopback_http_and_token_refresh(tmp_path: Path):
    received: list[tuple[str, str, dict[str, Any]]] = []
    state = {"token": "tok-initial-1234567890123456"}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {state['token']}":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            cmd = self.path.rsplit("/", 1)[-1]
            received.append((cmd, self.headers.get("Content-Type", ""), body))
            if cmd == "run.fail":
                reply = {"id": "api-1", "ok": False, "error": {"code": "run.not_found", "message": "missing", "where": "args.run"}}
            else:
                reply = {"id": "api-1", "ok": True, "result": {"echo": body, "cmd": cmd}}
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args):
            return None

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    api_file = tmp_path / "api.json"
    api_file.write_text(json.dumps({
        "version": 1,
        "port": port,
        "token": state["token"],
        "url": f"http://127.0.0.1:{port}/v0",
    }))
    try:
        with ApiClient(api_file) as client:
            res = client.call("run.list")
            assert res == {"echo": {}, "cmd": "run.list"}

            # Rotate token in api.json and confirm automatic 401 refresh.
            state["token"] = "tok-rotated-9876543210987654"
            api_file.write_text(json.dumps({
                "version": 1,
                "port": port,
                "token": state["token"],
                "url": f"http://127.0.0.1:{port}/v0",
            }))
            res2 = client.call("catalog.list", kind="run")
            assert res2 == {"echo": {"kind": "run"}, "cmd": "catalog.list"}

            with pytest.raises(CommandError, match="run.not_found"):
                client.call("run.fail", run="missing")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    assert [cmd for cmd, _, _ in received] == ["run.list", "catalog.list", "run.fail"]
    assert all(ct == "application/json" for _, ct, _ in received)


def test_inspect_run_checkpoints_and_permission_helpers(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    (runs_dir / "finetune-1" / "kept").mkdir(parents=True)
    (runs_dir / "finetune-2" / "kept").mkdir(parents=True)
    (runs_dir / "finetune-1" / "kept" / "checkpoint-1.pt").write_bytes(b"a" * 1000)
    (runs_dir / "finetune-1" / "kept" / "checkpoint-800.pt").write_bytes(b"b" * 1024)
    (runs_dir / "finetune-1" / "output.log").write_text("step 800 ok\n")
    (runs_dir / "finetune-2" / "resume-800.pt").write_bytes(b"b" * 1024)
    (runs_dir / "finetune-2" / "kept" / "checkpoint-800.pt").write_bytes(b"c" * 1024)
    (runs_dir / "finetune-2" / "output.log").write_text(
        "caliper: the run keeps no checkpoint after step 800: one holds 999 bytes\n"
    )

    info = inspect_run_checkpoints(runs_dir, ("finetune-1", "finetune-2"))
    assert info["finetune-1"]["kept_count"] == 2
    assert info["finetune-1"]["kept_min_step"] == 1
    assert info["finetune-1"]["kept_max_step"] == 800
    assert info["finetune-1"]["kept_bytes_min"] == 1000
    assert info["finetune-1"]["kept_bytes_max"] == 1024
    assert info["finetune-1"]["budget_warnings"] == []
    assert info["finetune-2"]["root_checkpoints"] == [{"name": "resume-800.pt", "kind": "resume", "step": 800, "bytes": 1024}]
    assert len(info["finetune-2"]["budget_warnings"]) == 1

    perms = write_mcp_allow_all(tmp_path / "data")
    assert json.loads(perms.read_text())["modes"]["mcp"] == "allow_all"
    if os.name == "posix":
        assert stat.S_IMODE(perms.stat().st_mode) == 0o600

    approvals = write_test_approvals(tmp_path / "approvals.txt", repeat=2)
    lines = approvals.read_text().splitlines()
    assert lines.count("approve run.start mcp") == 2
    assert lines.count("approve run.fork mcp") == 2

    api_file = tmp_path / "data" / "api.json"
    api_file.write_text(json.dumps({"port": 12345, "token": "abc"}))
    assert wait_for_api_file(api_file, timeout=1.0)["port"] == 12345
    with pytest.raises(HostedFinetuneError, match="Timed out"):
        wait_for_api_file(tmp_path / "missing-api.json", timeout=0.1)
