"""Hosted LoRA fine-tune and fork controller for Caliper App (`api.json` or `caliper-mcp`)."""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Protocol, Sequence

DEFAULT_FINETUNE_SCRIPT = "src/caliper_diffusion/finetune.py"
DEFAULT_PARENT_ID = "finetune-1"
DEFAULT_FORK_ID = "finetune-2"
DEFAULT_STEPS = 1000
DEFAULT_SAMPLE_EVERY = 50
DEFAULT_FORK_STEP = 800
DEFAULT_FORK_LR = 1e-3

REQUIRED_RUN_VIEWS: tuple[str, ...] = (
    "loss",
    "lr",
    "lr_used",
    "grad_norm",
    "sample",
    "sample/steps",
    "sample/history",
    "sample_128",
    "sample_128/steps",
    "sample_128/history",
    "photo",
    "lora_norms",
    "lora_norm_steps",
)

_MCP_META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "caliper-diffusion-hosted", "version": "0.1.0"},
}
_CHECKPOINT_RE = re.compile(r"^(checkpoint|resume)-(\d+)\.([a-z0-9]+)$")


class HostedFinetuneError(RuntimeError):
    """Raised when a hosted fine-tune operation or readiness wait fails."""


class CommandError(HostedFinetuneError):
    """Raised when a Caliper App command returns an error envelope."""

    def __init__(self, command: str, code: str, message: str, where: str = "") -> None:
        self.command = command
        self.code = code
        self.message = message
        self.where = where
        detail = f" ({where})" if where else ""
        super().__init__(f"{command} failed [{code}]{detail}: {message}")


class CommandClient(Protocol):
    """Minimal command transport implemented by ApiClient and McpClient."""

    def call(self, name: str, /, **args: Any) -> dict[str, Any]:
        ...


def format_run_params(
    params: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Convert a parameter mapping or list into Caliper's ``[{name, value}]`` wire list."""
    if params is None:
        return []
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    if isinstance(params, Mapping):
        raw_items = [{"name": key, "value": value} for key, value in params.items()]
    else:
        raw_items = list(params)
    for item in raw_items:
        if not isinstance(item, Mapping) or "name" not in item or "value" not in item:
            raise ValueError(f"Each run parameter must contain 'name' and 'value': {item!r}")
        name = str(item["name"]).strip()
        if not name:
            raise ValueError("Run parameter names must be non-empty")
        if name in seen:
            raise ValueError(f"Duplicate run parameter: {name!r}")
        seen.add(name)
        entries.append({"name": name, "value": item["value"]})
    return entries


def wait_for_api_file(
    api_file: str | Path,
    *,
    process: subprocess.Popen | None = None,
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Wait until Caliper App writes a valid JSON ``api.json`` file."""
    target = Path(api_file)
    deadline = time.monotonic() + timeout
    while True:
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("port") and payload.get("token"):
                return payload
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            pass
        if process is not None and process.poll() is not None:
            raise HostedFinetuneError(
                f"Caliper process exited with code {process.returncode} before writing {target.name}."
            )
        if time.monotonic() >= deadline:
            raise HostedFinetuneError(f"Timed out waiting for {target} after {timeout:.1f}s.")
        time.sleep(0.05)


def write_mcp_allow_all(data_dir: str | Path) -> Path:
    """Write an ``agent-permissions.json`` enabling ``allow_all`` for MCP/API clients."""
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    perms = folder / "agent-permissions.json"
    perms.write_text(
        json.dumps({"version": 1, "modes": {"chat": "ask", "mcp": "allow_all"}, "rules": []}, indent=2) + "\n",
        encoding="utf-8",
    )
    perms.chmod(0o600)
    return perms


def write_test_approvals(
    path: str | Path,
    *,
    commands: Sequence[str] = ("run.start", "run.fork", "run.stop"),
    origin: str = "mcp",
    repeat: int = 4,
) -> Path:
    """Write a ``CALIPER_TEST_APPROVALS`` decision file for hidden Caliper App runs."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"approve {cmd} {origin}" for _ in range(max(1, repeat)) for cmd in commands]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def stop_process(process: subprocess.Popen | None, *, timeout: float = 20.0) -> None:
    """Terminate an owned child process cleanly by exact PID."""
    if process is None or process.poll() is not None:
        return
    try:
        process.send_signal(signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10.0)


class ApiClient:
    """Loopback HTTP client for Caliper App's ``/v0/commands/<name>`` API via ``api.json``."""

    def __init__(self, api_file: str | Path, *, timeout: float = 90.0) -> None:
        self.api_file = Path(api_file)
        self.timeout = float(timeout)
        self._endpoint: dict[str, Any] | None = None

    def _load_endpoint(self, *, force: bool = False) -> dict[str, Any]:
        if self._endpoint is None or force:
            payload = json.loads(self.api_file.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not payload.get("port") or not payload.get("token"):
                raise HostedFinetuneError(f"Invalid API file: {self.api_file}")
            self._endpoint = payload
        return self._endpoint

    def _post(self, endpoint: dict[str, Any], name: str, body: bytes) -> tuple[int, str]:
        port = int(endpoint["port"])
        token = str(endpoint["token"])
        base_url = str(endpoint.get("url") or f"http://127.0.0.1:{port}/v0").rstrip("/")
        prefix = "/" + base_url.split("://", 1)[-1].split("/", 1)[-1].strip("/")
        path = f"{prefix}/commands/{name}"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=self.timeout)
        try:
            conn.request(
                "POST",
                path,
                body=body,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                },
            )
            response = conn.getresponse()
            raw = response.read().decode("utf-8", errors="replace")
            return response.status, raw
        finally:
            conn.close()

    def call(self, name: str, /, **args: Any) -> dict[str, Any]:
        """Invoke a Caliper command and return its ``result`` payload."""
        body = json.dumps(args, allow_nan=False).encode("utf-8")
        endpoint = self._load_endpoint()
        try:
            status, raw = self._post(endpoint, name, body)
        except OSError:
            refreshed = self._load_endpoint(force=True)
            if refreshed == endpoint:
                raise
            status, raw = self._post(refreshed, name, body)
        if status == 401:
            refreshed = self._load_endpoint(force=True)
            if refreshed != endpoint:
                status, raw = self._post(refreshed, name, body)
        if status != 200:
            raise HostedFinetuneError(f"HTTP {status} for {name}: {raw[:500]}")
        envelope = json.loads(raw)
        if not isinstance(envelope, dict):
            raise HostedFinetuneError(f"Unexpected non-object reply for {name}: {raw[:300]}")
        if not envelope.get("ok"):
            err = envelope.get("error") or {}
            raise CommandError(
                name,
                str(err.get("code") or "command.failed"),
                str(err.get("message") or raw[:300]),
                str(err.get("where") or ""),
            )
        result = envelope.get("result")
        return result if isinstance(result, dict) else {}

    def close(self) -> None:
        return None

    def __enter__(self) -> "ApiClient":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False


class McpClient:
    """JSON-RPC stdio client for ``caliper-mcp --api-file <api.json>``."""

    def __init__(
        self,
        mcp_executable: str | Path,
        api_file: str | Path,
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = 90.0,
    ) -> None:
        self.executable = Path(mcp_executable)
        self.api_file = Path(api_file)
        self.timeout = float(timeout)
        self._counter = 0
        self._messages: queue.Queue = queue.Queue()
        proc_env = os.environ.copy() if env is None else dict(env)
        self.process = subprocess.Popen(
            [str(self.executable), "--api-file", str(self.api_file)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            env=proc_env,
        )
        self._reader = threading.Thread(target=self._read_loop, name="caliper-mcp-reader", daemon=True)
        self._reader.start()
        try:
            self.request("server/discover", {})
        except BaseException:
            self.close()
            raise

    def _read_loop(self) -> None:
        try:
            assert self.process.stdout is not None
            for line in self.process.stdout:
                stripped = line.strip()
                if stripped:
                    self._messages.put(json.loads(stripped))
        except BaseException as exc:
            self._messages.put(exc)
        finally:
            self._messages.put(None)

    def request(self, method: str, params: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        assert self.process.stdin is not None
        self._counter += 1
        req_id = self._counter
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": {"_meta": _MCP_META, **params},
        }
        self.process.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self.process.stdin.flush()
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                message = self._messages.get(timeout=remaining)
            except queue.Empty as exc:
                raise HostedFinetuneError(f"MCP {method} timed out.") from exc
            if message is None or isinstance(message, BaseException):
                raise HostedFinetuneError(f"caliper-mcp closed its stream during {method}.")
            if message.get("id") != req_id or "method" in message:
                continue
            if "error" in message:
                raise HostedFinetuneError(f"MCP {method} error: {message['error']}")
            return message.get("result") or {}

    def call(self, name: str, /, **args: Any) -> dict[str, Any]:
        """Call a Caliper command through ``caliper-mcp`` and return its structured content."""
        tool_name = name.replace(".", "_")
        result = self.request("tools/call", {"name": tool_name, "arguments": args})
        if result.get("isError"):
            content = result.get("content")
            raise CommandError(name, "mcp.error", json.dumps(content)[:600])
        structured = result.get("structuredContent")
        return structured if isinstance(structured, dict) else {}

    def close(self) -> None:
        if self.process is not None:
            if self.process.stdin is not None:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
            stop_process(self.process, timeout=10.0)
            if self.process.stdout is not None:
                try:
                    self.process.stdout.close()
                except OSError:
                    pass
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout=5.0)

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *_exc) -> bool:
        self.close()
        return False


class HostedFinetuneController:
    """High-level controller for hosted SD 1.5 LoRA fine-tuning and forking in Caliper App."""

    def __init__(self, client: CommandClient) -> None:
        self.client = client
        self._cursor = 0

    def list_runs(self) -> dict[str, dict[str, Any]]:
        """Return managed and attached runs keyed by run id."""
        body = self.client.call("run.list")
        return {str(entry["id"]): entry for entry in body.get("runs", []) if isinstance(entry, dict) and "id" in entry}

    def run_state(self, run_id: str) -> dict[str, Any]:
        """Return ``run.state`` for ``run_id``."""
        return self.client.call("run.state", run=run_id)

    def run_logs(self, run_id: str, *, lines: int = 50) -> list[str]:
        """Return the trailing log lines of ``run_id``."""
        body = self.client.call("run.logs", run=run_id, lines=int(lines))
        raw = body.get("lines")
        return [str(line) for line in raw] if isinstance(raw, list) else []

    def catalog_list(self, *, kind: str = "run", prefix: str = "", limit: int = 200) -> dict[str, Any]:
        """Return ``catalog.list`` filtered by kind and optional prefix."""
        kwargs: dict[str, Any] = {"kind": kind, "limit": int(limit)}
        if prefix:
            kwargs["prefix"] = prefix
        return self.client.call("catalog.list", **kwargs)

    def catalog_describe(self, source_id: str) -> dict[str, Any]:
        """Return ``catalog.describe`` for one catalog source id."""
        return self.client.call("catalog.describe", id=source_id)

    def catalog_sample(
        self,
        source_id: str,
        *,
        start: Sequence[int] | None = None,
        count: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Return ``catalog.sample`` for one catalog source id."""
        kwargs: dict[str, Any] = {"id": source_id}
        if start is not None:
            kwargs["start"] = [int(idx) for idx in start]
        if count is not None:
            kwargs["count"] = [int(n) for n in count]
        return self.client.call("catalog.sample", **kwargs)

    def pace(self, timeout_s: float = 1.0) -> list[dict[str, Any]]:
        """Wait for a runner event up to ``timeout_s`` seconds."""
        try:
            reply = self.client.call(
                "events.wait",
                cursor=self._cursor,
                kinds=["run"],
                timeout_s=max(0.05, float(timeout_s)),
            )
            if isinstance(reply.get("cursor"), int):
                self._cursor = reply["cursor"]
            events = reply.get("events")
            return events if isinstance(events, list) else []
        except CommandError:
            time.sleep(min(0.25, max(0.05, float(timeout_s))))
            return []

    def _failure_message(self, run_id: str, summary: str) -> str:
        try:
            tail = self.run_logs(run_id, lines=25)
        except Exception:
            tail = []
        if not tail:
            return summary
        return f"{summary}\n--- tail of {run_id} logs ---\n" + "\n".join(tail[-25:])

    def start_finetune(
        self,
        *,
        script: str = DEFAULT_FINETUNE_SCRIPT,
        run_id: str | None = DEFAULT_PARENT_ID,
        data_dir: str | Path | None = None,
        steps: int = DEFAULT_STEPS,
        sample_every: int = DEFAULT_SAMPLE_EVERY,
        accept_license: bool = False,
        extra_args: Sequence[str] = (),
        params: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Start a hosted LoRA fine-tune run via ``run.start``."""
        cli_args: list[str] = ["--steps", str(int(steps)), "--sample-every", str(int(sample_every))]
        if data_dir is not None:
            cli_args.extend(["--data", str(Path(data_dir))])
        if accept_license:
            cli_args.append("--accept-license")
        cli_args.extend(str(item) for item in extra_args)

        payload: dict[str, Any] = {"script": str(script), "args": cli_args}
        if run_id:
            payload["id"] = str(run_id)
        wire_params = format_run_params(params)
        if wire_params:
            payload["params"] = wire_params
        body = self.client.call("run.start", **payload)
        run = body.get("run")
        return run if isinstance(run, dict) else body

    def fork_finetune(
        self,
        parent_id: str,
        *,
        fork_id: str | None = DEFAULT_FORK_ID,
        step: int | None = None,
        params: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Fork an existing hosted run via ``run.fork`` (from kept checkpoint ``step`` or live)."""
        payload: dict[str, Any] = {"run": str(parent_id)}
        if fork_id:
            payload["id"] = str(fork_id)
        if step is not None:
            payload["step"] = int(step)
        wire_params = format_run_params(params)
        if wire_params:
            payload["params"] = wire_params
        body = self.client.call("run.fork", **payload)
        run = body.get("run")
        return run if isinstance(run, dict) else body

    def stop_run(self, run_id: str, *, kill_after_s: float = 10.0) -> dict[str, Any]:
        """Stop a hosted run cleanly via ``run.stop``."""
        body = self.client.call("run.stop", run=str(run_id), kill_after_s=float(kill_after_s))
        run = body.get("run")
        return run if isinstance(run, dict) else body

    def wait_for_state(
        self,
        run_id: str,
        states: Sequence[str],
        *,
        timeout: float = 300.0,
        poll_s: float = 1.0,
    ) -> dict[str, Any]:
        """Wait until ``run_id`` enters one of ``states``."""
        wanted = set(states)
        deadline = time.monotonic() + timeout
        while True:
            entry = self.list_runs().get(run_id)
            if entry is not None:
                state = str(entry.get("state") or "")
                if state in wanted:
                    return entry
                if state == "failed":
                    raise HostedFinetuneError(
                        self._failure_message(run_id, f"Run {run_id} failed: {entry.get('error')}")
                    )
                if state == "exited" and "exited" not in wanted:
                    raise HostedFinetuneError(
                        self._failure_message(
                            run_id,
                            f"Run {run_id} exited with code {entry.get('exit_code')} before reaching {sorted(wanted)}.",
                        )
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                current = None if entry is None else entry.get("state")
                raise HostedFinetuneError(
                    f"Timed out waiting for {run_id} to reach {sorted(wanted)} (last state={current!r})."
                )
            self.pace(min(poll_s, remaining))

    def wait_for_step(
        self,
        run_id: str,
        target_step: int,
        *,
        timeout: float = 1800.0,
        poll_s: float = 1.0,
    ) -> dict[str, Any]:
        """Wait until ``run_id`` reaches ``step >= target_step`` while running or paused."""
        goal = int(target_step)
        deadline = time.monotonic() + timeout
        last_step: int | None = None
        while True:
            entry = self.list_runs().get(run_id)
            if entry is not None:
                state = str(entry.get("state") or "")
                step_val = entry.get("step")
                if step_val is None and state in ("running", "paused"):
                    try:
                        step_val = self.run_state(run_id).get("step")
                    except CommandError:
                        step_val = None
                if isinstance(step_val, int):
                    last_step = step_val
                    if step_val >= goal:
                        result = dict(entry)
                        result["step"] = step_val
                        return result
                if state == "failed":
                    raise HostedFinetuneError(
                        self._failure_message(run_id, f"Run {run_id} failed at step {last_step}: {entry.get('error')}")
                    )
                if state == "exited":
                    raise HostedFinetuneError(
                        self._failure_message(
                            run_id,
                            f"Run {run_id} exited at step {last_step} before reaching target step {goal}.",
                        )
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HostedFinetuneError(
                    f"Timed out waiting for {run_id} to reach step {goal} (last step={last_step})."
                )
            self.pace(min(poll_s, remaining))

    def wait_for_completion(
        self,
        run_ids: Sequence[str],
        *,
        timeout: float = 3600.0,
        poll_s: float = 1.0,
    ) -> dict[str, dict[str, Any]]:
        """Wait until every run in ``run_ids`` exits cleanly with exit code 0."""
        targets = [str(rid) for rid in run_ids]
        deadline = time.monotonic() + timeout
        while True:
            runs = self.list_runs()
            pending: list[str] = []
            for rid in targets:
                entry = runs.get(rid)
                if entry is None:
                    pending.append(rid)
                    continue
                state = str(entry.get("state") or "")
                if state == "failed":
                    raise HostedFinetuneError(
                        self._failure_message(rid, f"Run {rid} failed: {entry.get('error')}")
                    )
                if state == "exited":
                    exit_code = entry.get("exit_code")
                    if exit_code not in (0, None):
                        raise HostedFinetuneError(
                            self._failure_message(rid, f"Run {rid} exited with non-zero code {exit_code}.")
                        )
                    continue
                pending.append(rid)
            if not pending:
                return {rid: runs[rid] for rid in targets}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                summary = {rid: (runs.get(rid) or {}).get("state") for rid in pending}
                raise HostedFinetuneError(f"Timed out waiting for runs to finish: {summary}")
            self.pace(min(poll_s, remaining))

    def run_finetune_and_fork(
        self,
        *,
        script: str = DEFAULT_FINETUNE_SCRIPT,
        parent_id: str = DEFAULT_PARENT_ID,
        fork_id: str = DEFAULT_FORK_ID,
        data_dir: str | Path | None = None,
        steps: int = DEFAULT_STEPS,
        sample_every: int = DEFAULT_SAMPLE_EVERY,
        fork_step: int = DEFAULT_FORK_STEP,
        fork_from_kept: bool = True,
        fork_lr: float = DEFAULT_FORK_LR,
        fork_params: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        accept_license: bool = False,
        extra_args: Sequence[str] = (),
        wait_complete: bool = True,
        timeout: float = 3600.0,
        poll_s: float = 1.0,
    ) -> dict[str, Any]:
        """Start parent fine-tune, fork at ``fork_step``, wait for completion, and query catalog."""
        parent = self.start_finetune(
            script=script,
            run_id=parent_id,
            data_dir=data_dir,
            steps=steps,
            sample_every=sample_every,
            accept_license=accept_license,
            extra_args=extra_args,
        )
        parent_actual_id = str(parent.get("id") or parent_id)
        reached = self.wait_for_step(parent_actual_id, fork_step, timeout=timeout, poll_s=poll_s)
        effective_params = {"lr": float(fork_lr)} if fork_params is None else fork_params
        fork = self.fork_finetune(
            parent_actual_id,
            fork_id=fork_id,
            step=fork_step if fork_from_kept else None,
            params=effective_params,
        )
        fork_actual_id = str(fork.get("id") or fork_id)
        if wait_complete:
            final_runs = self.wait_for_completion(
                (parent_actual_id, fork_actual_id),
                timeout=timeout,
                poll_s=poll_s,
            )
        else:
            self.wait_for_state(fork_actual_id, ("running", "paused", "exited"), timeout=min(timeout, 300.0), poll_s=poll_s)
            final_runs = self.list_runs()

        catalog = self.catalog_list(kind="run", limit=500)
        entries = catalog.get("entries") or []
        catalog_ids = sorted(str(item["id"]) for item in entries if isinstance(item, dict) and "id" in item)
        catalog_set = set(catalog_ids)
        expected = [f"run:{rid}/{view}" for rid in (parent_actual_id, fork_actual_id) for view in REQUIRED_RUN_VIEWS]
        missing = [cid for cid in expected if cid not in catalog_set]
        return {
            "parent_id": parent_actual_id,
            "fork_id": fork_actual_id,
            "fork_trigger_step": reached.get("step"),
            "fork_from_kept": bool(fork_from_kept),
            "runs": final_runs,
            "catalog_entries": entries,
            "catalog_ids": catalog_ids,
            "missing_catalog_ids": missing,
        }


def inspect_run_checkpoints(runs_dir: str | Path, run_ids: Sequence[str]) -> dict[str, Any]:
    """Summarize checkpoint files, byte sizes, and budget warnings under ``<workspace>/runs``."""
    base = Path(runs_dir)
    report: dict[str, Any] = {}
    for run_id in run_ids:
        folder = base / run_id
        kept_files: list[dict[str, Any]] = []
        root_files: list[dict[str, Any]] = []
        kept_dir = folder / "kept"
        if kept_dir.is_dir():
            for path in sorted(kept_dir.iterdir()):
                if not path.is_file():
                    continue
                match = _CHECKPOINT_RE.match(path.name)
                if match:
                    kept_files.append({
                        "name": path.name,
                        "step": int(match.group(2)),
                        "bytes": path.stat().st_size,
                    })
        kept_files.sort(key=lambda item: item["step"])
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if not path.is_file():
                    continue
                match = _CHECKPOINT_RE.match(path.name)
                if match:
                    root_files.append({
                        "name": path.name,
                        "kind": match.group(1),
                        "step": int(match.group(2)),
                        "bytes": path.stat().st_size,
                    })
        root_files.sort(key=lambda item: (item["kind"], item["step"]))
        log_path = folder / "output.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        budget_warnings = [line for line in log_text.splitlines() if "keeps no checkpoint" in line]
        kept_steps = [item["step"] for item in kept_files]
        report[run_id] = {
            "kept_count": len(kept_files),
            "kept_min_step": min(kept_steps) if kept_steps else None,
            "kept_max_step": max(kept_steps) if kept_steps else None,
            "kept_bytes_min": min((item["bytes"] for item in kept_files), default=None),
            "kept_bytes_max": max((item["bytes"] for item in kept_files), default=None),
            "kept_files": kept_files,
            "root_checkpoints": root_files,
            "budget_warnings": budget_warnings,
        }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and fork a hosted SD 1.5 LoRA fine-tune through Caliper App.")
    parser.add_argument("--api-file", type=Path, required=True, help="Path to Caliper App's api.json.")
    parser.add_argument("--mcp", type=Path, default=None, help="Optional caliper-mcp binary (uses HTTP API if omitted).")
    parser.add_argument("--script", default=DEFAULT_FINETUNE_SCRIPT, help="Workspace-relative script path.")
    parser.add_argument("--parent-id", default=DEFAULT_PARENT_ID)
    parser.add_argument("--fork-id", default=DEFAULT_FORK_ID)
    parser.add_argument("--data", "--noaa-dir", type=Path, default=None,
                        help="Local NOAA JPEG directory for offline use (default: automatic download).")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--sample-every", type=int, default=DEFAULT_SAMPLE_EVERY)
    parser.add_argument("--fork-step", type=int, default=DEFAULT_FORK_STEP)
    parser.add_argument("--fork-lr", type=float, default=DEFAULT_FORK_LR)
    parser.add_argument("--fork-mode", choices=("kept", "live"), default="kept")
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--runs-dir", type=Path, default=None, help="Optional <workspace>/runs dir for checkpoint stats.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save the summary JSON.")
    args = parser.parse_args(argv)

    from .noaa import NoaaDownloadError, resolve_noaa_dir

    try:
        photo_dir = resolve_noaa_dir(args.data, data_dir=args.api_file.parent)
    except NoaaDownloadError as exc:
        parser.exit(1, f"error: {exc}\n")
    wait_for_api_file(args.api_file)
    client: ApiClient | McpClient
    if args.mcp is not None:
        client = McpClient(args.mcp, args.api_file)
    else:
        client = ApiClient(args.api_file)

    with client:
        controller = HostedFinetuneController(client)
        summary = controller.run_finetune_and_fork(
            script=args.script,
            parent_id=args.parent_id,
            fork_id=args.fork_id,
            data_dir=photo_dir.resolve(),
            steps=args.steps,
            sample_every=args.sample_every,
            fork_step=args.fork_step,
            fork_from_kept=(args.fork_mode == "kept"),
            fork_lr=args.fork_lr,
            accept_license=args.accept_license,
            timeout=args.timeout,
        )
    if args.runs_dir is not None:
        summary["checkpoints"] = inspect_run_checkpoints(args.runs_dir, (summary["parent_id"], summary["fork_id"]))
    text = json.dumps(summary, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
