"""Lossless Caliper Python stream capture for the Caliper Web replay format.

Caliper has no public ``.calrec`` writer. This adapter saves the binary frames
from its public stream, as the existing Web replay expects. Tensor snapshots
come from ``caliper.show``. Only the stream handshake and validation use the
existing private wire codec.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import os
import tempfile
import time

import numpy as np


@contextmanager
def _environment(values):
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _maps(values):
    if not values:
        raise ValueError("At least one activation map is required")
    result = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name or "##" in name:
            raise ValueError("Each activation map needs a valid Caliper view name")
        array = np.ascontiguousarray(value, dtype=np.float32)
        if array.ndim != 2 or not all(array.shape) or not np.isfinite(array).all():
            raise ValueError(f"{name}: expected a finite, nonempty spatial map")
        result[name] = array
    return result


class CaliperRecorder:
    """Record each map once per evaluation through a local Caliper stream.

    Use this recorder in a dedicated process. It owns the process's Caliper
    routes and closes them on exit. No window or graphics backend is required.
    ``record_step`` waits for every received snapshot before it returns.
    """

    def __init__(self, output: Path, *, ranges: dict | None = None):
        self.output = Path(output)
        self.ranges = ranges or {}
        self.steps = 0
        self.names = None
        self.summary = None
        self._file = None
        self._socket = None
        self._connection = None
        self._server = None
        self._temporary = None
        self._env = None

    def __enter__(self):
        import caliper
        from caliper import _wire as wire
        from websockets.sync.client import connect

        self._caliper = caliper
        self._wire = wire
        self.output.parent.mkdir(parents=True, exist_ok=True)
        if self.output.exists():
            raise FileExistsError(self.output)
        scratch = self.output.parent / "scratch"
        scratch.mkdir(exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(prefix="caliper-", dir=scratch)
        self._env = _environment({
            "CALIPER_SESSION": "0",
            "CALIPER_NETIO": "0",
            "CALIPER_DATA_DIR": self._temporary.name,
        })
        self._env.__enter__()
        try:
            caliper.close()
            self._server = caliper.serve(control=False)
            self._connection = connect(self._server.stream_url, max_size=None,
                                       compression=None, ping_interval=None,
                                       close_timeout=1, proxy=None)
            self._socket = self._connection.__enter__()
            self._socket.send(wire.encode(wire.Hello(
                "viewer", [wire.CAP_TIMELINES],
                {"name": "caliper-diffusion", "version": "0.1.0"},
            )))
            self._file = self.output.open("xb")
            self._receive_until(lambda message: isinstance(message, wire.Views)
                                and message.session is not None, record=True)
            return self
        except BaseException:
            self.close(validate=False)
            raise

    def _receive_until(self, predicate, *, record=False, timeout=10.0):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Caliper stream did not deliver the required frame")
            raw = self._socket.recv(timeout=remaining)
            if not isinstance(raw, bytes):
                raise ValueError("Caliper sent a nonbinary stream frame")
            message = self._wire.decode(raw)
            if isinstance(message, self._wire.Error):
                raise RuntimeError(f"Caliper stream error: {message.code}: {message.message}")
            if record and isinstance(message, (self._wire.Welcome, self._wire.Views)):
                self._file.write(raw)
            if predicate(message):
                return raw, message

    def _register(self, maps):
        import torch

        self.names = tuple(maps)
        for name, value in maps.items():
            self._caliper.show(torch.from_numpy(value), name=name, rate=0)
        self._receive_until(
            lambda message: isinstance(message, self._wire.Views)
            and {entry["name"] for entry in message.views if entry.get("sources")}
            >= set(self.names), record=True,
        )
        for sub, name in enumerate(self.names, 1):
            self._socket.send(self._wire.encode(self._wire.Subscribe(
                sub, name, request_id=sub, max_rate=240,
            )))
            _, reply = self._receive_until(
                lambda message: isinstance(message, self._wire.ViewReply)
                and message.request_id == sub,
            )
            if reply.error:
                raise RuntimeError(f"Caliper refused {name}: {reply.error}")

    def record_step(self, values: dict[str, np.ndarray], *, step: int | None = None):
        """Publish finite float32 maps and verify their received values."""
        import torch

        if self._file is None:
            raise RuntimeError("Use CaliperRecorder as a context manager")
        maps = _maps(values)
        label = self.steps + 1 if step is None else step
        if not isinstance(label, int) or label != self.steps + 1:
            raise ValueError("Recording steps must be consecutive and start at 1")
        if self.names is None:
            self._register(maps)
        if set(maps) != set(self.names):
            raise ValueError("Every step must contain the same activation maps")
        self._caliper.step(label)
        pending = set(self.names)
        deadline = time.monotonic() + 5.0
        while pending:
            for name in self.names:
                if name not in pending:
                    continue
                lo, hi = self.ranges.get(name, (None, None))
                taken = self._caliper.show(torch.from_numpy(maps[name]), name=name,
                                           cmap="viridis", vmin=lo, vmax=hi, rate=0)
                if taken:
                    pending.remove(name)
            if self._caliper.flush(timeout=2.0):
                raise TimeoutError("Caliper did not flush every activation map")
            if pending:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Caliper did not accept views: {sorted(pending)}")
                time.sleep(0.02)
        received = set()
        while len(received) < len(self.names):
            raw, message = self._receive_until(
                lambda message: isinstance(message, self._wire.Snapshot),
            )
            if message.view not in maps or message.view in received:
                raise ValueError("Caliper sent an unexpected or duplicate snapshot")
            if message.stamp is None or int(message.stamp.array()[0]) != label:
                raise ValueError(f"Caliper snapshot has an incorrect step: {message.view}")
            np.testing.assert_array_equal(message.data.array(), maps[message.view])
            self._file.write(raw)
            received.add(message.view)
        self._file.flush()
        self.steps = label

    def close(self, *, validate=True):
        """Flush and close the stream, then validate the saved frame sequence."""
        if self._connection is not None:
            self._connection.__exit__(None, None, None)
            self._connection = None
            self._socket = None
        if self._server is not None:
            self._caliper.flush()
            self._caliper.close()
            self._server.close()
            self._server = None
        if self._file is not None:
            self._file.close()
            self._file = None
        if self._env is not None:
            self._env.__exit__(None, None, None)
            self._env = None
        if self._temporary is not None:
            scratch = Path(self._temporary.name).parent
            self._temporary.cleanup()
            self._temporary = None
            try:
                scratch.rmdir()
            except OSError:
                pass
        if validate and self.steps:
            self.summary = inspect_recording(self.output)
            if self.summary["steps"] != list(range(1, self.steps + 1)):
                raise ValueError("The Caliper recording has incomplete steps")
            if self.summary["snapshots"] != self.steps * len(self.names):
                raise ValueError("The Caliper recording has missing snapshots")
        return self.summary

    def __exit__(self, exc_type, exc, traceback):
        self.close(validate=exc_type is None)


def inspect_recording(path: Path) -> dict:
    """Decode each frame and check each view's consecutive step labels."""
    from caliper import _wire as wire

    data = Path(path).read_bytes()
    position = 0
    frames = 0
    snapshots = {}
    views = []
    protocol_versions = set()
    while position < len(data):
        if len(data) - position < wire.HEADER_BYTES:
            raise ValueError("Truncated Caliper frame header")
        # Caliper's header is <IHHHHIIHH: major at byte 4, minor at 6,
        # and frame length at 12. Use the codec's declared header layout.
        header = wire.HEADER.unpack_from(data, position)
        major, minor, length = header[1], header[2], header[5]
        if length < wire.HEADER_BYTES or position + length > len(data):
            raise ValueError("Invalid Caliper frame length")
        message = wire.decode(data[position:position + length])
        protocol_versions.add((major, minor))
        position += length
        frames += 1
        if isinstance(message, wire.Views):
            views = [entry["name"] for entry in message.views]
        if isinstance(message, wire.Snapshot):
            if message.stamp is None or not np.isfinite(message.data.array()).all():
                raise ValueError("A Caliper snapshot lacks valid data or a step label")
            snapshots.setdefault(message.view, []).append(int(message.stamp.array()[0]))
    if not snapshots or set(views) != set(snapshots):
        raise ValueError("The recording has incomplete Caliper views")
    expected = list(range(1, len(next(iter(snapshots.values()))) + 1))
    if any(steps != expected for steps in snapshots.values()):
        raise ValueError("The recording has inconsistent Caliper step labels")
    versions = [f"{major}.{minor}" for major, minor in sorted(protocol_versions)]
    version_label = versions[0] if len(versions) == 1 else str(wire.MAJOR)
    return {"bytes": len(data), "frames": frames, "views": views,
            "steps": expected, "snapshots": sum(map(len, snapshots.values())),
            "snapshots_per_view": {name: len(steps) for name, steps in snapshots.items()},
            "format": f"Caliper Wire Protocol {version_label} frames",
            "protocol_versions": versions, "sender": "Caliper Python"}


def write_recording(maps: dict[str, np.ndarray], output: Path) -> dict:
    """Record maps with shape ``(steps, height, width)`` through Caliper."""
    if not maps:
        raise ValueError("At least one activation map is required")
    arrays = {name: np.asarray(value, dtype=np.float32) for name, value in maps.items()}
    count = len(next(iter(arrays.values())))
    if count < 1 or any(value.ndim != 3 or len(value) != count for value in arrays.values()):
        raise ValueError("Activation maps must share a nonempty step dimension")
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Activation maps must contain finite values")
    ranges = {name: (float(value.min()), float(value.max())) for name, value in arrays.items()}
    with CaliperRecorder(output, ranges=ranges) as recorder:
        for index in range(count):
            recorder.record_step({name: value[index] for name, value in arrays.items()})
    return recorder.summary
