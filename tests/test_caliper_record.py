"""CPU stream checks for a real Caliper recording, without a model or window."""

import struct

import numpy as np
import pytest

from caliper_diffusion.caliper_record import inspect_recording, write_recording


def test_caliper_stream_preserves_maps_and_steps(tmp_path):
    pytest.importorskip("caliper")
    maps = {
        "latent": np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8),
        "down0": np.linspace(0, 2, 3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4),
    }
    output = tmp_path / "synthetic.calrec"
    summary = write_recording(maps, output)
    assert summary["steps"] == [1, 2, 3]
    assert summary["snapshots_per_view"] == {"latent": 3, "down0": 3}
    assert summary["snapshots"] == 6
    assert inspect_recording(output) == summary
    assert not (tmp_path / "scratch").exists()
    from caliper import _wire as wire

    data = output.read_bytes()
    position = 0
    actual = {}
    while position < len(data):
        length = struct.unpack_from("<I", data, position + 12)[0]
        message = wire.decode(data[position:position + length])
        position += length
        if isinstance(message, wire.Snapshot):
            step = int(message.stamp.array()[0])
            actual[(message.view, step)] = message.data.array()
    for name, values in maps.items():
        for step, value in enumerate(values, 1):
            np.testing.assert_array_equal(actual[(name, step)], value)


def test_recorder_refuses_invalid_data_before_a_stream(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        write_recording({"latent": np.full((1, 8, 8), np.nan)}, tmp_path / "bad.calrec")
    assert not (tmp_path / "bad.calrec").exists()


def test_inspector_rejects_a_truncated_frame(tmp_path):
    pytest.importorskip("caliper")
    output = tmp_path / "truncated.calrec"
    output.write_bytes(b"short")
    with pytest.raises(ValueError, match="Truncated"):
        inspect_recording(output)
