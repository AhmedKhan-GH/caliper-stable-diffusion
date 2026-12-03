import json
import os
import subprocess
from pathlib import Path

import pytest

from caliper_diffusion import demo, export_finetune, finetune, hosted_finetune, noaa


class StopBeforeLaunch(Exception):
    pass


@pytest.fixture
def fake_caliper(tmp_path):
    binary = tmp_path / "caliper"
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    return binary


def test_demo_downloads_into_its_data_directory(tmp_path, monkeypatch, fake_caliper):
    monkeypatch.delenv("CALIPER_SD_NOAA_DIR", raising=False)
    caches = []

    def download(cache):
        caches.append(cache)
        cache.mkdir(parents=True)
        (cache / "noaa-00.jpg").write_bytes(b"photo")
        return cache

    def launch(**kwargs):
        assert caches == [tmp_path / "out/.demo-work/data/noaa-photos"]
        raise StopBeforeLaunch

    monkeypatch.setattr(noaa, "download_photos", download)
    monkeypatch.setattr(demo, "_start_live_producer", launch)
    with pytest.raises(StopBeforeLaunch):
        demo.run_demo(output_dir=tmp_path / "out", caliper_bin=fake_caliper, no_video=True)


def test_demo_explicit_photos_skip_download(tmp_path, monkeypatch):
    monkeypatch.setattr(noaa, "download_photos", lambda *a: pytest.fail("Explicit directory used HTTP"))
    (tmp_path / "photo.jpg").write_bytes(b"photo")
    assert demo._resolve_noaa_dir(tmp_path, data_dir=tmp_path / "data") == tmp_path


@pytest.mark.parametrize("mode", ["synthetic", "replay"])
def test_demo_without_training_needs_no_photos(tmp_path, monkeypatch, fake_caliper, mode):
    monkeypatch.setattr(demo, "_resolve_noaa_dir", lambda *a, **k: pytest.fail("Unexpected photo download"))
    monkeypatch.setattr(demo, "load_recorded_run", lambda *a: {"last_step": 200})

    def launch(**kwargs):
        raise StopBeforeLaunch

    monkeypatch.setattr(demo, "_start_live_producer", launch)
    with pytest.raises(StopBeforeLaunch):
        demo.run_demo(
            output_dir=tmp_path / "out", caliper_bin=fake_caliper, no_video=True,
            synthetic=mode == "synthetic",
            finetune_replay_dir=tmp_path / "replay" if mode == "replay" else None,
        )


def test_demo_offline_error_precedes_launch(tmp_path, monkeypatch, fake_caliper, capsys):
    def offline(*args, **kwargs):
        raise noaa.NoaaDownloadError("Network unavailable. Pass --noaa-dir DIR for offline use.")

    monkeypatch.setattr(demo, "resolve_noaa_dir", offline)
    monkeypatch.setattr(demo, "_start_live_producer", lambda **k: pytest.fail("Demo launched without photos"))
    assert demo.main(["--output-dir", str(tmp_path / "out"), "--caliper-bin", str(fake_caliper)]) == 1
    assert "--noaa-dir" in capsys.readouterr().err


@pytest.mark.parametrize("flag", [None, "--data", "--noaa-dir"])
def test_training_resolves_photos_before_model_load(tmp_path, monkeypatch, flag):
    resolved = []
    monkeypatch.setattr(finetune, "resolve_data_dir", lambda path: resolved.append(path) or tmp_path)
    monkeypatch.setattr(finetune, "configure_environment", lambda *a: None)
    monkeypatch.setenv("CALIPER_RUN_DIR", str(tmp_path))

    def load_images(path):
        assert path == tmp_path
        raise StopBeforeLaunch

    monkeypatch.setattr(finetune, "load_images", load_images)
    with pytest.raises(StopBeforeLaunch):
        finetune.main([flag, str(tmp_path)] if flag else [])
    assert resolved == [tmp_path if flag else None]


@pytest.mark.parametrize("flag", [None, "--data", "--noaa-dir"])
def test_hosted_launcher_resolves_photos_before_api_connection(tmp_path, monkeypatch, flag):
    calls = []
    monkeypatch.setattr(noaa, "resolve_noaa_dir", lambda path, **kwargs: calls.append((path, kwargs)) or tmp_path)

    def wait_for_api(path):
        assert calls == [(tmp_path if flag else None, {"data_dir": tmp_path / "data"})]
        raise StopBeforeLaunch

    monkeypatch.setattr(hosted_finetune, "wait_for_api_file", wait_for_api)
    args = ["--api-file", str(tmp_path / "data/api.json")]
    if flag:
        args.extend([flag, str(tmp_path)])
    with pytest.raises(StopBeforeLaunch):
        hosted_finetune.main(args)


@pytest.mark.parametrize("explicit", [False, True])
def test_export_uses_resolved_photos(tmp_path, monkeypatch, explicit):
    calls, sprites = [], []
    photo_dir = tmp_path / "photos"
    monkeypatch.setattr(export_finetune, "resolve_noaa_dir", lambda path: calls.append(path) or photo_dir)
    monkeypatch.setattr(export_finetune, "read_run", lambda path: {
        "start": 1, "step": [1], "sample_step": [1], "lr": [1e-4], "groups": [],
    })
    monkeypatch.setattr(export_finetune, "load_photos", lambda: [{
        "file": "noaa-00.jpg", "title": "Reef", "credit": "NOAA", "license": "Public domain", "source": "Commons",
    }])
    monkeypatch.setattr(export_finetune, "sprite", lambda files, *args: sprites.append(files) or {"count": 1})
    args = [str(tmp_path / "runs"), str(tmp_path / "out")]
    if explicit:
        args.extend(["--noaa-dir", str(photo_dir)])
    export_finetune.main(args)
    assert calls == [photo_dir if explicit else None]
    assert sprites[-1] == [photo_dir / "noaa-00.jpg"]


@pytest.mark.parametrize("sample_every", [[], ["25"]])
def test_shell_launcher_forwards_offline_option(tmp_path, sample_every):
    stub = tmp_path / "python"
    log = tmp_path / "args.jsonl"
    stub.write_text(
        f"#!{os.sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['NOAA_TEST_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    stub.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "finetune/run.sh"
    subprocess.run(
        ["zsh", str(script), str(tmp_path / "out"), "200", "100", "1e-3", *sample_every,
         "--noaa-dir", str(tmp_path / "local photos")],
        env={**os.environ, "PYTHON": str(stub), "NOAA_TEST_LOG": str(log)}, check=True,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 2
    for call in calls:
        assert call[-2:] == ["--noaa-dir", str(tmp_path / "local photos")]
        assert call[call.index("--sample-every") + 1] == (sample_every[0] if sample_every else "50")
