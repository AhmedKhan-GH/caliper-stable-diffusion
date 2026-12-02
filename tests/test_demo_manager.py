"""Offline unit tests for Demo Manager cache, license, receipt, and CLI handling."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys

import pytest

from caliper_diffusion import attribution, capture, finetune

_ENV_KEYS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_XET_CACHE",
    "MPLCONFIGDIR",
    "TMPDIR",
    "CALIPER_DATA_DIR",
    "CALIPER_ACCEPT_MODEL_LICENSE",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
)


class _TtyInput(io.StringIO):
    def isatty(self) -> bool:
        return True


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _create_cached_model(hub_cache: Path) -> Path:
    index = (
        hub_cache
        / f"models--{capture.MODEL.replace('/', '--')}"
        / "snapshots"
        / capture.MODEL_REVISION
        / "model_index.json"
    )
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text("{}\n")
    return index


def test_configure_environment_respects_explicit_hf_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    demo_dir = tmp_path / "demo"
    (demo_dir / "repo").mkdir(parents=True)
    (demo_dir / "demo.json").write_text("{}\n")
    monkeypatch.setattr(capture, "PACKAGE_ROOT", demo_dir / "repo")

    custom_hf = tmp_path / "custom-hf"
    monkeypatch.setenv("HF_HOME", str(custom_hf))
    monkeypatch.setenv("HF_TOKEN", "should-be-cleared")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "should-also-be-cleared")

    capture.configure_environment(tmp_path / "work")

    assert os.environ["HF_HOME"] == str(custom_hf)
    assert os.environ["HF_HUB_CACHE"] == str(custom_hf / "hub")
    assert os.environ["HF_XET_CACHE"] == str(custom_hf / "xet")
    assert (custom_hf / "hub").is_dir()
    assert (custom_hf / "xet").is_dir()
    assert "HF_TOKEN" not in os.environ
    assert "HUGGING_FACE_HUB_TOKEN" not in os.environ
    assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert os.environ["DO_NOT_TRACK"] == "1"
    assert os.environ["CALIPER_NETIO"] == "0"
    assert os.environ["CALIPER_TEST_NO_WINDOW"] == "1"


def test_configure_environment_detects_demo_manager_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    demo_dir = tmp_path / "demo"
    (demo_dir / "repo").mkdir(parents=True)
    (demo_dir / "demo.json").write_text("{}\n")
    monkeypatch.setattr(capture, "PACKAGE_ROOT", demo_dir / "repo")

    capture.configure_environment(tmp_path / "work")

    expected_hf = demo_dir / "models" / "hf"
    assert os.environ["HF_HOME"] == str(expected_hf)
    assert os.environ["HF_HUB_CACHE"] == str(expected_hf / "hub")
    assert os.environ["HF_XET_CACHE"] == str(expected_hf / "xet")
    assert expected_hf.is_dir()


def test_configure_environment_falls_back_to_root_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    standalone_repo = tmp_path / "standalone" / "repo"
    standalone_repo.mkdir(parents=True)
    monkeypatch.setattr(capture, "PACKAGE_ROOT", standalone_repo)

    work = tmp_path / "work"
    capture.configure_environment(work)

    expected_hf = work / ".cache/huggingface"
    assert os.environ["HF_HOME"] == str(expected_hf)
    assert os.environ["HF_HUB_CACHE"] == str(expected_hf / "hub")
    assert os.environ["HF_XET_CACHE"] == str(expected_hf / "xet")
    assert expected_hf.is_dir()


def test_is_model_cached_checks_pinned_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))

    assert capture.is_model_cached() is False
    assert capture.is_model_cached(hub) is False

    _create_cached_model(hub)

    assert capture.is_model_cached() is True
    assert capture.is_model_cached(hub) is True


def test_ensure_model_license_skips_prompt_when_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env(monkeypatch)
    hub = tmp_path / "hub"
    _create_cached_model(hub)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    capture.ensure_model_license(accept_license=False, hub_cache=hub)
    assert capsys.readouterr().err == ""


def test_ensure_model_license_rejects_uncached_non_tty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    hub = tmp_path / "hub"
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    with pytest.raises(RuntimeError, match="CreativeML OpenRAIL-M"):
        capture.ensure_model_license(accept_license=False, hub_cache=hub)


def test_ensure_model_license_accepts_flag_and_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env(monkeypatch)
    hub = tmp_path / "hub"
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    capture.ensure_model_license(accept_license=True, hub_cache=hub)
    assert "CreativeML OpenRAIL-M" in capsys.readouterr().err

    monkeypatch.setenv("CALIPER_ACCEPT_MODEL_LICENSE", "1")
    capture.ensure_model_license(accept_license=False, hub_cache=hub)
    assert "CreativeML OpenRAIL-M" in capsys.readouterr().err


def test_ensure_model_license_tty_prompt_accept_and_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env(monkeypatch)
    hub = tmp_path / "hub"

    monkeypatch.setattr(sys, "stdin", _TtyInput("y\n"))
    capture.ensure_model_license(accept_license=False, hub_cache=hub)
    prompt = capsys.readouterr().err
    assert capture.MODEL_LICENSE in prompt
    assert capture.MODEL_LICENSE_URL in prompt

    monkeypatch.setattr(sys, "stdin", _TtyInput("n\n"))
    with pytest.raises(RuntimeError, match="CreativeML OpenRAIL-M"):
        capture.ensure_model_license(accept_license=False, hub_cache=hub)


def test_ensure_model_license_honors_demo_receipt_via_package_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env(monkeypatch)
    demo_dir = tmp_path / "demo"
    (demo_dir / "repo").mkdir(parents=True)
    (demo_dir / "demo.json").write_text(
        json.dumps({"id": "stable-diffusion", "accepted_licenses": ["Apache-2.0", capture.MODEL_LICENSE]})
    )
    hub = demo_dir / "models" / "hf" / "hub"
    monkeypatch.setattr(capture, "PACKAGE_ROOT", demo_dir / "repo")
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))

    # Non-TTY succeeds without --accept-license.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    capture.ensure_model_license(accept_license=False)
    err = capsys.readouterr().err
    assert "Downloading" in err
    assert capture.MODEL_LICENSE in err

    # TTY does not prompt twice (would fail if it read "n\n").
    monkeypatch.setattr(sys, "stdin", _TtyInput("n\n"))
    capture.ensure_model_license(accept_license=False)
    err = capsys.readouterr().err
    assert "Accept " not in err
    assert "Downloading" in err


def test_ensure_model_license_honors_demo_receipt_via_hub_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env(monkeypatch)
    standalone_repo = tmp_path / "standalone" / "repo"
    standalone_repo.mkdir(parents=True)
    monkeypatch.setattr(capture, "PACKAGE_ROOT", standalone_repo)

    demo_dir = tmp_path / "demo"
    demo_dir.mkdir(parents=True)
    (demo_dir / "demo.json").write_text(
        json.dumps({"id": "stable-diffusion", "accepted_licenses": [capture.MODEL_LICENSE]})
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    # Explicit hub_cache under <demo>/models/hf/hub.
    hub = demo_dir / "models" / "hf" / "hub"
    capture.ensure_model_license(accept_license=False, hub_cache=hub)
    assert "Downloading" in capsys.readouterr().err

    # Explicit hub_cache at <demo>/models/hf.
    capture.ensure_model_license(accept_license=False, hub_cache=demo_dir / "models" / "hf")
    assert "Downloading" in capsys.readouterr().err

    # Via HF_HUB_CACHE environment variable when hub_cache is omitted.
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    capture.ensure_model_license(accept_license=False)
    assert "Downloading" in capsys.readouterr().err


def test_ensure_model_license_rejects_unaccepted_or_malformed_demo_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    demo_dir = tmp_path / "demo"
    (demo_dir / "repo").mkdir(parents=True)
    receipt = demo_dir / "demo.json"
    hub = demo_dir / "models" / "hf" / "hub"
    monkeypatch.setattr(capture, "PACKAGE_ROOT", demo_dir / "repo")
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    receipt.write_text(json.dumps({"id": "stable-diffusion", "accepted_licenses": ["Apache-2.0"]}))
    with pytest.raises(RuntimeError, match="CreativeML OpenRAIL-M"):
        capture.ensure_model_license(accept_license=False)

    receipt.write_text("{not valid json")
    with pytest.raises(RuntimeError, match="CreativeML OpenRAIL-M"):
        capture.ensure_model_license(accept_license=False)

    # Rejects receipt belonging to another demo ID.
    receipt.write_text(json.dumps({"id": "circuit-trace", "accepted_licenses": [capture.MODEL_LICENSE]}))
    with pytest.raises(RuntimeError, match="CreativeML OpenRAIL-M"):
        capture.ensure_model_license(accept_license=False)

    # Ignores demo.json above a non-Demo-Manager cache path and resolves relative cache paths.
    standalone_repo = tmp_path / "standalone" / "repo"
    standalone_repo.mkdir(parents=True)
    monkeypatch.setattr(capture, "PACKAGE_ROOT", standalone_repo)
    untrusted_root = tmp_path / "shared"
    (untrusted_root / "custom" / "cache").mkdir(parents=True)
    (untrusted_root / "demo.json").write_text(
        json.dumps({"id": "stable-diffusion", "accepted_licenses": [capture.MODEL_LICENSE]})
    )
    with pytest.raises(RuntimeError, match="CreativeML OpenRAIL-M"):
        capture.ensure_model_license(accept_license=False, hub_cache=untrusted_root / "custom" / "cache")

    valid_demo = tmp_path / "rel-demo"
    (valid_demo / "models" / "hf" / "hub").mkdir(parents=True)
    (valid_demo / "demo.json").write_text(
        json.dumps({"id": "stable-diffusion", "accepted_licenses": [capture.MODEL_LICENSE]})
    )
    monkeypatch.chdir(valid_demo / "models" / "hf")
    capture.ensure_model_license(accept_license=False, hub_cache=Path("hub"))


def test_mark_demo_models_downloaded_updates_demo_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    demo_dir = tmp_path / "demo"
    (demo_dir / "repo").mkdir(parents=True)
    receipt = demo_dir / "demo.json"
    receipt.write_text(json.dumps({"id": "stable-diffusion", "models_downloaded": False, "accepted_licenses": []}))
    hub = demo_dir / "models" / "hf" / "hub"

    monkeypatch.setattr(capture, "PACKAGE_ROOT", demo_dir / "repo")
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))

    capture.mark_demo_models_downloaded()
    assert json.loads(receipt.read_text())["models_downloaded"] is False

    _create_cached_model(hub)
    capture.mark_demo_models_downloaded()
    capture.mark_demo_models_downloaded()

    updated = json.loads(receipt.read_text())
    assert updated["models_downloaded"] is True
    assert updated["accepted_licenses"] == [capture.MODEL_LICENSE]
    assert not (demo_dir / "demo.json.tmp").exists()


def test_mark_demo_models_downloaded_finds_receipt_via_hf_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    standalone_repo = tmp_path / "standalone" / "repo"
    standalone_repo.mkdir(parents=True)
    demo_dir = tmp_path / "demo"
    demo_dir.mkdir(parents=True)
    receipt = demo_dir / "demo.json"
    receipt.write_text(json.dumps({"id": "stable-diffusion", "models_downloaded": False, "accepted_licenses": []}))
    hub = demo_dir / "models" / "hf" / "hub"
    _create_cached_model(hub)

    monkeypatch.setattr(capture, "PACKAGE_ROOT", standalone_repo)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))

    capture.mark_demo_models_downloaded()
    updated = json.loads(receipt.read_text())
    assert updated["models_downloaded"] is True
    assert updated["accepted_licenses"] == [capture.MODEL_LICENSE]


def test_finetune_checks_training_data_before_model_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env(monkeypatch)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    missing_data = tmp_path / "missing-noaa"
    monkeypatch.setenv("CALIPER_RUN_DIR", str(run_dir))
    monkeypatch.setattr(finetune, "ROOT", tmp_path)

    def unexpected_license(*args, **kwargs):
        pytest.fail("Model license check ran before training data check")

    monkeypatch.setattr(finetune, "ensure_model_license", unexpected_license)
    with pytest.raises(FileNotFoundError, match="noaa-photos.json"):
        finetune.main(["--data", str(missing_data), "--steps", "1"])


def test_capture_main_forwards_output_and_accept_license(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "capture-out"
    calls: list[tuple[Path, bool]] = []

    def fake_run(root: Path, *, accept_license: bool = False) -> dict:
        calls.append((root, accept_license))
        return {}

    monkeypatch.setattr(capture, "run", fake_run)
    capture.main(["--output", str(out), "--accept-license"])

    assert out.is_dir()
    assert calls == [(out.resolve(), True)]


def test_attribution_main_forwards_output_and_accept_license(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "attr-out"
    calls: list[tuple[Path, Path | None, bool]] = []

    def fake_run(root: Path, *, output: Path | None = None, accept_license: bool = False) -> dict:
        calls.append((root, output, accept_license))
        return {"evaluations": 51}

    monkeypatch.setattr(attribution, "run", fake_run)
    attribution.main(["--output", str(out), "--accept-license"])

    assert calls == [(Path.cwd(), out, True)]
    assert json.loads(capsys.readouterr().out) == {"evaluations": 51}
