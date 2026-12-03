import hashlib
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from caliper_diffusion import noaa

BODY = b"9"  # Its SHA-1 starts with a zero.
PHOTO = {
    "file": "noaa-00.jpg",
    "title": "File:Reef.jpg",
    "credit": "NOAA Photo Library",
    "license": "Public domain",
    "source": "https://commons.wikimedia.org/wiki/File:Reef.jpg",
}
URL = "https://upload.wikimedia.org/wikipedia/commons/a/ab/Reef.jpg"


@pytest.fixture
def http(monkeypatch):
    calls, sleeps, failures = [], [], []
    info = {"url": URL, "sha1": hashlib.sha1(BODY).hexdigest().lstrip("0"), "size": len(BODY)}

    def open_request(request, *, timeout):
        calls.append(request)
        assert timeout == 30
        assert request.get_header("User-agent") == noaa.USER_AGENT
        assert "@" not in request.get_header("User-agent")
        if failures:
            failure = failures.pop(0)
            if failure is not None:
                raise failure
        if request.full_url.startswith(noaa.API_URL):
            query = parse_qs(urlsplit(request.full_url).query)
            assert query["action"] == ["query"]
            assert query["prop"] == ["imageinfo"]
            assert query["iiprop"] == ["url|sha1|size"]
            assert query["titles"] == [PHOTO["title"]]
            return io.BytesIO(json.dumps({"query": {"pages": {"1": {"imageinfo": [info]}}}}).encode())
        assert request.full_url == URL
        return io.BytesIO(BODY)

    monkeypatch.setattr(noaa, "urlopen", open_request)
    monkeypatch.setattr(noaa.time, "sleep", sleeps.append)
    return calls, sleeps, failures, info


def test_download_success_and_credits(tmp_path, http, capsys):
    photos = [PHOTO, {**PHOTO, "file": "noaa-01.jpg"}]
    assert noaa.download_photos(tmp_path, photos=photos) == tmp_path
    for photo in photos:
        assert (tmp_path / photo["file"]).read_bytes() == BODY
    saved = json.loads((tmp_path / "noaa-00.json").read_text())
    assert saved["sha1"] == hashlib.sha1(BODY).hexdigest()
    credits = (tmp_path / "CREDITS.txt").read_text()
    assert credits.count("Credit: NOAA Photo Library") == 2
    assert credits.count("License: Public domain") == 2
    assert PHOTO["source"] in credits
    assert len(http[0]) == 4
    assert http[1] == [noaa.PAUSE_SECONDS]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert "NOAA total: 2 bytes" in lines[-1]
    assert not list(tmp_path.glob("*.part"))


def test_cache_hit_needs_no_network(tmp_path, http, monkeypatch, capsys):
    noaa.download_photos(tmp_path, photos=[PHOTO])
    capsys.readouterr()
    (tmp_path / "CREDITS.txt").unlink()
    monkeypatch.setattr(noaa, "urlopen", lambda *a, **k: pytest.fail("Cache hit used HTTP"))
    noaa.download_photos(tmp_path, photos=[PHOTO])
    assert "cached" in capsys.readouterr().out
    assert (tmp_path / "CREDITS.txt").is_file()


@pytest.mark.parametrize("damage", ["sha1", "size", "metadata"])
def test_damaged_cache_is_repaired(tmp_path, http, damage):
    noaa.download_photos(tmp_path, photos=[PHOTO])
    if damage == "metadata":
        (tmp_path / "noaa-00.json").write_text("{")
    else:
        (tmp_path / PHOTO["file"]).write_bytes(b"0" if damage == "sha1" else b"")
    http[0].clear()
    noaa.download_photos(tmp_path, photos=[PHOTO])
    assert (tmp_path / PHOTO["file"]).read_bytes() == BODY
    assert len(http[0]) == (1 if damage == "metadata" else 2)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("sha1", "f" * 40, "SHA-1 mismatch"),
    ("size", 2, "Size mismatch"),
    ("size", 0, "Invalid size metadata"),
])
def test_integrity_failure_never_accepts_a_file(tmp_path, http, field, value, message):
    http[3][field] = value
    with pytest.raises(noaa.NoaaDownloadError, match=message):
        noaa.download_photos(tmp_path, photos=[PHOTO])
    assert list(tmp_path.iterdir()) == []
    assert http[1] == [1, 2]


@pytest.mark.parametrize("api_failure", [True, False])
def test_transient_http_error_retries_with_backoff(tmp_path, http, api_failure):
    error = HTTPError(URL, 503, "Service unavailable", {}, None)
    http[2].extend([error] if api_failure else [None, error])
    noaa.download_photos(tmp_path, photos=[PHOTO])
    assert (tmp_path / PHOTO["file"]).read_bytes() == BODY
    assert len(http[0]) == 3
    assert http[1] == [1]


def test_offline_failure_names_offline_option(tmp_path, http):
    http[2].extend([URLError("Network unavailable")] * noaa.ATTEMPTS)
    with pytest.raises(noaa.NoaaDownloadError, match="--noaa-dir DIR.*offline"):
        noaa.download_photos(tmp_path, photos=[PHOTO])
    assert len(http[0]) == 3
    assert list(tmp_path.iterdir()) == []


def test_resolve_directory_priority(tmp_path, monkeypatch):
    caches = []
    monkeypatch.setattr(noaa, "download_photos", lambda path: caches.append(path) or path)
    explicit = tmp_path / "explicit"
    env_dir = tmp_path / "env"
    env = {"CALIPER_SD_NOAA_DIR": str(env_dir), "CALIPER_DATA_DIR": str(tmp_path / "data")}
    assert noaa.resolve_noaa_dir(explicit, env=env) == explicit
    assert noaa.resolve_noaa_dir(env=env) == env_dir
    assert not caches
    del env["CALIPER_SD_NOAA_DIR"]
    assert noaa.resolve_noaa_dir(env=env) == tmp_path / "data/noaa-photos"
    assert noaa.resolve_noaa_dir(data_dir=tmp_path / "demo", env=env) == tmp_path / "demo/noaa-photos"
    assert noaa.resolve_noaa_dir(env={}) == Path.home() / "Library/Caches/caliper-stable-diffusion/noaa-photos"


def test_source_manifest_has_24_photos():
    photos = noaa.load_photos()
    assert len(photos) == 24
    assert len({photo["file"] for photo in photos}) == 24
