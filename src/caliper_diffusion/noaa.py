"""Download and verify the public-domain NOAA photos from Wikimedia Commons."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Mapping
from http.client import HTTPException
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API_URL = "https://commons.wikimedia.org/w/api.php"
REPOSITORY_URL = "https://github.com/AhmedKhan-GH/caliper-stable-diffusion"
try:
    VERSION = version("caliper-diffusion")
except PackageNotFoundError:
    VERSION = "0.1.0"
USER_AGENT = f"caliper-stable-diffusion-demo/{VERSION} ({REPOSITORY_URL})"
ATTEMPTS = 3
PAUSE_SECONDS = 0.5


class NoaaDownloadError(RuntimeError):
    """The NOAA photo cache could not be completed."""


def load_photos() -> list[dict]:
    """Read the source manifest or its packaged copy."""
    manifest = Path(__file__).resolve().parents[2] / "finetune/noaa-photos.json"
    if not manifest.is_file():
        manifest = Path(__file__).with_name("noaa-photos.json")
    return json.loads(manifest.read_text(encoding="utf-8"))


def resolve_noaa_dir(
    explicit: Path | None = None,
    *,
    data_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Use an explicit photo folder or populate the shared photo cache."""
    if explicit is not None:
        return Path(explicit).expanduser()
    environ = os.environ if env is None else env
    override = (environ.get("CALIPER_SD_NOAA_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    data_root = data_dir or (environ.get("CALIPER_DATA_DIR") or "").strip()
    cache = (
        Path(data_root).expanduser() / "noaa-photos"
        if data_root
        else Path.home() / "Library/Caches/caliper-stable-diffusion/noaa-photos"
    )
    return download_photos(cache)


def _integrity(info: dict) -> tuple[str, int]:
    sha1, size = info["sha1"], info["size"]
    if not isinstance(sha1, str) or not re.fullmatch(r"[0-9a-fA-F]{1,40}", sha1):
        raise ValueError("Invalid SHA-1 metadata")
    if type(size) is not int or size <= 0:
        raise ValueError("Invalid size metadata")
    # Imageinfo can omit leading zeroes from the hexadecimal SHA-1.
    return sha1.lower().zfill(40), size


def _image_info(title: str) -> dict:
    query = urlencode({
        "action": "query", "format": "json", "prop": "imageinfo",
        "iiprop": "url|sha1|size", "titles": title, "redirects": 1,
    })
    request = Request(f"{API_URL}?{query}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    try:
        page = next(iter(result["query"]["pages"].values()))
        info = page["imageinfo"][0]
        sha1, size = _integrity(info)
        url = info["url"]
        if not isinstance(url, str) or not url.startswith("https://upload.wikimedia.org/"):
            raise ValueError("Invalid original file URL")
    except (KeyError, IndexError, StopIteration, TypeError, AttributeError) as exc:
        raise ValueError("Wikimedia did not return original file metadata") from exc
    return {"title": title, "url": url, "sha1": sha1, "size": size}


def _verified(path: Path, info: dict) -> bool:
    sha1, size = _integrity(info)
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha1").hexdigest() == sha1


def _cached_info(path: Path, title: str) -> dict | None:
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if info["title"] == title and _verified(path, info):
            return info
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _write_text(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=f".{path.name}.", delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(text)
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _download(path: Path, info: dict) -> None:
    request = Request(info["url"], headers={"User-Agent": USER_AGENT})
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False) as file:
        temp = Path(file.name)
        try:
            size = 0
            with urlopen(request, timeout=30) as response:
                while chunk := response.read(64 * 1024):
                    size += len(chunk)
                    if size > info["size"]:
                        raise ValueError("Size mismatch")
                    file.write(chunk)
            file.close()
            if size != info["size"]:
                raise ValueError("Size mismatch")
            if not _verified(temp, info):
                raise ValueError("SHA-1 mismatch")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def download_photos(cache: Path, *, photos: list[dict] | None = None) -> Path:
    """Download each original serially and retain only verified files."""
    photos = load_photos() if photos is None else photos
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    total = 0
    requested = False
    for index, photo in enumerate(photos, 1):
        path = cache / photo["file"]
        info = _cached_info(path, photo["title"])
        status = "cached"
        if info is None:
            if requested:
                time.sleep(PAUSE_SECONDS)
            requested = True
            for attempt in range(ATTEMPTS):
                try:
                    if info is None:
                        info = _image_info(photo["title"])
                    if not _verified(path, info):
                        _download(path, info)
                    _write_text(path.with_suffix(".json"), json.dumps(info) + "\n")
                    break
                except (OSError, HTTPException, ValueError) as exc:
                    if attempt == ATTEMPTS - 1:
                        raise NoaaDownloadError(
                            f"Cannot download or verify {photo['file']} after {ATTEMPTS} attempts: {exc}. "
                            "Check the network connection, or pass --noaa-dir DIR with local photos for offline use."
                        ) from exc
                    time.sleep(2 ** attempt)
            status = "verified"
        total += info["size"]
        print(f"NOAA {index}/{len(photos)}: {photo['file']} {status} ({info['size']:,} bytes)", flush=True)
    credits = "\n\n".join(
        f"{photo['file']}\nCredit: {photo['credit']}\nLicense: {photo['license']}\nSource: {photo['source']}"
        for photo in photos
    )
    _write_text(cache / "CREDITS.txt", credits + "\n")
    print(f"NOAA total: {total:,} bytes ({total / 1_000_000:.1f} MB)", flush=True)
    return cache
