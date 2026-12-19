"""Download and cache verified, uncompressed Yomogi models."""

import hashlib
import os
import struct
import sys
from collections import defaultdict
from pathlib import Path
from threading import Lock

DEFAULT = "2.0"
_download_locks = defaultdict(Lock)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_download_locks.clear)

_BASE_URL = "https://huggingface.co/prj-beatrice/yomogi-models/resolve/main"

# Uncompressed byte count and SHA-256.
_MODELS: dict[str, tuple[int, str]] = {
    "2.0": (
        23227660,
        "6ba143f9aa7343d8b68abf8a7bf02c37d27f2a879607e0bef455c9984ed5c229",
    ),
    "2.0-bert": (
        75119974,
        "b1f79baae76cff0c44771be4bcc39af3247569e1f7bfbe4b89c33a65c33c3012",
    ),
}


def _cache() -> Path:
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "yomogi" / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "yomogi"
    root = Path(os.environ.get("XDG_CACHE_HOME", ""))
    if not root.is_absolute():
        root = Path.home() / ".cache"
    return root / "yomogi"


def _read(path: Path, size: int, sha256: str) -> tuple[bytes, ...]:
    digest = hashlib.sha256()
    with path.open("rb") as f:

        def read(n: int) -> bytes:
            if n > size - f.tell():
                raise ValueError("Invalid model section size")
            data = f.read(n)
            if len(data) != n:
                raise ValueError("Incomplete Yomogi model")
            digest.update(data)
            return data

        count = {b"YOMOGI01": 3, b"YOMOGI02": 5}.get(read(8))
        if count is None:
            raise ValueError("Unsupported Yomogi model format")
        sections = []
        for _ in range(count):
            (length,) = struct.unpack("<Q", read(8))
            sections.append(read(length))
        if f.tell() != size or f.read(1):
            raise ValueError("Unexpected Yomogi model size")
    if digest.hexdigest() != sha256:
        raise ValueError("Yomogi model SHA-256 mismatch")
    return tuple(sections)


def _download(path: Path, url: str, size: int, sha256: str) -> tuple[bytes, ...]:
    import zlib
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        decoder = zlib.decompressobj(wbits=31)  # gzip
        remaining = size
        with urlopen(url, timeout=60) as response, tmp.open("wb") as f:
            while chunk := response.read(65536):
                block = decoder.decompress(chunk, remaining + 1)
                remaining -= len(block)
                if remaining < 0 or decoder.unused_data:
                    raise ValueError("Unexpected data in model download")
                f.write(block)
            if not decoder.eof or remaining:
                raise ValueError("Incomplete model download")
        sections = _read(tmp, size, sha256)
        tmp.replace(path)
        return sections


def load(version: str) -> tuple[bytes, ...]:
    if version not in _MODELS:
        raise ValueError(
            f"Unknown model version {version!r}. Available versions: {', '.join(_MODELS)}"
        )
    size, sha256 = _MODELS[version]
    path = _cache() / f"{version}.yomogi"
    if not path.exists():
        with _download_locks[version]:
            if not path.exists():
                url = f"{_BASE_URL}/{version}/model.yomogi.gz"
                return _download(path, url, size, sha256)
    return _read(path, size, sha256)
