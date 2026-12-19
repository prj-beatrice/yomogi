import gzip
import hashlib
import io
import os
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import ANY, Mock
from urllib.error import URLError

import pytest

from yomogi import _models


@pytest.mark.skipif(sys.platform != "linux", reason="Linux cache location")
def test_xdg_cache_home(monkeypatch, tmp_path):
    default = Path.home() / ".cache" / "yomogi"
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert _models._cache() == default
    for value in ("", "relative/cache"):
        monkeypatch.setenv("XDG_CACHE_HOME", value)
        assert _models._cache() == default
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert _models._cache() == tmp_path / "yomogi"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="Requires fork")
def test_download_lock_after_fork():
    with _models._download_locks["test"]:
        pid = os.fork()
        if pid == 0:
            os._exit(int(_models._download_locks["test"].locked()))
        assert os.waitpid(pid, 0)[1] == 0


def package(magic, *parts):
    return magic + b"".join(struct.pack("<Q", len(part)) + part for part in parts)


PAYLOAD = package(b"YOMOGI01", b"assets", b"weights", b"rules")


def metadata(payload):
    return len(payload), hashlib.sha256(payload).hexdigest()


@pytest.fixture
def cache(monkeypatch, tmp_path):
    path = tmp_path / "モデル"
    path.mkdir()
    monkeypatch.setattr(_models, "_cache", lambda: path)
    monkeypatch.setitem(_models._MODELS, "test", metadata(PAYLOAD))
    return path


def test_unknown_model(cache, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="Unknown model"):
        _models.load("../unregistered")
    assert not list(cache.iterdir())


@pytest.mark.parametrize(
    "version, magic, extra",
    [("2.0", b"YOMOGI01", ()), ("2.0-bert", b"YOMOGI02", (b"tokenizer", b"encoder"))],
)
def test_download_once(cache, monkeypatch, version, magic, extra):
    assert version in _models._MODELS
    # Force multiple reads of the compressed stream.
    parts = (b"assets", b"w" * 65536, b"rules", *extra)
    payload = package(magic, *parts)
    monkeypatch.setitem(_models._MODELS, version, metadata(payload))
    download = Mock(return_value=io.BytesIO(gzip.compress(payload, compresslevel=0)))
    monkeypatch.setattr("urllib.request.urlopen", download)
    start = Barrier(4, timeout=10)

    def load(_):
        start.wait()
        return _models.load(version)

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(load, range(4))) == [parts] * 4
    assert _models.load(version) == parts
    download.assert_called_once_with(
        f"https://huggingface.co/prj-beatrice/yomogi-models/resolve/main/{version}/model.yomogi.gz",
        timeout=ANY,
    )
    assert (cache / f"{version}.yomogi").read_bytes() == payload


@pytest.mark.parametrize(
    "data, error",
    [
        (b"unknown!", "Unsupported"),
        (PAYLOAD[:-1], "Incomplete"),
        (PAYLOAD[:8] + struct.pack("<Q", 2**64 - 1), "section size"),
        (PAYLOAD + b"!", "model size"),
        (PAYLOAD[:-1] + b"!", "SHA-256"),
    ],
    ids=["format", "truncated", "section-size", "trailing-data", "checksum"],
)
def test_corrupt_cache(cache, monkeypatch, data, error):
    monkeypatch.setattr("urllib.request.urlopen", Mock(side_effect=AssertionError))
    (cache / "test.yomogi").write_bytes(data)
    with pytest.raises(ValueError, match=error):
        _models.load("test")


@pytest.mark.parametrize(
    "stream, error, message",
    [
        (gzip.compress(PAYLOAD)[:-1], ValueError, "Incomplete model download"),
        (gzip.compress(PAYLOAD) + b"extra", ValueError, "Unexpected data"),
        (gzip.compress(PAYLOAD + b"extra"), ValueError, "Unexpected data"),
        (gzip.compress(PAYLOAD[:-1] + b"!"), ValueError, "SHA-256"),
        (b"not gzip", zlib.error, None),
        (URLError("unreachable"), URLError, "unreachable"),
    ],
    ids=["truncated", "trailing-data", "oversize", "checksum", "not-gzip", "network"],
)
def test_failed_download(cache, monkeypatch, stream, error, message):
    response = io.BytesIO(stream) if isinstance(stream, bytes) else stream
    monkeypatch.setattr("urllib.request.urlopen", Mock(side_effect=[response]))
    with pytest.raises(error, match=message):
        _models.load("test")
    assert not list(cache.iterdir())
