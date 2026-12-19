"""Check Python and native bindings without model files."""

import struct
from unittest.mock import Mock

import pytest

from yomogi import Entry, Segment, Yomogi, _models, _native


def test_details(monkeypatch):
    engine = Mock()
    engine.read.return_value = (
        "１／３は※",
        "サンブンノイチハ",
        [
            (0, 3, "サンブンノイチ", None, "３分の１", "fraction"),
            (3, 4, "ハ", "ワ", None, None),
            (4, 5, "", "", None, None),
        ],
    )
    monkeypatch.setattr(_models, "load", lambda version: ())
    monkeypatch.setattr(_native, "load", lambda sections, extra_entries: engine)
    model = Yomogi()
    assert model.version == "2.0"
    a = model.read("1/3は※", detailed=True)
    assert a.text == "1/3は※" and a.normalized_text == "１／３は※"
    assert a.rewritten_text == "３分の１は※" and a.reading == "サンブンノイチハ"
    assert a.segments[0] == Segment(
        0, 3, "１／３", "サンブンノイチ", None, "３分の１", "fraction"
    )
    assert [s.pronunciation for s in a.segments] == [None, "ワ", ""]


@pytest.mark.parametrize(
    "entry, field",
    [
        (Entry("", "ア"), "surface"),
        (Entry("※", "", "ア"), "pronunciation"),
        (Entry("語", "ゴ", priority=float("nan")), "priority"),
        (Entry("語", "ゴ", priority=1e100), "priority"),
        (Entry("語", "ゴ", embedding=[0] * 31), "embedding"),
        (Entry("語", "ゴ", embedding=[128] * 32), "embedding"),
        (Entry("語", "ゴ", embedding=[-129] * 32), "embedding"),
        (Entry("語", "ゴ", embedding=[0.5] * 32), "embedding"),
    ],
)
def test_invalid_entry(monkeypatch, entry, field):
    monkeypatch.setattr(_models, "load", lambda version: ())
    with pytest.raises(ValueError, match=field):
        Yomogi(extra_entries=[entry])


def test_native_reader_rejects_incomplete_package():
    # Exercise the native dictionary hash table on every wheel, even without a model.
    partial = struct.pack("<5I", 1, ord("が"), 2, ord("か"), 0x3099)
    with pytest.raises(RuntimeError, match="Yomogi:|requires AVX2"):
        _native.load((partial, b"", b""), ())
