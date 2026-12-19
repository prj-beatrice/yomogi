"""Integration tests with the standard and ModernBERT models."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from yomogi import Analysis, Entry, Segment, Yomogi, _models

BERT = "2.0-bert"
UNKNOWN = "\U000f1002\U000f1001"
MIXED = "ｶﾞｽ代 𠮷\nA〜1\0と¥1,250、1/3本"


@pytest.fixture(scope="module", params=[_models.DEFAULT, BERT])
def model(request):
    engine = Yomogi(request.param)
    assert engine.version == request.param
    return engine


def test_api(model):
    assert model.read("", detailed=True) == Analysis("", "", "", "", ())
    assert model.read("") == ""
    assert model.normalize(MIXED) == "ガス代　𠮷\nＡ～１\0と¥１，２５０、１／３本"


@pytest.mark.parametrize(
    "text",
    [
        "母は学校へ行った。",
        "2026/12/09の12:34:56.08に¥1,250を払う。",
        "¥1,200万3,400/2,500と$1,234.50/2,500.25",
        "12月03日、2 1/2と1/3本と6/8本と10,008個。",
        "1" + ",000" * 40,
        f"{UNKNOWN}{MIXED}{UNKNOWN}１２月０６日{UNKNOWN}",
    ],
)
def test_analysis_consistency(model, text):
    a = model.read(text, detailed=True)
    assert a.text == text
    assert a.normalized_text == model.normalize(text)
    assert a.reading and a.reading == model.read(text)
    assert a.reading == "".join(s.reading for s in a.segments)
    pos = 0
    for s in a.segments:
        assert pos == s.start < s.end
        assert a.normalized_text[s.start : s.end] == s.surface
        if s.replacement is not None:
            assert s.rule and s.replacement
        pos = s.end
    assert pos == len(a.normalized_text)


def test_extra_entries(model):
    entries = [
        Entry("東京", "トーキョー", priority=100),
        Entry("東京大学", "トウダイ", "トーダイ", 100),
        Entry("東京大学", "ダイガク", priority=100),
        Entry("ﾖﾓｷﾞ1", "イチ", priority=100),
        Entry("ヨモギ１", "イチバン", priority=101),
        Entry("1/2", "ハーフ", priority=100),
        Entry("※", "", priority=100),
        Entry(UNKNOWN, "ヒクイ", priority=4.5),
        Entry(UNKNOWN, "キテイ"),
        # Silence must not inherit the score of the suppressed reading ヘ.
        Entry("へ", "エ", priority=20),
        Entry("へ", "", priority=20),
    ]
    engine = Yomogi(model.version, extra_entries=entries)
    entries.clear()
    text = "東京大学ヨモギ1※１／２"
    a = engine.read(text, detailed=True)
    assert a.segments == (
        Segment(0, 4, "東京大学", "トウダイ", "トーダイ", None, None),
        Segment(4, 8, "ヨモギ１", "イチバン", None, None, None),
        Segment(8, 9, "※", "", "", None, None),
        Segment(9, 12, "１／２", "ハーフ", None, None, None),
    )
    assert engine.read(text) == a.reading == "トウダイイチバンハーフ"
    assert a.rewritten_text == a.normalized_text
    assert engine.read(UNKNOWN) == "キテイ"
    assert engine.read("へ") == "エ"
    # Adding rows must not offset numeric rule IDs.
    other = "2026/12/01に¥1,250で1/3本を購入。"
    assert engine.read(other, detailed=True) == model.read(other, detailed=True)


def test_best_path():
    a, b = UNKNOWN
    entries = [
        Entry(a, "ア", priority=5.5),
        Entry(a + b, "エ", priority=5),
        Entry(b, "イ"),
        Entry(b, "ウ"),
    ]
    engine = Yomogi(extra_entries=entries)
    # The shorter prefix wins locally, but each continuation has probability 1/2.
    assert engine.read(a) == "ア"
    assert engine.read(b) == "イ"
    assert engine.read(a + b) == engine.read(a + b, detailed=True).reading == "エ"


def test_entry_embedding():
    # One of the two signs scores above the zero vector for a nonzero projection.
    surface = "ヨモギ"
    entries = [Entry(surface, "ゼロ", priority=100)]
    for i in range(32):
        for value in (-128, 127):
            vector = [0] * 32
            vector[i] = value
            entries.append(Entry(surface, "ベクトル", priority=100, embedding=vector))
    assert Yomogi(extra_entries=entries).read(surface) == "ベクトル"


def test_bert_token_limit():
    bert = Yomogi(BERT)
    before = bert.read("学校へ行く。", detailed=True)
    # Each unknown character here produces four byte tokens, plus BOS and EOS.
    text = "\U000f1001" * 2048
    for detailed in (False, True):
        with pytest.raises(ValueError, match="ModernBERT token limit"):
            bert.read(text, detailed=detailed)
    assert bert.read(before.text, detailed=True) == before


def test_shared_instance(model):
    texts = ["母は学校へ行った。", "1/3本", f"{UNKNOWN}の価格は¥1,230です。" * 10]

    def read(text):
        return model.read(text, detailed=True)

    expected = list(map(read, texts))
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(read, texts * 4)) == expected * 4
