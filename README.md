# Yomogi

日本語の読みを推定する Python ライブラリです。

## インストール

CPython 3.12 以降に対応しています。x86-64 では AVX2 と FMA が必要です。

```sh
python -m pip install yomogi
```

## 使い方

```python
from yomogi import Yomogi

model = Yomogi()
print(model.read("外国人参政権"))  # ガイコクジンサンセイケン
```

| モデル | 指定方法 | 初回ダウンロード |
| --- | --- | ---: |
| `2.0` (既定) | `Yomogi()` または `Yomogi("2.0")` | 約16 MB |
| `2.0-bert` | `Yomogi("2.0-bert")` | 約56 MB |

### 詳細を取得する

```python
result = model.read("今日は¥1,250を払う。", detailed=True)
print(result.rewritten_text)  # 今日は１２５０円を払う。
for s in result.segments:
    print(s.surface, s.reading, s.pronunciation, s.replacement, s.rule)
```

### 辞書に項目を追加する

```python
from yomogi import Entry, Yomogi

entry = Entry("蓬町", "ヨモギチョウ", pronunciation="ヨモギチョー", priority=20)
model = Yomogi(extra_entries=[entry])
print(model.read("蓬町に住んでいます。"))  # ヨモギチョウニスンデイマス、
```

## ライセンス

- [Yomogi ライブラリ (MIT)](LICENSE)
- [同梱ソフトウェア](third_party/licenses)
- [Yomogi モデル](https://huggingface.co/prj-beatrice/yomogi-models)
