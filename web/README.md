# Yomogi ブラウザデモ

通常版と ModernBERT 版をブラウザ内の Web Worker で実行します。
WebAssembly SIMD、WebAssembly 例外処理、DecompressionStream、Web Crypto、Intl.Segmenter が必要です。
Relaxed SIMD の積和命令に対応するブラウザでは、高速版を自動で選択します。
ローカルでは localhost または 127.0.0.1 を使ってください。

## 手元で試す

Emscripten SDK 4.0.23 と Python 3.12 以降を使用します。
[モデルリポジトリ](https://huggingface.co/prj-beatrice/yomogi-models) はモデル本体とライセンスを含めて取得します。
リポジトリのルートで以下を実行してください。

```sh
source /path/to/emsdk/emsdk_env.sh
uv run --no-project --python 3.12 python web/build.py /path/to/yomogi-models
uv run --no-project python -m http.server 47831 --bind 127.0.0.1 --directory build/site
```

[デモを開く](http://127.0.0.1:47831/)。ビルド済みならサーバーの起動だけで利用できます。
静的配信に必要なファイルはライセンスを含めて `build/site/` に揃います。
モデルは選んだものだけを同じ配信元から取得します。デモの入力上限は500文字です。

## 更新時の確認

- C++ の AVX2 向けコードを Emscripten で Wasm SIMD に変換します。実行端末に AVX2 は不要です。
  積和演算を変更するときは、`cpp/kernels/simd.h` の `dpbusd` に渡す符号なしの値が 0〜127 に収まることを確認してください。
- モデルのサイズと SHA-256 は Python 版の定義を使います。
- 両モデルで例文や自由入力の全文読みと区間ごとの読み・発音を Python 版の `read(..., detailed=True)` と照合します。
  区間の表記は正規化後の文字列です。浮動小数点演算の丸めにより環境間で結果が異なる場合があります。

## GitHub Pages

初回は `prj-beatrice/yomogi` の Settings → Pages で Source に GitHub Actions を選びます。
`github-pages` 環境のデプロイ元は `wasm-demo` ブランチに限定します。
以降、このブランチに push すると、両モデルを取得・検証して `build/site/` を公開します。
