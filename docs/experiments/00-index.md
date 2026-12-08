# 実験インデックス（`v5-metal` ブランチ）

01〜19 は v4.1 時代の記録で、`main`（RTX 5060 Ti）と `metal-local`（Apple Silicon）ブランチにある。
このブランチは upstream v5（2cb61fb）からの派生で、番号は続きから振る。

| # | ファイル | 内容 | 状態 |
|---|---|---|---|
| 20 | [20-v5-mac.md](20-v5-mac.md) | **v5-Small を M3 Pro で**: upstream v5 に metal-local の最適化（codec 3 点、fp16、DiT compile、bucket 化 attention）を移植、条件エンコードの二重実行と同期 190 → 11 回の削減を追加。**GPU 単独で short 970 ms（v4.1 最良 962 ms と同速）、long は 16 step で +16%（音声秒あたり +5%）**。読み CER（カナ）v5 1.02% / v4.1 1.36%。duck sizing 無効 + ロード時 prewarm で初めての文の再コンパイル（〜30 s）を解消し、Gradio（Mac 既定 fp16 / sway 12）と HTTP サーバー（Voice / Style キャプション、タグ対応）に組み込み | 速度・読み・聴感・組み込みは完了、mini は未着手 |
