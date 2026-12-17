# 20. Irodori-TTS v5-Small を M3 Pro で動かす（metal-local の最適化を移植）

状態: **GPU 単独で v4.1 の現行最良と short 同速、読み正解は同等以上。Gradio と HTTP サーバーに組み込み済み**（2026-12-08）。
聴感は v5 が明らかに上（ユーザー試聴）。long の step 数、ANE、mini 2 台は未着手。
凡例: **実測** / **導出** / **未確認**（12 節以降と同じ）。

## 1. 背景と方針

upstream（Aratako/Irodori-TTS）が 2026-12-07 に v5-Small を公開した（`2cb61fb Release Irodori-TTS v5 Small`）。
upstream 側は 120 ファイル・+40k / −18k 行の書き直しで、`main` は v5 専用になった（v4.1 以前は別リポジトリ扱い）。
metal-local（v4.1 ベース、12〜19 節）の差分 3651 行を当てるのは無理なので、**upstream v5 をそのまま別 worktree に置き、
metal-local の最適化を効く順に 1 つずつ移植して測る**。変更は `irodori_tts/mac_opt.py`（新規）に集め、upstream のファイルへの
手当ては 8 ファイル +136 / −15 行に抑えた（次の upstream 更新に追従しやすくするため。サーバーは別ファイル `tts_server.py`）。

- worktree: `~/dev/Irodori-TTS-v5`、ブランチ `v5-metal`（`upstream/main` 2cb61fb から）
- 比較相手: 同じ M3 Pro の metal-local（v4.1-Small）GPU 単独の最良構成（fp16、sway 12、compile、ConvT GEMM、bucket 化 attention 等。
  long は auto-step で 16 step）。ANE 併用（14 節、short 1023 ms）より GPU 単独の方が速くなっていた（下の表で 962 ms）。

## 2. 環境と導入

M3 Pro（18 GB、macOS 15.8.3）、Python 3.12.11、torch 2.10.0、transformers 5.12.1（uv、`--extra cpu`。macOS は PyPI の MPS 入り wheel）。

```bash
git remote add upstream https://github.com/Aratako/Irodori-TTS.git && git fetch upstream
git worktree add ../Irodori-TTS-v5 -b v5-metal upstream/main
cd ../Irodori-TTS-v5
# v5 は sentencepiece<0.2 固定。0.1.99 は arm64/py3.12 の wheel が無くソースビルドになり、
# 新しい CMake（3.5 未満互換の削除）で落ちるので互換ポリシーを指定する
CMAKE_POLICY_VERSION_MINIMUM=3.5 uv sync --extra cpu
```

重み `Aratako/Irodori-TTS-v5-Small` は `model.safetensors` 4.5 GB（fp32）。`~/.local/bin/hf` は venv が消えていて壊れていたので
`huggingface_hub.snapshot_download` で取得した。

## 3. v5 の構造（推論コストの観点、実測: checkpoint の `config_json` とパラメータ集計）

| 部品 | パラメータ | 実行回数 |
|---|---:|---|
| text backbone（ModernBERT-ja-310m 微調整、25 層） | 315 M | request ごと（transcript、tag 用の untagged 版） |
| caption backbone（ModernBERT、別重み） | 315 M | request ごと（Voice / Style キャプション） |
| speaker encoder / prefix encoder（各 8 層） | 60 M + 60 M | request ごと |
| **DiT（dim 1280、12 層、heads 20、mlp 2.875）** | **12 × 33 M ≈ 400 M** | **毎 step × CFG 分岐数** |
| duration predictor | 26 M | request ごと |

- **毎 step 回る DiT は v4.1-Small と同寸**（model_dim 1280 / 12 層）。1.19B の増分のほとんどは request に 1 回しか走らない ModernBERT 2 本。
  なので step あたりの速度は v4.1 並みが期待でき、実際そうなった（5 節）。
- codec は v4.1 と同じ Semantic-DACVAE-Japanese-32dim。codec 側の最適化は無改造で移植できる。
- CFG は independent が既定で、**その step で有効な分岐だけ**を batch に詰める（upstream の実装）。ref あり・タグなしは
  cond + text-drop + speaker-drop の 3、Style キャプションとタグがあると最大 5。`cfg_min_t` 0.5 / voice・style・tag は 0.7 未満で外れる。
- 既定は 40 step linear、fp32。upstream は **MPS の bf16 を拒否**し（`devices.py`）、fp16 は選択肢に無い。

## 4. 素の v5（実測、`bench/bench_v5.py`、fp32、warmup 2 / repeats 5）

| 入力 | 音声長 | wall | RTF | sample_rf | decode |
|---|---:|---:|---:|---:|---:|
| short | 6.44 s | 3692 ms | 0.573 | 2816 | 786 |
| medium | 11.56 s | 6483 | 0.561 | 4933 | 1415 |
| long | 31.68 s | 19679 | 0.621 | 15495 | 3846 |
| caption_noref | 6.32 s | 3369 | 0.533 | 2498 | 780 |
| v5_tags（Style キャプション + 自由記述タグ + `<slow>`） | 7.24 s | 5424 | 0.749 | 4304 | 918 |

v4.1 の素の MPS（fp32 40 step、12 節）は short 3653 ms で、**同じ文の wall はほぼ同じ**。v5 は同じ文を短く読む（short 6.44 vs 7.20 s）ので RTF は少し悪く見える。
以下、v4.1 との比較は**同じ文の wall**で行う（RTF は音声長が違うので参考）。

入力・参照音声・seed は metal-local の `bench_runtime.py` と同じ（参照 `~/dev/Irodori-TTS/outputs/sample.wav`、seed 1234）。
watermark（SilentCipher）は metal-local と揃えて wall から外した（04 節 2。v5 では短文 2 秒かかる）。`v5_tags` は v5 だけの入力:
`[calm, matter-of-fact]こんにちは、私はAIです。<slow>これは音声合成のテストです。</slow>` + Style「穏やかに、ゆっくりと話す」。

## 5. 移植の積み上げ（実測、sway 12 step、warmup 2 / repeats 3）

| 段 | short | long | 備考 |
|---|---:|---:|---|
| fp32 sway 12（無改造、`v5_fp32_sway12`） | 1890 | 9765 | decode 792 ms が重い |
| + codec: weight_norm fold / ConvT GEMM / decoder compile（`l1`） | 1491 | 7241 | decode 792 → 253 ms |
| + fp16（`l2`） | 1460 | 7063 | M3 Pro は fp32 と fp16 で GEMM が同速（12 節）。compile 前提の下準備 |
| + QKV/gate 融合（`l3`） | 1484 | 7864 | 誤差内。M6 向けの改善（19 節）で M3 Pro では効かない |
| + DiT compile（`velocity` を dynamic=True、`l4`） | 1204 | 6134 | sample_rf short 967 → 746 |
| + decode fp16 autocast + bucket 化 attention（S ≥ 256） | 1238* | 4548* | long の sample_rf 4495 → 3261、decode 1369 → 1032 |
| + 条件エンコードの再利用（`c1`） | 1188* | 4507* | 出力はビット一致 |
| + 同期削減（`c3`、6 節） | 1088* | 4365* | decode 217 → 186（末尾判定のベクトル化） |

\* 印は **repeat ごとに 5 秒休ませた**測定（6-2 の理由で、途中まで v5 側だけこの測り方だった）。最終比較は 7 節で測り直した。

使わなかったもの:
- **encode_conditions の compile**: inductor の MPS codegen が speaker の patch 化で落ちる（`_print_PythonMod not implemented for MetalExprPrinter`）。
- **ModernBERT backbone 2 本だけの compile**（`c4_bert`）: short 1088 → 1110 ms、効果なし。出力も SNR 22〜35 dB 動くので撤去。

## 6. v5 で新たに見つけたこと

### 6-1. 条件エンコードの二重実行

`_predicted_target_length` が `duration_from_batch` で全条件（ModernBERT ×2〜3 回 + speaker encoder）をエンコードし、
`generate_latents` が**同じ条件をもう一度エンコード**する。続き生成（continuation）が無ければ 2 つの batch は等しいテンソル（別オブジェクト）。
hot で 1 回 32 ms（text 10 / caption 9 / speaker 14 ms、実測）。`encode_conditions` に 1 件だけのメモを付け、全テンソルの `torch.equal` で
一致を確かめて 2 回目を返す（`IRODORI_OPT_REUSE_COND`、metal-local 02 節の reuse_conditions と同じ考え）。出力ビット一致、−30〜50 ms。

### 6-2. GPU が休んだ直後の同期コスト

repeat ごとに 5 秒休ませると、short の predict_duration が hot の 56 ms から **250 ms** に伸びる。部品ごとの実測（`probe_cold.py`）:

| | hot | 5 秒休み直後 |
|---|---:|---:|
| encode_text | 10.1 ms | 109.2 ms |
| caption | 10.5 | 151.3 |
| speaker | 13.8 | 137.2 |
| duration_from_batch | 40.6 | 248.2 |
| 64×64 matmul 1 個 | 0.6 | 9.2 |

休み直後は**同期 1 回が約 10 ms**に膨らみ、200 ms ほどで回復する（直後の sample_rf は休みの有無で差が無い）。Python から見える同期を数えると（`probe_sync.py`、
`Tensor.__bool__ / item / tolist` 等をフック）、1 request で **190 回**:

| 場所 | 回数 | 対処 |
|---|---:|---|
| `audio_io.find_flattening_point`（末尾トリム、フレームごとの Python ループ） | 161 | MPS では全窓の std/mean を一括で計算し同期 1 回（metal-local の fast_sampler と同じ）。CPU ループと 12 ケースで一致を確認 |
| transformers `masking_utils._ignore_bidirectional_mask_sdpa`（`padding_mask.all()`） | 12 | MPS では常にマスクを作る（`IRODORI_OPT_NO_MASK_SYNC`）。この長さでは masked SDPA の差は測れない |
| `duration_units`（タグ 7 種ごとの `int(depth.max())`） | 7 | 7 種の最大値を stack して `tolist()` 1 回。出力同一 |
| その他（rf の mask.any 4 回など） | 10 | 残した |

対処後 **11 回**。末尾判定は decode 段にあるので hot でも decode 217 → 186 ms。休み直後の predict_duration は 250 → 165 ms までしか縮まず、
残りは同期でなく小さいカーネル列そのものが低クロックで遅いためと見られる（ModernBERT を compile してもカーネル数削減は効かなかった、5 節）。

`NO_MASK_SYNC` で caption 側の SDPA が「マスク無し」から「全 True のマスク」に変わるため、Style キャプション付きの `v5_tags` だけ出力が動く
（SNR 20.5 dB / LSD 0.11 dB、尺は同一）。fp16 12 step で丸め差が増幅されるいつもの種類の差。

### 6-3. ベンチの測り方の食い違い（訂正）

metal-local の `bench_runtime.py` の `--cooldown` は**入力ごとに 1 回**眠るだけで、計測 3 回の中央値は hot。最初の `bench_v5.py` は
**repeat ごとに**眠っていたので、5 節の * の数字は v5 だけ不利だった。`--cooldown-mode input|repeat` を足し（既定 input = metal-local と同じ）、
両方のモデルを両方の測り方で測り直した（7 節）。v4.1 も休み直後は +110 ms 払っている。

## 7. 最終比較（実測、fp16、sway 12、GPU 単独、3 回中央値）

v5 は 10 節の prewarm と auto-step まで入った最終構成（`v5_final3_hot` / `v5_final3_idle`）。long は両方とも auto-step で 16 step。

| | short | medium | long | caption_noref | v5_tags |
|---|---:|---:|---:|---:|---:|
| v4.1 現行最良 hot（`v41_hot_idle.json`） | 962 | 1488 | 4575（28.84 s） | 967 | — |
| **v5 hot** | **970** | 1570 | 5299（31.68 s） | **945** | 1513 |
| v4.1 休み直後（各 request の前に 5 秒） | 1075 | 1595 | 4734 | 1097 | — |
| **v5 休み直後** | 1106 | 1702 | 5439 | 1058 | 1633 |

段の内訳（v5 hot、short）: predict_duration 58 / sample_rf 725 / decode 185 ms。v4.1 は 33 / 741 / 208。

- **short・caption は同速**（970 vs 962、945 vs 967 ms）。medium は +6%、long は +16%。v5 の long は音声が 10% 長いので、
  音声 1 秒あたりでは +5%（RTF 0.167 vs 0.159）。
- v5 の long を 12 step にすると 4161 ms（`v5_final_hot`）で v4.1 より速いが、**12 step で長文が崩れないかは未確認**
  （14 節で v4.1 は 8 step の長文が崩れた）。当面は v4.1 と同じ「20 秒以上は 16 step」（`IRODORI_OPT_AUTO_STEPS`）。
- MPS のドライバ確保量は **8.4 GB**（v4.1 は 5.7 GB）。重みは fp16 で約 2.4 GB。ロードは 11 s + prewarm 34 s（10 節）。
- 途中の版（`v5_final_hot` / `_idle`、prewarm・duck sizing 無効化の前）は short 957 / 1093 ms。duck sizing を切った後のグラフで
  short が +10 ms ほど遅いが、誤差と区別できない。

## 8. 品質

### 8-1. 移植の等価性（実測、`audio_metrics.py`、同じ seed・同じ step 数の素の v5 fp32 と比べて）

| 変更 | short / long / v5_tags |
|---|---|
| QKV/gate 融合 | SNR 164 dB（同一） |
| codec fold + ConvT GEMM | SNR 101 dB（同一） |
| 条件の再利用 | SNR 164 dB（同一） |
| fp16（モデル全体、ModernBERT 含む） | SNR 19.6 / 14.8 / 32.1 dB、LSD 0.22 / 0.26 / 0.09 dB |

fp16 の差は v4.1 の fp16（14 節 3-2、ANE 40 step、short SNR 23.8 dB / LSD 0.16 dB）と同じ程度で、破綻（NaN、無音、尺ずれ）は無い。ModernBERT 2 本も fp16 で溢れない。

### 8-2. 読みの正解率（実測、ASR）

10 文 × seed 3（`bench/eval_sentences.json`: 日常文、難読語、数字、くだけた会話、長文）を同じ参照音声のクローンで生成し、
mlx-whisper（`whisper-large-v3-turbo`、別 venv）で書き起こした（`bench/gen_eval.py`、`bench/asr_cer.py`）。

**文字 CER は使えない**: 4 構成でほとんどの文の値が同一で、差は ASR の表記ゆれ（キラキラ / きらきら、女将 / お上、12% / 1、2%）だった。
そこで参照と書き起こしの両方を fugashi + unidic-lite でカタカナ読みに直して比べた（`bench/kana_cer.py`）。数字は unidic で読みにならず、
ASR が算用数字で書くので、数字を含む 4 文（2, 4, 5, 6）は外した（18 本）。

| 構成 | 読み CER | 完全一致 |
|---|---:|---:|
| v4.1 fp32 40 step | 1.36% | 15/18 |
| v4.1 現行最良（fp16 sway 12 compile） | 1.36% | 15/18 |
| v5 fp32 40 step | **1.02%** | 15/18 |
| v5 fp32 sway 12 | **1.02%** | 15/18 |
| **v5 移植後（fp16 sway 12、全最適化）** | **1.02%** | 15/18 |

- 誤りは全構成とも難読語の文（7: 雰囲気、相殺、遵守、出納、凡例）だけ。**出納（すいとう）は全員外す**（v4.1: しつのう / でのう、v5: すっとう / しゅっとう）。
  凡例（はんれい）は v5 の seed 3 だけ正しく、v4.1 は 0/3。モデルカードの常用漢字読み 93.42 → 95.09% と矛盾しない（18 本では有意差は言えない）。
- **12 step・fp16・全最適化で読みは劣化しない**（v5 の 3 構成が同値）。
- 声の自然さ・話者類似度は数値で判定できない。**聴感は未確認**（音声は `outputs/eval/{v41_best,v5_final}/`、v5 のタグ例は `v5_tags.wav`）。

## 9. 実装（`v5-metal` ブランチ）

`irodori_tts/mac_opt.py` に Mac 専用の切り替えを集めた。すべて `IRODORI_OPT_*`（"0" で無効）、MPS のときだけ効く。既定値は上の最良構成。

| 変数 | 既定 | 中身 | 出所 |
|---|---|---|---|
| `CODEC_FOLD_WN` | 1 | codec の weight_norm を畳む | 04 節 3 |
| `CONVT_GEMM` | 1 | ConvTranspose1d を GEMM + ずらし加算に | 19 節 6-1 |
| `COMPILE_CODEC` | 1 | decoder を compile（dynamic） | 12 節 |
| `DECODE_AUTOCAST` | 1 | decode だけ fp16 autocast（重みは fp32、参照 encode は不変） | 07 / 12 節 |
| `FUSE_QKV` | 1 | wq/wk/wv/gate を 1 GEMM に（M3 Pro では誤差内） | 19 節 6-2 |
| `COMPILE_DIT` | 1 | `model.velocity` を compile（dynamic） | 12 節 |
| `COMPILED_ATTN` | 1 | S ≥ 256 で attention を 64 刻み bucket の static compile に | 19 節 6-2 |
| `REUSE_COND` | 1 | duration 予測の条件エンコードを生成で再利用 | 本節 6-1 |
| `NO_MASK_SYNC` | 1 | ModernBERT のマスク省略判定（同期）をしない | 本節 6-2 |
| `PREWARM` | 1 | ロード時にダミー合成 4 件で compile を済ませる（COMPILE_DIT 時） | 本節 10 |
| `AUTO_STEPS` | 1 | RF の step を最低 12、20 秒以上の出力は 16 に引き上げ（明示的な多い指定は維持） | 14 節 4-1 |
| `WATERMARK` | 0 | SilentCipher の透かしを入れる（0 だとモデル自体を読まない） | 04 節 2 |
| `COMPILE_COND` | 0 | encode_conditions の compile（inductor MPS で失敗） | 本節 5 |

`COMPILE_DIT` のときは `torch.fx.experimental._config.use_duck_shape = False` も設定する（本節 10）。

upstream ファイルへの変更:
- `devices.py`: MPS で `fp16` を許可（選択肢は `["fp32", "fp16"]`、先頭 = UI 既定は upstream どおり fp32）。
- `model.py`: `JointAttention` に融合重み `_wqkvg` と bucket 化 attention への分岐。
- `codec.py`: load 後に `optimize_codec_`、`decode_latent` に autocast。
- `inference_runtime.py`: load 後に `optimize_model_`、生成の前に auto-step、`from_key` の最後に prewarm、watermark の切り替え。
- `watermark.py`: 意図して切った状態（`SilentCipherWatermarker.off()`、警告を出さない）。
- `gradio_app.py`: `build_ui(overrides=...)`。`main()` は MPS なら fp16 / 12 step / sway を初期値にする（`mac_opt.ui_defaults`）。
  `build_ui()` を直接呼ぶテストは upstream の既定のまま。
- `tts_server.py`（新規）: metal-local の HTTP サーバーを v5 に移植（11 節）。
- `audio_io.py`: `find_flattening_point` の MPS 向けベクトル化。
- `duration_units.py`: タグ深さの同期を 7 → 1 回。

テスト（`python -m unittest discover -s tests`、174 件）: 最終状態で 2 件エラー、どちらも **upstream 無改造でも同じく失敗**（stash して確認）。
`test_dataset` の DataLoader worker（macOS）と、`test_end_to_end` の CPU 上の DDP 学習（`torch.distributed.run` 2 プロセスが 120 秒の制限を超える）。
変更はすべて MPS のときだけ効くので、CPU の学習経路は通らない。fp16 を選択肢の先頭にしたとき UI 既定値のテスト 2 件が落ちたので、先頭は fp32 に戻した
（Mac の UI 既定は `main()` の overrides で入れる）。

## 10. 初回リクエストの compile（サーバー化で発覚）

ベンチは同じ文を warmup してから測るので見えていなかったが、サーバーで**初めての長さの文**を送ると 29.7 秒かかった（2 回目から 0.83 秒）。
`TORCH_LOGS=recompiles` で見ると原因は 3 つ:

| 原因 | 症状 | 対処 |
|---|---|---|
| duck sizing: たまたま等しいサイズ（テキスト 3 トークンと CFG batch 3）に等号の guard が付く | 2 件目で再コンパイル 11〜13 s | `use_duck_shape = False`（COMPILE_DIT のとき） |
| batch 1 は常に特殊化される（CFG が外れた後半 step は B=1、前半は B≥2） | 最初の request で 2 グラフ | prewarm |
| S ≥ 256 の bucket 化 attention 分岐（graph break）と、20 フレーム以下の出力 | 初めての 10 秒超の出力で +10 s、「はい。」で +3 s | prewarm に 12 s と 0.5 s の出力を入れる |

prewarm（`mac_opt.prewarm_runtime_`）は参照なしの短文で「自動長 → 12 秒 → 0.5 秒 → 自動長」の 4 件を合成する（34〜36 s）。
参照なしなので CFG は text だけの B=2 と、cfg_min_t 以降の B=1。これで後の request は参照・キャプション・タグの有無（B=3〜5）や長さに関係なく
再コンパイルしない（初めての文 10 本 + 「はい。」で再コンパイル 0 回、実測）。

prewarm 後に残る初回コスト（実測）:
- 初めてのトークン長: +約 85 ms（text encoder の MPS カーネル生成 +23 ms、duration head +60 ms）。predict_duration 55 → 140 ms。
- 初めての参照音声: +0.6 s（codec encode。2 回目からは参照キャッシュ）。
- 初めての attention bucket（64 フレーム刻み、10 秒超の出力）: +0.2 s。
- 一度だけ、初めての文で predict_duration が 760〜930 ms に跳ねた（3 件）。同じ文を逆順に流すと出ず、再現しない。**原因未確認**。

採らなかったもの: **トークン列の長さを 32 刻みに切り上げる**。tokenizer で切り上げると初めての文で predict_duration が −60 ms になるが、
テキストとキャプションのキーが伸びて sample_rf が毎回 +40 ms、出力も動く（SNR 32〜43 dB）。ModernBERT の中だけで切り上げて出力を切り戻す形では
初回コストが減らなかった（初回コストの大半は ModernBERT ではなく duration head 側）。差し引きゼロなので撤去。

## 11. Gradio と HTTP サーバー

### 11-1. Gradio（`gradio_app.py`）

`uv run --no-sync python gradio_app.py` を MPS で起動すると、初期値が Model precision **fp16** / Codec precision fp32 / Sampling steps **12** /
Time schedule **sway** になる（実測: gradio_client の API 情報で確認）。Load model は prewarm 込みで約 45 s、その後の合成は
`[calm, matter-of-fact]今日はいい天気ですね。…` + Style キャプションで 0.84 s（total_to_decode）。

### 11-2. HTTP サーバー（`tts_server.py`）

metal-local の `tts_server.py`（子プロセスにモデルを持ち、`--ttl` 秒で解放）を v5 に移植。違い:
- `voice_caption` / `style_caption` / `cfg_scale_voice` / `cfg_scale_style` / `cfg_scale_tag` を受ける。テキストのタグはそのまま渡る。
- `voice_caption` と参照音声（`ref_audio` / `voice`）の併用は 400。`voice_caption` があるときは既定の声を使わない。
- `no_ref` は v5 に無い（参照が無ければ話者条件なし）。ANE 関係の環境変数は削除。モデル fp16、codec fp32（decode は autocast）。
- 使い方ページ（`GET /`）にタグとキャプションの説明を追加し、処理時間の表を M3 Pro の実測に差し替え。

実測（M3 Pro、`--default-voice sample`、seed 1、3 回中の値）:

| リクエスト | 音声 | wall |
|---|---:|---:|
| コールドスタート（ロード + prewarm + 短文） | 1.4 s | 45.7 s（prewarm 3 件の時点。0.5 s を足した 4 件では +約 2 s、**未計測**） |
| 短文「こんにちは。」 | 1.40 s | 0.35 s |
| 1 文（39 字） | 8.72 s | 1.28 s |
| 長文（140 字、auto-step 16） | 31.68 s | 5.29 s |
| Voice キャプション（参照なし） | 2.24 s | 0.56 s |
| タグ + Style キャプション | 2.96 s | 0.92 s |
| 参照音声アップロード（初めての参照） | 1.36 s | 0.74 s |

**mini（M1 / M6）では未計測**。M1 mini（16-m1-mini.md）はメモリと ANE の前提が違うので、使い方ページの数字はそのまま当てはまらない。
`deploy/` の LaunchDaemon は metal-local のもの（v4.1 用）で、v5 用には未作成。

## 12. 再現

```bash
cd ~/dev/Irodori-TTS-v5
C="--precision fp16 --num-steps 12 --t-schedule-mode sway --warmup 2 --repeats 3 --cooldown 5"
.venv/bin/python bench/bench_v5.py $C --cooldown-mode input  --output docs/experiments/results/v5_final_hot.json
.venv/bin/python bench/bench_v5.py $C --cooldown-mode repeat --output docs/experiments/results/v5_final_idle.json
# 段ごとの切り分けは --env IRODORI_OPT_<NAME>=0 で外す
# 素の v5: 全部外して fp32 40 step
.venv/bin/python bench/bench_v5.py --precision fp32 $(for n in CODEC_FOLD_WN CONVT_GEMM COMPILE_CODEC DECODE_AUTOCAST FUSE_QKV COMPILE_DIT COMPILED_ATTN REUSE_COND NO_MASK_SYNC PREWARM AUTO_STEPS; do echo --env IRODORI_OPT_$n=0; done) --output docs/experiments/results/v5_stock_check.json

# 読み CER（ASR は別 venv: uv venv; uv pip install mlx-whisper jiwer fugashi unidic-lite）
.venv/bin/python bench/gen_eval.py --repo . --precision fp16 --num-steps 12 --t-schedule-mode sway --out-dir outputs/eval/v5_final
~/dev/Irodori-TTS/.venv/bin/python bench/gen_eval.py --repo ~/dev/Irodori-TTS --checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --precision fp16 --num-steps 12 --t-schedule-mode sway --env IRODORI_OPT_ANE=0 --env IRODORI_OPT_COMPILE_DIT=1 \
  --env IRODORI_OPT_COMPILE_CODEC=1 --out-dir outputs/eval/v41_best
$ASR/bin/python -I bench/asr_cer.py --sentences bench/eval_sentences.json --wav-dir outputs/eval/v5_final --output outputs/eval/cer_v5_final.json
$ASR/bin/python -I bench/kana_cer.py --sentences bench/eval_sentences.json outputs/eval/cer_*.json
```

v4.1 の休み直後の測定は使い捨てスクリプト（`bench_runtime.py` の入力定義を読み、各 request の前に 5 秒眠る）で取った（`results/v41_hot_idle.json`）。
同期の計数・休み直後の部品別計測も使い捨て（数値は本文のみ）。

## 13. 未着手・次

1. ~~聴感~~ → ユーザーが `outputs/eval/{v41_best,v5_final}/` を聴き比べ、**v5 は明らかに高品質**と判断（2026-12-08）。
   タグ・スタイルの効きの個別確認は未。
2. long を 12 step にできるか（聴感、14 節と同じ手順）。できれば long は v4.1 より速くなる（4161 vs 4575 ms）。
3. mini（M1 / M6）での実測と LaunchDaemon。M1 はメモリ（8.4 GB 確保）と prewarm の時間が心配。
4. 休み直後の残り +130 ms（ModernBERT と duration head の小カーネル列）、初めてのトークン長の +85 ms。
5. ANE（DiT が同寸なので 13 節の package がほぼ流用できる見込み、**未確認**）。
6. 760〜930 ms の predict_duration の跳ね（10 節、再現せず）。

## 14. 量子化ウェイト（`Aratako/Irodori-TTS-v5-Small-Quantized`、2026-12-07 公開）

torchao 0.16 による量子化。読み込みは v5 本体のコミット（2cb61fb）の `irodori_tts/quantization.py` が対応済み。
公式の動作確認は CUDA だけで、品質は未評価、推奨は bf16。M3 Pro の MPS で試した結果（実測、39 字の 1 文、参照なし、sway 12、3 回でほぼ同じ値）:

| variant | 計算精度 | wall | MPS 確保量 | Whisper の書き起こし |
|---|---|---:|---:|---|
| 量子化なし | fp16 | **0.94 s** | 7.05 GB | 正しい |
| int8-weight-only | fp32 | 1.22 s | **3.89 GB** | 正しい |
| int8-weight-only | fp16 | — | — | duration が NaN で止まる |
| int8-dynamic | fp32 | 19 s | 3.87 GB | 正しい |
| int4-weight-only | fp32 | 4.2 s | 3.76 GB | **壊れている**（「ご視聴ありがとうございました」） |
| float8-weight-only | fp32 | — | — | `Undefined type Float8_e4m3fn`（MPS に fp8 型が無い） |

- Mac で使えるのは int8-weight-only だけ。メモリは約半分になるが、30% 遅い（MPS に int8 の GEMM が無く、毎回 bf16 に戻してから計算する）。
  速度を優先するなら量子化しない。メモリが厳しい M1 mini 向けの候補。
- int4 は CUDA の tinygemm 用の配置で、MPS では計算結果がおかしい。float8-dynamic は float8-weight-only と同じ理由で読み込めないと見込まれる（**未確認**）。
- QKV 融合（`fuse_self_projections_`）は量子化テンソル（torchao のテンソルサブクラス）を `cat` できないので、その場合は融合しない。
- int8 と量子化なしの聴き比べは**未実施**。


## 15. ロード中のスワップ（2026-12-17）

報告: tts_server の重みロード中（約 50 秒）だけスワップする（MBP 18 GB、再起動直後、1 回目 1.15 GB / 3 回目 0.61 GB）。
載せ終わった後と合成中はスワップしない。

### 測り方

`InferenceRuntime.from_key` を tts_server と同じ設定（モデル fp16、コーデック fp32、MPS）で呼び、合成 3 回 + 15 秒待機。
各段階に印を付けて `torch.mps.current/driver_allocated_memory` を記録し、別プロセスで 0.5 秒ごとに vm_stat（swapout、圧縮、wired）、
`memory_pressure -Q` の空き%、プロセスツリーの phys_footprint（`proc_pid_rusage`）を取った。生データは `results/v5_load_memory.json`。

### 原因（実測）

- スワップは毎回 t=14〜19 s、`move_module`（重みを MPS へ）の直後だけ。compile 中・合成中は 0。圧縮メモリが 0.4 → 8.5 GB に膨らむ。
- `move_module` は「fp32 のまま MPS に移す → MPS 上で fp16 にキャスト」の順。これだと **fp32 の写しの一部がモジュールの寿命まで解放されない**。
  v5-Small で MPS current 4.03 GB（fp16 の重みは 2.21 GB）。Python から見える fp32 MPS テンソルは 0 個で、`gc` でも減らない。
  合成モデル（Linear 64 個、fp32 1 GB）でも再現: 移してからキャスト 0.99 GB、`to(mps, fp16)` 一発 0.51 GB、CPU で half → MPS 0.50 GB。
- 空き% が大きく落ちる瞬間は wired が 8 GB 前後に跳ねる瞬間（GPU 実行中）と一致する。待機中は footprint 7.5 GB でも空き 81%。

### 対策

`devices.move_module` で、通常の Parameter は「キャストと転送を 1 回で」行ってから `module.to(device)`（torchao のサブクラスは従来どおり）。

| | 回 | load | swapout | 圧縮の最大 | 空き% 最小 | footprint 最大 / 待機 | MPS current / driver（待機） | 合成 3 回 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 変更前 | 3 | 45-47 s | **826-876 MB** | 8.5 GB | 19-20% | 7.75 / 7.5 GB | 4.60 / 6.52 GB | 2.12 / 1.89 / 1.90 s |
| 変更後 | 2 | 41 s | **0 MB** | 0.2-0.3 GB | 54% | 5.7 / 5.5 GB | 2.82 / 4.61 GB | 2.10 / 1.89 / 1.89 s |

- 出力音声は変更前と**ビット一致**（3 本とも max|diff| = 0）。合成速度は同じ。
- 試して効果が無かったもの: 構築時の乱数初期化の抑止（footprint 差 0.2 GB 以内、swap 0 は同じ）、fuse_qkv 後・prewarm 後の `torch.mps.empty_cache()`（待機時 driver 4.29 → 4.30 GB で差なし。合成の作業領域としてすぐ埋まる）。
- テスト: 170 passed。失敗 2 件（test_dataset の persistent workers、test_end_to_end の学習）は変更前も同じく失敗。
- **未確認**: 再起動直後（ファイルキャッシュが空）での値、対戦サーバーや Chrome と同時に起動したときの値。ピークが約 2 GB 下がり、圧縮の山（8 GB）が消えたので重なりの余地は増えたが、同時起動は測っていない。
