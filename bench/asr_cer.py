#!/usr/bin/env python3
"""Character error rate of generated wavs against their text, with mlx-whisper.

Runs in a separate env with mlx-whisper + jiwer (not the project env):
  <asr-venv>/bin/python -I bench/asr_cer.py --sentences bench/eval_sentences.json \
      --wav-dir outputs/eval/v5_fp32_40 --output results/cer_v5_fp32_40.json

Wav names are `{sentence_index:02d}_s{seed}.wav`. Text is NFKC-normalised, tags
(`[...]`, `<...>`) and punctuation/whitespace are removed on both sides. Character CER
on mixed kanji/kana counts orthographic variants (e.g. 3 vs 三) as errors, so the
absolute value is pessimistic; it is meant for comparing configurations on the same
sentences.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import unicodedata
from pathlib import Path

import jiwer
import mlx_whisper

PUNCT = re.compile(r"[\s、。，．,.!?！？「」『』（）()・…ー\-―~〜:：;；\"'“”‘’]")
TAGS = re.compile(r"\[[^\]]*\]|<[^>]*>")


def norm(s: str) -> str:
    s = TAGS.sub("", s)
    s = unicodedata.normalize("NFKC", s)
    return PUNCT.sub("", s).lower()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    sentences = json.loads(Path(args.sentences).read_text())
    rows = []
    for wav in sorted(Path(args.wav_dir).glob("*.wav")):
        idx = int(wav.stem.split("_")[0])
        hyp = mlx_whisper.transcribe(str(wav), path_or_hf_repo=args.model, language="ja")["text"]
        ref_n, hyp_n = norm(sentences[idx]), norm(hyp)
        cer = jiwer.cer(ref_n, hyp_n) if ref_n else 0.0
        rows.append({"wav": wav.name, "idx": idx, "cer": cer, "hyp": hyp})
        print(f"{wav.name} cer={cer:.3f} {hyp}", flush=True)
    per_sentence = {}
    for r in rows:
        per_sentence.setdefault(r["idx"], []).append(r["cer"])
    summary = {
        "n": len(rows),
        "cer_mean": statistics.mean(r["cer"] for r in rows),
        "cer_median": statistics.median(r["cer"] for r in rows),
        "per_sentence_mean": {k: statistics.mean(v) for k, v in sorted(per_sentence.items())},
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
