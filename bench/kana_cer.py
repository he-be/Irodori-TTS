#!/usr/bin/env python3
"""Reading (katakana) CER from the transcripts asr_cer.py already wrote.

Character CER on kanji/kana text mostly counts ASR orthography (キラキラ vs きらきら,
お上 vs 女将); here reference and hypothesis are both turned into their katakana reading
with fugashi + unidic-lite, so only a different *reading* counts. Digits have no reading
in unidic, so sentences listed in --skip (numbers, which the ASR writes as digits) are left out.

  <asr-venv>/bin/python -I bench/kana_cer.py --sentences bench/eval_sentences.json \
      outputs/eval/cer_v5_fp32_40.json outputs/eval/cer_v41_fp32_40.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import unicodedata
from pathlib import Path

import fugashi
import jiwer

TAGS = re.compile(r"\[[^\]]*\]|<[^>]*>")
KEEP = re.compile(r"[^゠-ヿA-Za-z0-9]")
TAGGER = fugashi.Tagger()


def reading(s: str) -> str:
    s = unicodedata.normalize("NFKC", TAGS.sub("", s))
    kana = "".join((w.feature.kana or w.surface) for w in TAGGER(s))
    # Hiragana left over (unknown words) -> katakana, then drop punctuation and long marks.
    kana = "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in kana)
    return KEEP.sub("", kana).replace("ー", "").replace("・", "").upper()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--skip", default="2,4,5,6")
    ap.add_argument("--show-errors", action="store_true")
    ap.add_argument("results", nargs="+")
    args = ap.parse_args()
    sentences = json.loads(Path(args.sentences).read_text())
    skip = {int(x) for x in args.skip.split(",") if x}
    refs = {i: reading(s) for i, s in enumerate(sentences)}
    for path in args.results:
        rows = [r for r in json.loads(Path(path).read_text())["rows"] if r["idx"] not in skip]
        cers = []
        for r in rows:
            hyp = reading(r["hyp"])
            c = jiwer.cer(refs[r["idx"]], hyp)
            cers.append(c)
            if args.show_errors and c > 0:
                print(f"  {r['wav']} {c:.3f} ref={refs[r['idx']]} hyp={hyp}")
        perfect = sum(c == 0 for c in cers)
        print(
            f"{Path(path).stem}: kana_cer mean {statistics.mean(cers):.4f} "
            f"median {statistics.median(cers):.4f} perfect {perfect}/{len(cers)}"
        )


if __name__ == "__main__":
    main()
