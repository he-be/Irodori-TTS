#!/usr/bin/env python3
"""Generate the CER evaluation set (eval_sentences.json x seeds) with either repo.

Run with the python of the repo given by --repo, so v4.1 (metal-local) and v5 share one
sentence list, reference and seeds:

  ~/dev/Irodori-TTS/.venv/bin/python bench/gen_eval.py --repo ~/dev/Irodori-TTS \
      --checkpoint Aratako/Irodori-TTS-v4.1-Small --precision fp16 --num-steps 12 \
      --t-schedule-mode sway --env IRODORI_OPT_COMPILE_DIT=1 --out-dir outputs/eval/v41_best
  .venv/bin/python bench/gen_eval.py --repo . --precision fp32 --out-dir outputs/eval/v5_fp32_40

Wavs are `{idx:02d}_s{seed}.wav`. The same reference wav is used for every sentence
(voice cloning, no caption), as in bench_runtime.py / bench_v5.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--checkpoint", default="Aratako/Irodori-TTS-v5-Small")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--codec-precision", default="fp32")
    ap.add_argument("--num-steps", type=int, default=40)
    ap.add_argument("--t-schedule-mode", default="linear")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--sentences", default=str(HERE / "eval_sentences.json"))
    ap.add_argument("--ref", default=str(Path.home() / "dev/Irodori-TTS/outputs/sample.wav"))
    ap.add_argument("--prefix", default="", help="Text prepended to every sentence (e.g. a v5 tag).")
    ap.add_argument("--style-caption", default=None)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    for item in args.env:
        k, v = item.split("=", 1)
        os.environ[k] = v
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import soundfile as sf
    import torch
    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        SamplingRequest,
        download_hf_checkpoint,
    )

    ckpt = args.checkpoint if os.path.exists(args.checkpoint) else download_hf_checkpoint(args.checkpoint)
    rt = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=str(ckpt),
            model_device="mps",
            codec_device="mps",
            model_precision=args.precision,
            codec_precision=args.codec_precision,
        )
    )
    wm = getattr(rt, "watermarker", None)
    if wm is not None and getattr(wm, "model", None) is not None:
        wm.model = None  # metal-local runs without the watermark; keep both sides equal.

    is_v5 = "voice_caption" in SamplingRequest.__dataclass_fields__
    sentences = json.loads(Path(args.sentences).read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(args), "is_v5": is_v5, "items": []}
    for idx, text in enumerate(sentences):
        for seed in [int(s) for s in args.seeds.split(",")]:
            kw = dict(
                text=args.prefix + text,
                ref_wav=args.ref,
                seed=seed,
                num_steps=args.num_steps,
                t_schedule_mode=args.t_schedule_mode,
            )
            if is_v5 and args.style_caption:
                kw["style_caption"] = args.style_caption
            t = time.perf_counter()
            res = rt.synthesize(SamplingRequest(**kw))
            torch.mps.synchronize()
            wall = time.perf_counter() - t
            audio = res.audio.squeeze(0).float().cpu().numpy()
            sf.write(out / f"{idx:02d}_s{seed}.wav", audio, res.sample_rate)
            dur = len(audio) / res.sample_rate
            meta["items"].append({"idx": idx, "seed": seed, "wall_s": wall, "audio_s": dur})
            print(f"{idx:02d} s{seed} {dur:.2f}s wall {wall:.2f}s", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
