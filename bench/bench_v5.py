#!/usr/bin/env python3
"""Warm benchmark for Irodori-TTS v5 on one Mac (MPS).

Same inputs, reference and seed as metal-local's bench/bench_runtime.py so v4.1 and v5
numbers line up. Loads the runtime once, runs warmup + timed repeats, writes JSON with
per-stage medians, wall median/p95 and RTF. The watermark is excluded from wall time by
default (metal-local runs without it, 04-codec-and-watermark.md section 2).

  uv run --no-sync python bench/bench_v5.py --precision fp32 --tag stock \
      --output docs/experiments/results/v5_stock_fp32.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from irodori_tts.inference_runtime import (  # noqa: E402
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    download_hf_checkpoint,
)

DEFAULT_REF = str(Path.home() / "dev" / "Irodori-TTS" / "outputs" / "sample.wav")

LONG = (
    "音声合成の速度を改善するためには、まず現状の処理時間を正確に測定し、"
    "どの段階に時間がかかっているのかを把握することが重要です。"
    "その上で、無駄な計算や同期を取り除き、GPUを効率的に使う工夫を一つずつ積み重ねていきます。"
    "最終的には、品質を保ったまま待ち時間を短くすることが目標です。"
)
# name -> (text, use_ref, voice_caption, style_caption)
INPUTS: dict[str, tuple[str, bool, str | None, str | None]] = {
    "short": ("こんにちは、私はAIです。これは音声合成のテストです。", True, None, None),
    "medium": (
        "今日は朝から雨が降っていましたが、午後になると雲の切れ間から日差しが差し込み、"
        "公園の木々がきらきらと輝いて見えました。",
        True,
        None,
        None,
    ),
    "long": (LONG, True, None, None),
    "caption_noref": (
        "こんにちは、私はAIです。これは音声合成のテストです。",
        False,
        "落ち着いた女性の声で、近い距離感でやわらかく自然に読み上げてください。",
        None,
    ),
    # v5-only conditions: style caption + free-form tag + scoped tag on top of the reference.
    "v5_tags": (
        "[calm, matter-of-fact]こんにちは、私はAIです。<slow>これは音声合成のテストです。</slow>",
        True,
        None,
        "穏やかに、ゆっくりと話す",
    ),
}


def sync() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="Aratako/Irodori-TTS-v5-Small")
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--codec-precision", default="fp32")
    ap.add_argument("--inputs", default="short,medium,long,caption_noref,v5_tags")
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--num-steps", type=int, default=None)
    ap.add_argument("--t-schedule-mode", default="linear")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--cooldown", type=float, default=0.0)
    ap.add_argument(
        "--cooldown-mode",
        choices=["input", "repeat"],
        default="input",
        help="input: sleep once before each input (as bench_runtime.py; timed repeats are hot). "
        "repeat: sleep before every timed repeat (each one starts from an idle GPU).",
    )
    ap.add_argument("--watermark", action="store_true")
    ap.add_argument("--save-wav-dir", default=None)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE set before loading.")
    ap.add_argument("--tag", default="")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    for item in args.env:
        k, v = item.split("=", 1)
        os.environ[k] = v

    ckpt = args.checkpoint
    if not os.path.exists(ckpt):
        ckpt = download_hf_checkpoint(ckpt)
    t0 = time.perf_counter()
    rt = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=str(ckpt),
            model_device="mps",
            codec_device="mps",
            model_precision=args.precision,
            codec_precision=args.codec_precision,
        )
    )
    sync()
    load_s = time.perf_counter() - t0
    if not args.watermark:
        rt.watermarker.model = None
    print(f"[load] {load_s:.2f}s watermark_ready={rt.watermarker.ready}", flush=True)

    record: dict = {
        "tag": args.tag,
        "machine": platform.machine(),
        "torch": torch.__version__,
        "precision": args.precision,
        "codec_precision": args.codec_precision,
        "num_steps": args.num_steps,
        "t_schedule_mode": args.t_schedule_mode,
        "watermark": args.watermark,
        "cooldown": args.cooldown,
        "cooldown_mode": args.cooldown_mode,
        "env": args.env,
        "load_s": load_s,
        "inputs": {},
    }
    for name in args.inputs.split(","):
        text, use_ref, voice, style = INPUTS[name]
        req = SamplingRequest(
            text=text,
            ref_wav=args.ref if use_ref else None,
            voice_caption=voice,
            style_caption=style,
            seed=args.seed,
            num_steps=args.num_steps,
            t_schedule_mode=args.t_schedule_mode,
        )
        walls, stages, audio_s = [], {}, None
        for i in range(args.warmup + args.repeats):
            if args.cooldown and (
                (args.cooldown_mode == "repeat" and i >= args.warmup)
                or (args.cooldown_mode == "input" and i == args.warmup)
            ):
                time.sleep(args.cooldown)
            sync()
            t = time.perf_counter()
            res = rt.synthesize(req)
            sync()
            wall = time.perf_counter() - t
            audio_s = res.audio.shape[-1] / res.sample_rate
            if i < args.warmup:
                continue
            walls.append(wall)
            for k, v in res.stage_timings:
                stages.setdefault(k, []).append(v * 1000)
            if args.save_wav_dir and i == args.warmup:
                import soundfile as sf

                Path(args.save_wav_dir).mkdir(parents=True, exist_ok=True)
                sf.write(
                    f"{args.save_wav_dir}/{name}.wav",
                    res.audio.squeeze(0).float().cpu().numpy(),
                    res.sample_rate,
                )
        walls.sort()
        med = statistics.median(walls)
        rec = {
            "wall_ms_median": med * 1000,
            "wall_ms_p95": walls[min(len(walls) - 1, int(round(0.95 * (len(walls) - 1))))] * 1000,
            "audio_s": audio_s,
            "rtf": med / audio_s,
            "stages_ms_median": {k: statistics.median(v) for k, v in stages.items()},
        }
        record["inputs"][name] = rec
        st = " ".join(f"{k}={v:.0f}" for k, v in rec["stages_ms_median"].items())
        print(f"[{name}] wall {med*1000:.0f} ms audio {audio_s:.2f}s RTF {rec['rtf']:.3f} | {st}", flush=True)
    record["mps_driver_peak_mb"] = torch.mps.driver_allocated_memory() / 2**20
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"[done] {args.output}")


if __name__ == "__main__":
    main()
