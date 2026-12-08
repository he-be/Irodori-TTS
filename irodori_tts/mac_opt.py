"""Apple Silicon (MPS) inference optimizations for v5, ported from the metal-local branch.

Each switch is an environment variable read once (``IRODORI_OPT_*``, "1"/"0"). The defaults
are the measured best on an M3 Pro; see docs/experiments/20-v5-mac.md.

Output:
  IRODORI_OPT_WATERMARK       embed the SilentCipher watermark (default 0: local use only, as on
                              metal-local, 04-codec-and-watermark.md section 2; saves ~2 s / short)

Codec (the DACVAE is unchanged from v4.1, so these are metal-local's code as is):
  IRODORI_OPT_CODEC_FOLD_WN   fold legacy weight_norm hooks into plain weights (default 1)
  IRODORI_OPT_CONVT_GEMM      ConvTranspose1d as one GEMM + shifted adds (default 1)
  IRODORI_OPT_COMPILE_CODEC   torch.compile the decoder, dynamic shapes (default 1)
  IRODORI_OPT_DECODE_AUTOCAST decode under fp16 autocast, fp32 weights (default 1)

DiT:
  IRODORI_OPT_FUSE_QKV        wq / wk / wv / gate as one GEMM (default 1)
  IRODORI_OPT_COMPILE_DIT     torch.compile model.velocity, dynamic shapes (default 1)
  IRODORI_OPT_REUSE_COND      generation reuses the condition encoding of the duration
                              prediction when the inputs are equal (default 1)
  IRODORI_OPT_COMPILE_COND    torch.compile encode_conditions, dynamic shapes (default 0;
                              inductor's MPS codegen fails on the speaker patching)
  IRODORI_OPT_NO_MASK_SYNC    ModernBERT always builds its attention mask instead of asking
                              the GPU whether it can skip it (a host sync per call) (default 1)
  IRODORI_OPT_AUTO_STEPS      RF sampling runs at least 12 steps, 16 for outputs of 20 s or more
                              (14-step-count.md 4-1); explicit higher counts are kept (default 1)
  IRODORI_OPT_PREWARM         run one dummy synthesis at load so torch.compile's graphs (CFG batch
                              >= 2 and 1, the codec) exist before the first request (default 1)
  IRODORI_OPT_COMPILED_ATTN   with COMPILE_DIT: attention for S >= 256 through a static
                              compile over 64-padded buckets (default 1)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import torch


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "off", "no", ""}


@dataclass(frozen=True)
class MacOpt:
    codec_fold_wn: bool
    convt_gemm: bool
    compile_codec: bool
    decode_autocast: bool
    fuse_qkv: bool
    compile_dit: bool
    compiled_attention: bool
    reuse_conditions: bool
    no_mask_sync: bool
    compile_conditions: bool
    auto_steps: bool
    prewarm: bool


@lru_cache(maxsize=1)
def get_mac_opt() -> MacOpt:
    return MacOpt(
        codec_fold_wn=_env_bool("IRODORI_OPT_CODEC_FOLD_WN", True),
        convt_gemm=_env_bool("IRODORI_OPT_CONVT_GEMM", True),
        compile_codec=_env_bool("IRODORI_OPT_COMPILE_CODEC", True),
        decode_autocast=_env_bool("IRODORI_OPT_DECODE_AUTOCAST", True),
        fuse_qkv=_env_bool("IRODORI_OPT_FUSE_QKV", True),
        compile_dit=_env_bool("IRODORI_OPT_COMPILE_DIT", True),
        compiled_attention=_env_bool("IRODORI_OPT_COMPILED_ATTN", True),
        reuse_conditions=_env_bool("IRODORI_OPT_REUSE_COND", True),
        no_mask_sync=_env_bool("IRODORI_OPT_NO_MASK_SYNC", True),
        compile_conditions=_env_bool("IRODORI_OPT_COMPILE_COND", False),
        auto_steps=_env_bool("IRODORI_OPT_AUTO_STEPS", True),
        prewarm=_env_bool("IRODORI_OPT_PREWARM", True),
    )


def is_mps(device: torch.device | str) -> bool:
    return torch.device(device).type == "mps"


# ----------------------------------------------------------------------------- sampling

# Step floor by predicted output length (seconds, steps), first match wins. Sway 12 steps is the
# measured sweet spot; long outputs get 16 (8 steps broke long text on v4.1, 14-step-count.md).
AUTO_STEP_FLOOR_BY_SECONDS: tuple[tuple[float, int], ...] = ((20.0, 16), (0.0, 12))


def auto_step_floor(seconds: float) -> int:
    for threshold, steps in AUTO_STEP_FLOOR_BY_SECONDS:
        if seconds >= threshold:
            return steps
    return 0


def watermark_enabled(device: torch.device | str) -> bool:
    """Whether the runtime loads SilentCipher. Off MPS always (upstream behaviour)."""
    return not is_mps(device) or _env_bool("IRODORI_OPT_WATERMARK", False)


def ui_defaults(device: str) -> dict[str, str]:
    """Initial values of the Gradio controls on this Mac: fp16 model, sway 12 steps
    (20-v5-mac.md). Empty off MPS, so other devices keep upstream's defaults."""
    if not is_mps(device):
        return {}
    return {"model_precision": "fp16", "num_steps": "12", "t_schedule_mode": "sway"}


# ----------------------------------------------------------------------------- codec


def fold_weight_norm_(model: torch.nn.Module) -> int:
    """Fold legacy ``torch.nn.utils.weight_norm`` hooks into plain weights (in place).

    The pre-hook recomputes ``g * v / ||v||`` on every forward; folding once gives
    bit-identical weights without those kernels (04-codec-and-watermark.md section 3).
    """
    from torch.nn.utils.weight_norm import WeightNorm, remove_weight_norm

    count = 0
    for module in model.modules():
        names = [h.name for h in module._forward_pre_hooks.values() if isinstance(h, WeightNorm)]
        for name in names:
            remove_weight_norm(module, name=name)
            count += 1
    return count


def _conv_transpose_gemm(module: torch.nn.ConvTranspose1d, x: torch.Tensor) -> torch.Tensor:
    """``F.conv_transpose1d`` as one GEMM plus ``kernel // stride`` shifted adds.

    With kernel = r * stride, output block ``t + j`` (``stride`` samples) receives tap block
    ``j`` of input frame ``t``, so the overlap-add is r slices of a single
    (T, C_in) x (C_in, k * C_out) product. MPS's conv_transpose kernels run far below its
    matmul (19-m6-mini.md section 6-1).
    """
    stride = int(module.stride[0])
    r = int(module.kernel_size[0]) // stride
    w = module._gemm_weight  # (C_in, r * stride * C_out), ordered (j, u, c)
    bsz, _, frames = x.shape
    cout = int(module.out_channels)
    taps = torch.matmul(x.transpose(1, 2), w).view(bsz, frames, r, stride * cout)
    full = taps.new_zeros(bsz, frames + r - 1, stride * cout)
    for j in range(r):
        full[:, j : j + frames] += taps[:, :, j]
    full = full.view(bsz, (frames + r - 1) * stride, cout)
    pad = int(module.padding[0])
    length = full.shape[1] - 2 * pad + int(module.output_padding[0])
    y = full[:, pad : pad + length]
    if module.bias is not None:
        y = y + module.bias.to(y.dtype)
    return y.transpose(1, 2)


def gemm_conv_transpose_(model: torch.nn.Module) -> int:
    """Route every ConvTranspose1d with kernel % stride == 0 through
    :func:`_conv_transpose_gemm` (in place; weights must be final: after the fold, the
    device move and any dtype cast)."""
    count = 0
    for module in model.modules():
        if not isinstance(module, torch.nn.ConvTranspose1d):
            continue
        k, s = int(module.kernel_size[0]), int(module.stride[0])
        if k % s or module.groups != 1 or module.dilation[0] != 1 or module._forward_pre_hooks:
            continue
        w = module.weight.detach()  # (C_in, C_out, k)
        cin, cout = w.shape[0], w.shape[1]
        module._gemm_weight = (
            w.view(cin, cout, k // s, s).permute(0, 2, 3, 1).reshape(cin, k * cout).contiguous()
        )
        unpad = getattr(module, "unpad", None)

        def forward(x: torch.Tensor, _m=module, _unpad=unpad) -> torch.Tensor:
            y = _conv_transpose_gemm(_m, x)
            return _unpad(y) if _unpad is not None else y

        module.forward = forward
        count += 1
    return count


def optimize_codec_(model: torch.nn.Module, device: torch.device | str) -> list[str]:
    """Apply the codec switches to a loaded DACVAE on ``device``; returns what was done."""
    if not is_mps(device):
        return []
    opt = get_mac_opt()
    done = []
    if opt.codec_fold_wn:
        done.append(f"fold_wn={fold_weight_norm_(model)}")
    if opt.convt_gemm:
        done.append(f"convt_gemm={gemm_conv_transpose_(model)}")
    if opt.compile_codec:
        model.decoder = torch.compile(model.decoder, dynamic=True)
        done.append("compile_decoder")
    return done


# ----------------------------------------------------------------------------- DiT


def optimize_model_(model: torch.nn.Module, device: torch.device | str) -> list[str]:
    """Apply the DiT switches to a loaded TextToLatentRFDiT on ``device`` (inference only)."""
    if not is_mps(device):
        return []
    opt = get_mac_opt()
    done = []
    if opt.fuse_qkv:
        for block in model.blocks:
            block.attention.fuse_self_projections_()
        done.append("fuse_qkv")
    if opt.no_mask_sync:
        _no_bidirectional_mask_sync_()
        done.append("no_mask_sync")
    if opt.compile_conditions:
        model.encode_conditions = torch.compile(model.encode_conditions, dynamic=True)
        done.append("compile_cond")
    if opt.reuse_conditions:
        _memoize_encode_conditions_(model)
        done.append("reuse_cond")
    if opt.compile_dit:
        # Without duck sizing, sizes that happen to be equal (3 text tokens and a CFG batch
        # of 3) do not get an equality guard that recompiles the next request (11-13 s).
        import torch.fx.experimental._config as fx_config

        fx_config.use_duck_shape = False
        # inductor's MPS backend fuses the elementwise-heavy block body (RMSNorm, AdaLN,
        # rotary, gates); dynamic=True keeps one artifact across lengths and batch sizes.
        model._eager_velocity = model.velocity
        model.velocity = torch.compile(model.velocity, dynamic=True)
        done.append("compile_dit")
        if opt.compiled_attention:
            for block in model.blocks:
                block.attention.compiled_attention = True
            done.append("compiled_attn")
    return done


def _no_bidirectional_mask_sync_() -> None:
    """transformers asks ``padding_mask.all()`` on every ModernBERT forward to decide whether
    SDPA can run without a mask: a host sync each time, ~10 ms after the GPU has idled. On
    MPS always build the mask instead; at caption/transcript lengths the masked SDPA costs
    nothing measurable."""
    from transformers import masking_utils

    inner = masking_utils._ignore_bidirectional_mask_sdpa
    if getattr(inner, "_mac_opt", False):
        return

    def ignore(padding_mask, kv_length, local_attention_size=None):
        if padding_mask is not None and padding_mask.device.type == "mps":
            return False
        return inner(padding_mask, kv_length, local_attention_size)

    ignore._mac_opt = True
    masking_utils._ignore_bidirectional_mask_sdpa = ignore


def _same_batch(a, b) -> bool:
    if a.keys() != b.keys():
        return False
    for key, x in a.items():
        y = b[key]
        if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)):
            if x != y:
                return False
        elif x is not y and (x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y)):
            return False
    return True


def _memoize_encode_conditions_(model: torch.nn.Module) -> None:
    """One-entry memo on ``model.encode_conditions``.

    A request encodes its conditions twice: for the Duration Predictor
    (``duration_from_batch``, new text only) and again in ``generate_latents``. Without a
    continuation the two batches hold equal tensors (as new objects), so the second call
    returns the first result. Equality is checked on every tensor (a few small compares);
    the memo is dropped after one hit so it never holds a request's state for long.
    """
    inner = model.encode_conditions
    memo: dict = {}

    def encode_conditions(batch, *, include_prefix: bool = True):
        hit = memo.pop("entry", None)
        if hit is not None and hit[0] == include_prefix and _same_batch(hit[1], batch):
            return hit[2]
        out = inner(batch, include_prefix=include_prefix)
        if not torch.is_grad_enabled():
            memo["entry"] = (include_prefix, dict(batch), out)
        return out

    model.encode_conditions = encode_conditions


def prewarm_runtime_(runtime) -> None:
    """Throwaway syntheses right after load (MPS, compiled DiT only): the first request
    otherwise pays 25-55 s of torch.compile, and the first output over ~10 s another 10 s.
    No reference, so the CFG batch is 2 (text) and 1 after cfg_min_t: the graphs every later
    request reuses, whatever its lengths and condition count."""
    opt = get_mac_opt()
    if not (opt.prewarm and opt.compile_dit and is_mps(runtime.model_device)):
        return
    import time

    from .request import SamplingRequest

    start = time.perf_counter()
    text = "こんにちは。今日はいい天気ですね。"
    # Short (S < BUCKETED_ATTENTION_MIN_LEN), then 12 s (S = 300: the bucketed-attention branch
    # and its graph break), then the 0.5 s minimum (below the dynamic range the first graphs
    # settle on, "はい。" recompiled for 3 s), then short again: dynamo settles its guards
    # only after crossing back (20-v5-mac.md 10).
    for seconds in (None, 12.0, 0.5, None):
        runtime.synthesize(
            SamplingRequest(text=text, seconds=seconds, seed=0, num_steps=12, t_schedule_mode="sway")
        )
    print(f"[runtime] mac_opt prewarm: {time.perf_counter() - start:.1f} s", flush=True)


# ------------------------------------------------------------------- attention

# MPS's fused SDPA is slow at long S; two matmuls and an fp32 softmax compiled with *static*
# shapes are much faster, but inside the dynamic=True graph they are not, and a static compile
# per request length would recompile constantly. So the core leaves the graph and is compiled
# on its own for S and L padded to multiples of ATTENTION_BUCKET; below
# BUCKETED_ATTENTION_MIN_LEN the graph break costs more than it saves (19-m6-mini.md 6-2).
ATTENTION_BUCKET = 64
BUCKETED_ATTENTION_MIN_LEN = 256


def _attention_core(q, k, v, mask):
    scores = torch.matmul(q * (q.shape[-1] ** -0.5), k.transpose(-1, -2)) + mask
    return torch.matmul(torch.softmax(scores.float(), dim=-1).to(v.dtype), v)


_static_attention_core = None


@torch.compiler.disable
def bucketed_attention(q, k, v, allowed):
    """SDPA over (B, H, S, D) with a boolean (B, 1, 1, L) key mask, via the bucketed core."""
    global _static_attention_core
    if _static_attention_core is None:
        # One entry per (batch, S bucket, L bucket); the default limit of 8 would fall back.
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
        _static_attention_core = torch.compile(_attention_core, dynamic=False)
    seq, keys = q.shape[2], k.shape[2]
    pad_s, pad_l = -seq % ATTENTION_BUCKET, -keys % ATTENTION_BUCKET
    mask = torch.zeros(allowed.shape, device=q.device, dtype=q.dtype).masked_fill_(~allowed, float("-inf"))
    if pad_s:
        q = torch.nn.functional.pad(q, (0, 0, 0, pad_s))
    if pad_l:
        k = torch.nn.functional.pad(k, (0, 0, 0, pad_l))
        v = torch.nn.functional.pad(v, (0, 0, 0, pad_l))
        mask = torch.nn.functional.pad(mask, (0, pad_l), value=float("-inf"))
    y = _static_attention_core(q, k, v, mask)
    return y[:, :, :seq] if pad_s else y
