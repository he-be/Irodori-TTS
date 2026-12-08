#!/usr/bin/env python3
"""Plain HTTP TTS server for Irodori-TTS v5 on Apple Silicon: POST text, get a WAV back.

Ported from the metal-local branch (v4.1). The model loads on the first request and is
unloaded after ``--ttl`` seconds without a request. It lives in a child process that is
ended on unload: unloading in-process left GBs behind (MPS driver pool, compiled graphs),
so only process exit gives the memory back. This parent never imports torch. Requests are
served one at a time (one model on one GPU).

    uv run --no-sync python tts_server.py --host 0.0.0.0 --port 8880 --ttl 600

    curl -s -X POST http://HOST:8880/tts -H 'Content-Type: application/json' \\
         -d '{"text": "こんにちは", "voice": "sample"}' -o out.wav
    curl -s -X POST http://HOST:8880/tts -F text=こんにちは -F ref_audio=@ref.wav -o out.wav
    curl -s -X POST http://HOST:8880/tts -H 'Content-Type: application/json' \\
         -d '{"text": "[soft laugh]こんにちは", "voice_caption": "落ち着いた低めの声の男性"}' -o out.wav

``voice`` names a reference clip in ``--voices-dir`` (``<name>.wav``, or a directory
``<name>/`` whose clips are used together); ``"none"`` runs without a speaker reference.
v5 adds a Voice caption (describes the speaker; not with a reference), a Style caption
(describes the delivery) and inline tags in the text. Runtime switches: irodori_tts/mac_opt.py.
"""

from __future__ import annotations

import argparse
import html
import multiprocessing as mp
import os
import re
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from multiprocessing.connection import Connection
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

DEFAULT_CHECKPOINT = "Aratako/Irodori-TTS-v5-Small"
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
VOICE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
MAX_CAPTION_CHARS = 500

# Request fields and their types; defaults are SamplingRequest's, except the step count
# (sway 12, raised to 16 for outputs of 20 s or more by mac_opt.AUTO_STEPS).
FLOAT_FIELDS = {
    "seconds": None,
    "duration_scale": 1.0,
    "cfg_scale_text": 3.0,
    "cfg_scale_speaker": 5.0,
    "cfg_scale_voice": 3.0,
    "cfg_scale_style": 5.0,
    "cfg_scale_tag": None,
}
INT_FIELDS = {"seed": None, "num_steps": 12}
STR_FIELDS = ("voice_caption", "style_caption")

USAGE_HTML = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Irodori-TTS v5 server</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font-family: -apple-system, "Hiragino Sans", sans-serif; line-height: 1.7;
       max-width: 46rem; margin: 2rem auto; padding: 0 1rem; }}
pre {{ background: rgba(127,127,127,.12); padding: .8rem 1rem; border-radius: 6px;
      overflow-x: auto; }}
code {{ font-family: ui-monospace, Menlo, monospace; font-size: .92em; }}
table {{ border-collapse: collapse; }}
td, th {{ border-bottom: 1px solid rgba(127,127,127,.3); padding: .3rem .8rem .3rem 0;
         text-align: left; vertical-align: top; }}
</style></head><body>
<h1>Irodori-TTS v5 音声合成サーバー</h1>
<p>テキストを POST すると WAV（48 kHz / 16 bit / mono）が返ります。認証はありません。</p>
<p>状態: {state}。{ttl} 秒リクエストが無いとモデルを解放し、次のリクエストで読み込み直します
（その 1 件だけ 50 秒前後かかります）。リクエストは 1 件ずつ順番に処理します。</p>

<h2>使い方</h2>
<p>登録済みの声で合成（JSON）:</p>
<pre><code>curl -X POST {base}/tts -H 'Content-Type: application/json' \\
     -d '{{"text": "こんにちは。今日はいい天気ですね。"}}' -o out.wav</code></pre>
<p>声を選ぶ / seed を固定する:</p>
<pre><code>curl -X POST {base}/tts -H 'Content-Type: application/json' \\
     -d '{{"text": "こんにちは", "voice": "sample", "seed": 1}}' -o out.wav</code></pre>
<p>参照音声をアップロードして、その声で合成（multipart。複数の <code>ref_audio</code> はまとめて 1 つの声として使います）:</p>
<pre><code>curl -X POST {base}/tts -F text=こんにちは -F ref_audio=@ref.wav -o out.wav</code></pre>
<p>声を文章で指定する（Voice キャプション。参照音声とは併用できません）:</p>
<pre><code>curl -X POST {base}/tts -H 'Content-Type: application/json' \\
     -d '{{"text": "こんにちは", "voice_caption": "落ち着いた低めの声の男性"}}' -o out.wav</code></pre>
<p>話し方を指定する（Style キャプションとタグ。参照音声・登録済みの声と併用できます）:</p>
<pre><code>curl -X POST {base}/tts -H 'Content-Type: application/json' \\
     -d '{{"text": "[soft laugh]本当に？&lt;whisper&gt;ここだけの話だよ。&lt;/whisper&gt;",
          "style_caption": "楽しそうに、少し早口で"}}' -o out.wav</code></pre>
<p>Python:</p>
<pre><code>import requests
r = requests.post("{base}/tts", json={{"text": "こんにちは"}})
r.raise_for_status()
open("out.wav", "wb").write(r.content)</code></pre>

<h2>タグとキャプション（v5）</h2>
<ul>
<li><b>自由記述タグ</b> <code>[...]</code>: 短い英語の描写をテキストに埋め込みます。例: <code>[calm, matter-of-fact]</code>、
<code>[soft breathy giggle]</code>、<code>[pause]</code>。タグを 1 つも付けないと平板になりやすいので、文頭に 1 つ付けるのがおすすめです。</li>
<li><b>範囲タグ</b>: <code>&lt;whisper&gt;</code> <code>&lt;emphasis&gt;</code> <code>&lt;soft&gt;</code> <code>&lt;fast&gt;</code>
<code>&lt;slow&gt;</code> <code>&lt;stress&gt;</code> <code>&lt;forceful&gt;</code>（それぞれ閉じタグで範囲を閉じる）。</li>
<li><b>Voice キャプション</b>（<code>voice_caption</code>）: 話者の声質を文章で。参照音声・<code>voice</code> とは同時に使えません
（指定すると既定の声は使いません）。</li>
<li><b>Style キャプション</b>（<code>style_caption</code>）: 感情・速さ・話し方を文章で。日本語でも英語でも可。</li>
<li>v4 の絵文字による指定は v5 では効きません。</li>
</ul>

<h2>処理時間の目安</h2>
<p>M3 Pro（GPU のみ、モデル読み込み済み）での実測:</p>
<table>
<tr><th>リクエスト</th><th>音声の長さ</th><th>返るまで</th></tr>
{timing_rows}
<tr><td>モデル未読み込み時の 1 件目</td><td></td><td>上の時間 + 約 {cold_extra} 秒</td></tr>
<tr><td>他のリクエストの処理中</td><td></td><td>その処理が終わるまで待ってから</td></tr>
</table>

<h2>アプリに組み込むときの Tips</h2>
<ul>
<li><b>一度作った WAV はアプリ側でキャッシュする。</b>同じ <code>text</code>・<code>voice</code>・キャプション・<code>seed</code>・パラメータなら、
返る WAV はバイト単位で同じです。<code>seed</code> を指定しないと毎回ランダムなので、キャッシュするなら固定してください
（気に入った結果の <code>X-Seed</code> をそのまま使えます）。</li>
<li><b>長い文章は文ごとに分けて送り、先頭から再生する。</b>1 文目を再生している間に 2 文目を生成すれば待ちません。
1 リクエストの上限は音声 60 秒です。分けたリクエストは順番に 1 件ずつ送ってください（並列に送っても速くなりません）。</li>
<li><b>初回の待ち（コールドスタート）は案内で隠す。</b><code>GET /health</code> の <code>"loaded": false</code> がその状態です。
案内の音声は事前に作ってアプリに同梱してください。</li>
<li><b>ウォームアップ。</b>音声を使う画面を開いた時点で短い <code>/tts</code> を裏で 1 件投げておけば、本番は最初から速く返ります。
ただし読み込み済みのモデルはメモリを多く使うので、常駐させるための定期アクセスはやめてください。</li>
<li><b>タイムアウトは 120 秒以上、リトライは 1 回まで。</b>打ち切ってもサーバーは最後まで処理するので、再送は待ち行列を伸ばすだけです。
<code>X-Cold-Start</code> と <code>X-Wall-Seconds</code> をログに残すと、遅かった原因が後から分かります。</li>
<li><code>num_steps</code> は既定の 12 のままにしてください（20 秒以上の出力は自動で 16）。生成時間はステップ数にほぼ比例します。</li>
</ul>

<h2>パラメータ</h2>
<table>
<tr><th>名前</th><th>既定</th><th>説明</th></tr>
<tr><td><code>text</code></td><td>（必須）</td><td>読み上げる文章（タグ込み）。1 リクエストで最大 60 秒の音声</td></tr>
<tr><td><code>voice</code></td><td>{default}</td><td>登録済みの声の名前。<code>"none"</code> で参照音声なし</td></tr>
<tr><td><code>ref_audio</code></td><td></td><td>参照音声ファイル（multipart のみ。<code>voice</code> とは併用不可）。30 秒以上のきれいな音声が推奨</td></tr>
<tr><td><code>voice_caption</code></td><td></td><td>声質の説明。参照音声とは併用不可</td></tr>
<tr><td><code>style_caption</code></td><td></td><td>話し方の説明</td></tr>
<tr><td><code>seed</code></td><td>ランダム</td><td>同じ seed・同じ入力なら同じ音声</td></tr>
<tr><td><code>num_steps</code></td><td>12</td><td>サンプリングのステップ数（1〜120）。20 秒以上の出力は最低 16</td></tr>
<tr><td><code>seconds</code></td><td>自動</td><td>出力の長さ（秒）</td></tr>
<tr><td><code>duration_scale</code></td><td>1.0</td><td>自動の長さに掛ける倍率（大きいほどゆっくり）</td></tr>
<tr><td><code>cfg_scale_text</code></td><td>3.0</td><td>テキストへの追従の強さ</td></tr>
<tr><td><code>cfg_scale_speaker</code></td><td>5.0</td><td>参照音声の声への寄せの強さ</td></tr>
<tr><td><code>cfg_scale_voice</code></td><td>3.0</td><td>Voice キャプションへの追従の強さ</td></tr>
<tr><td><code>cfg_scale_style</code></td><td>5.0</td><td>Style キャプションへの追従の強さ</td></tr>
<tr><td><code>cfg_scale_tag</code></td><td>モデル既定</td><td>タグの効きの強さ</td></tr>
</table>
<p>登録済みの声: {voices}</p>
<p>応答ヘッダー: <code>X-Seed</code>（使った seed）、<code>X-Audio-Seconds</code>、<code>X-Wall-Seconds</code>（処理時間）、
<code>X-Cold-Start</code>（1 ならこのリクエストでモデルを読み込んだ）。
エラー時は <code>{{"error": "..."}}</code> の JSON（400 / 404 / 500 / 503）。</p>

<h2>その他のエンドポイント</h2>
<table>
<tr><td><code>GET /health</code></td><td>読み込み状態・アイドル秒数</td></tr>
<tr><td><code>GET /voices</code></td><td>登録済みの声の一覧</td></tr>
<tr><td><code>POST /unload</code></td><td>モデルをすぐ解放</td></tr>
<tr><td><code>GET /docs</code></td><td>自動生成の API ドキュメント</td></tr>
</table>
</body></html>
"""

# (request, audio seconds, wall seconds) on the M3 Pro, model loaded (20-v5-mac.md 9-2).
TIMINGS = (
    ("短文（「こんにちは。」）", "1.4 秒", "0.4 秒"),
    ("1 文（39 字）", "8.7 秒", "1.3 秒"),
    ("長文（140 字）", "32 秒", "5.4 秒"),
)
# Load 11 s + prewarm 34 s (torch.compile, mac_opt.PREWARM), measured 47 s.
COLD_EXTRA_SECONDS = 47


def _log(msg: str) -> None:
    print(f"[tts-server] {msg}", flush=True)


# -- model process -------------------------------------------------------------------------


def _model_main(conn: Connection, checkpoint: str) -> None:
    """Child process: load the runtime, answer ("synth", kwargs) until ("quit",) or EOF."""
    import io

    import soundfile as sf

    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        SamplingRequest,
        download_hf_checkpoint,
    )

    try:
        t0 = time.perf_counter()
        if Path(checkpoint).suffix.lower() not in {".pt", ".safetensors"}:
            checkpoint = str(download_hf_checkpoint(checkpoint))
        # fp16 model, fp32 codec (decode runs under fp16 autocast, reference encode stays
        # fp32); the other switches are mac_opt's defaults (20-v5-mac.md).
        runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=checkpoint,
                model_device="mps",
                codec_repo=CODEC_REPO,
                model_precision="fp16",
                codec_device="mps",
                codec_precision="fp32",
            )
        )
        conn.send(("ready", time.perf_counter() - t0))
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        conn.send(("error", f"model load failed: {exc!r}"))
        return

    try:
        while True:
            msg = conn.recv()
            if msg[0] == "quit":
                break
            try:
                result = runtime.synthesize(SamplingRequest(**msg[1]), log_fn=_log)
            except ValueError as exc:
                conn.send(("bad_request", str(exc)))
                continue
            except Exception as exc:  # noqa: BLE001 - reported to the parent
                conn.send(("error", repr(exc)))
                continue
            data = result.audio.detach().float().cpu().numpy()
            data = data[0] if data.shape[0] == 1 else data.T
            buf = io.BytesIO()
            sf.write(buf, data, result.sample_rate, format="WAV", subtype="PCM_16")
            conn.send(("ok", buf.getvalue(), result.used_seed, len(data) / result.sample_rate))
    except EOFError:  # parent went away
        pass


class ModelHolder:
    """One model process, started on demand and ended after ``ttl`` idle seconds."""

    def __init__(self, checkpoint: str, ttl: float) -> None:
        self.checkpoint = checkpoint
        self.ttl = ttl
        self.lock = threading.Lock()
        self.last_used = time.monotonic()
        self._proc: mp.Process | None = None
        self._conn: Connection | None = None

    @property
    def loaded(self) -> bool:
        return self._proc is not None

    def _start(self) -> float:
        ctx = mp.get_context("spawn")
        self._conn, child_conn = ctx.Pipe()
        self._proc = ctx.Process(
            target=_model_main, args=(child_conn, self.checkpoint), name="irodori-tts-model"
        )
        self._proc.start()
        child_conn.close()
        try:
            msg = self._conn.recv()
        except EOFError:
            msg = ("error", f"model process exited with code {self._proc.exitcode}")
        if msg[0] != "ready":
            self._stop()
            raise RuntimeError(msg[1])
        return float(msg[1])

    def _stop(self) -> None:
        proc, conn = self._proc, self._conn
        self._proc = self._conn = None
        if proc is None:
            return
        try:
            conn.send(("quit",))
        except OSError:
            pass
        proc.join(timeout=15)
        if proc.is_alive():
            proc.kill()
            proc.join()
        conn.close()

    def synthesize(self, kwargs: dict) -> tuple[tuple, bool]:
        with self.lock:
            cold = not self.loaded or not self._proc.is_alive()
            if cold:
                self._stop()
                _log(f"model loaded in {self._start():.1f} s")
            try:
                self._conn.send(("synth", kwargs))
                return self._conn.recv(), cold
            except EOFError:
                self._stop()
                return ("error", "model process died during the request"), cold
            finally:
                self.last_used = time.monotonic()

    def unload(self, reason: str, min_idle: float = 0.0) -> bool:
        with self.lock:
            # Re-checked under the lock: a request may have run while the reaper waited.
            if not self.loaded or self.idle_seconds() < min_idle:
                return False
            self._stop()
            _log(f"model unloaded ({reason})")
            return True

    def idle_seconds(self) -> float:
        return time.monotonic() - self.last_used

    def reaper(self) -> None:
        interval = max(1.0, min(30.0, self.ttl / 4))
        while True:
            time.sleep(interval)
            if self.loaded and not self.lock.locked() and self.idle_seconds() >= self.ttl:
                self.unload(f"idle >= ttl {self.ttl:.0f} s", min_idle=self.ttl)


# -- HTTP ----------------------------------------------------------------------------------


def _resolve_voice(voices_dir: Path, name: str) -> list[str]:
    if not VOICE_NAME_RE.match(name):
        raise HTTPException(400, f"invalid voice name: {name!r}")
    single = voices_dir / f"{name}.wav"
    if single.is_file():
        return [str(single)]
    folder = voices_dir / name
    if folder.is_dir():
        clips = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)
        if clips:
            return [str(p) for p in clips]
    raise HTTPException(404, f"unknown voice: {name!r}")


def _list_voices(voices_dir: Path) -> list[str]:
    if not voices_dir.is_dir():
        return []
    names = {p.stem for p in voices_dir.glob("*.wav")}
    names |= {p.name for p in voices_dir.iterdir() if p.is_dir()}
    return sorted(n for n in names if VOICE_NAME_RE.match(n))


def _coerce(fields: dict, key: str, cast, default):
    raw = fields.get(key)
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"{key} must be {cast.__name__}") from exc


def build_app(holder: ModelHolder, voices_dir: Path, default_voice: str | None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        holder.unload("server shutdown")

    app = FastAPI(title="Irodori-TTS v5 HTTP server", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> str:
        base = str(request.base_url).rstrip("/")
        names = _list_voices(voices_dir)
        state = "読み込み済み" if holder.loaded else "未読み込み（次のリクエストで読み込み）"
        rows = "\n".join(
            f"<tr><td>{html.escape(a)}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in TIMINGS
        )
        return USAGE_HTML.format(
            base=html.escape(base),
            state=state,
            ttl=f"{holder.ttl:.0f}",
            voices=html.escape(", ".join(names) if names else "（なし）"),
            default=html.escape(default_voice or "なし（参照音声なしで合成）"),
            timing_rows=rows,
            cold_extra=COLD_EXTRA_SECONDS,
        )

    @app.get("/health")
    def health() -> dict:
        return {
            "loaded": holder.loaded,
            "busy": holder.lock.locked(),
            "idle_sec": round(holder.idle_seconds(), 1),
            "ttl_sec": holder.ttl,
            "checkpoint": holder.checkpoint,
            "default_voice": default_voice,
        }

    @app.get("/voices")
    def voices() -> dict:
        return {"voices": _list_voices(voices_dir), "default": default_voice}

    @app.post("/unload")
    def unload() -> dict:
        return {"unloaded": holder.unload("requested")}

    @app.post("/tts")
    async def tts(request: Request) -> Response:
        content_type = request.headers.get("content-type", "")
        uploads: list[tuple[str, bytes]] = []
        if content_type.startswith("application/json"):
            try:
                fields = await request.json()
            except ValueError as exc:
                raise HTTPException(400, "body is not valid JSON") from exc
            if not isinstance(fields, dict):
                raise HTTPException(400, "JSON body must be an object")
        else:
            form = await request.form()
            fields = {}
            for key, value in form.multi_items():
                if key == "ref_audio" and hasattr(value, "read"):
                    uploads.append((value.filename or "ref.wav", await value.read()))
                elif isinstance(value, str):
                    fields[key] = value

        text = str(fields.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "text is required")
        voice = str(fields.get("voice") or "").strip()
        if uploads and voice:
            raise HTTPException(400, "use either ref_audio or voice, not both")
        captions = {}
        for key in STR_FIELDS:
            value = str(fields.get(key) or "").strip()
            if len(value) > MAX_CAPTION_CHARS:
                raise HTTPException(400, f"{key} is longer than {MAX_CAPTION_CHARS} characters")
            if value:
                captions[key] = value
        if "voice_caption" in captions and (uploads or (voice and voice.lower() != "none")):
            raise HTTPException(400, "voice_caption cannot be combined with ref_audio or voice")

        params = {k: _coerce(fields, k, float, d) for k, d in FLOAT_FIELDS.items()}
        params.update({k: _coerce(fields, k, int, d) for k, d in INT_FIELDS.items()})
        if params["cfg_scale_tag"] is None:
            del params["cfg_scale_tag"]  # the model's default
        if not 1 <= params["num_steps"] <= 120:
            raise HTTPException(400, "num_steps must be in 1..120")

        with tempfile.TemporaryDirectory(prefix="irodori-tts-") as tmp:
            ref_wavs: list[str] = []
            for i, (name, data) in enumerate(uploads):
                suffix = Path(name).suffix.lower()
                path = Path(tmp) / f"ref_{i:02d}{suffix if suffix in AUDIO_SUFFIXES else '.wav'}"
                path.write_bytes(data)
                ref_wavs.append(str(path))
            # A Voice caption replaces the speaker reference, so the default voice is skipped.
            if not ref_wavs and voice.lower() != "none" and "voice_caption" not in captions:
                name = voice or default_voice
                if name:
                    ref_wavs = _resolve_voice(voices_dir, name)

            kwargs = dict(
                text=text,
                ref_wavs=ref_wavs or None,
                num_candidates=1,
                cfg_guidance_mode="independent",
                t_schedule_mode="sway",
                sway_coeff=-1.0,
                **captions,
                **params,
            )
            t0 = time.perf_counter()
            # Blocking work runs in a worker thread so /health stays responsive meanwhile.
            try:
                reply, cold = await run_in_threadpool(holder.synthesize, kwargs)
            except RuntimeError as exc:
                raise HTTPException(503, str(exc)) from exc
            wall = time.perf_counter() - t0

        if reply[0] == "bad_request":
            raise HTTPException(400, reply[1])
        if reply[0] != "ok":
            raise HTTPException(500, reply[1])
        _, wav, used_seed, audio_sec = reply
        _log(
            f"request done: {len(text)} chars, audio {audio_sec:.2f} s, wall {wall:.2f} s"
            f"{' (cold)' if cold else ''}"
        )
        return Response(
            content=wav,
            media_type="audio/wav",
            headers={
                "X-Seed": str(used_seed),
                "X-Audio-Seconds": f"{audio_sec:.3f}",
                "X-Wall-Seconds": f"{wall:.3f}",
                "X-Cold-Start": "1" if cold else "0",
            },
        )

    @app.exception_handler(HTTPException)
    async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="HTTP TTS server for Irodori-TTS v5.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8880)
    parser.add_argument("--ttl", type=float, default=600.0, help="idle seconds before unload")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--voices-dir", default="voices")
    parser.add_argument("--default-voice", default=None, help="voice used when none is given")
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    voices_dir = Path(args.voices_dir).expanduser().resolve()
    if args.default_voice:
        _resolve_voice(voices_dir, args.default_voice)  # fail at startup, not per request
    holder = ModelHolder(args.checkpoint, args.ttl)
    threading.Thread(target=holder.reaper, name="ttl-reaper", daemon=True).start()
    _log(f"listening on {args.host}:{args.port}, ttl {args.ttl:.0f} s, voices {voices_dir}")
    uvicorn.run(build_app(holder, voices_dir, args.default_voice), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
