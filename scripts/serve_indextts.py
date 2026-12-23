#!/usr/bin/env python3
"""FastAPI serving wrapper for local IndexTTS2 / IndexTTS models.

Speaks the exact same `/health` + `POST /tts` protocol as `serve_qwen3_tts.py`,
enabling elastic multi-TTS scheduling on shared H200 GPUs alongside Qwen3-TTS and CosyVoice.

Key capability:
  - `instruct_clone` (default): uses IndexTTS2's `use_emo_text=True, emo_text=req.instruct`
    combined with `spk_audio_prompt=req.ref_audio` for simultaneous speaker identity cloning
    and emotion/prosody control.
  - `voice_clone`: pure zero-shot speaker cloning.

Usage:
  CUDA_VISIBLE_DEVICES=2 ./envs/indextts/bin/python scripts/serve_indextts.py \
      --model-path /mnt/yanshuchang/lizhou/models/IndexTTS-2 \
      --indextts-repo /mnt/yanshuchang/lizhou/repos/index-tts \
      --mode instruct_clone \
      --port 9030
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import os
import sys
import tarfile
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator, Literal, Optional
from urllib.parse import parse_qs, unquote, urlparse

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel


_STICKY_CUDA_MARKERS = (
    "device-side assert",
    "cuda_error_assert",
    "sticky error",
    "illegal memory access",
    "unspecified launch failure",
    "ecc error",
    "cublas_status_execution_failed",
)


def _is_sticky_cuda_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(m in msg for m in _STICKY_CUDA_MARKERS)


class TTSRequest(BaseModel):
    text: str
    language: str = "Chinese"
    speaker: Optional[str] = None
    voice_id: Optional[str] = None
    gender: Optional[str] = None
    mode: Optional[str] = None
    instruct: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    seed: Optional[int] = None


@contextlib.contextmanager
def _materialize_ref_audio(ref_audio: str) -> Iterator[str]:
    """Yield a readable audio file path for direct paths or zero-copy `tar://` byte-range URIs."""
    if not ref_audio.startswith("tar://"):
        yield ref_audio
        return

    parsed = urlparse(ref_audio)
    tar_path = unquote(parsed.path)
    qs = parse_qs(parsed.query)
    ext = (qs.get("ext", [".mp3"])[0] or ".mp3").strip()
    if not ext.startswith("."):
        ext = f".{ext}"

    shm_dir = "/dev/shm" if Path("/dev/shm").is_dir() else None
    tmp_path: Optional[Path] = None
    try:
        if "offset" in qs and "size" in qs:
            offset = int(qs["offset"][0])
            size = int(qs["size"][0])
            with open(tar_path, "rb") as fp:
                fp.seek(offset)
                raw = fp.read(size)
        elif "member" in qs:
            member_name = unquote(qs["member"][0])
            with tarfile.open(tar_path, "r:*") as tf:
                fobj = tf.extractfile(member_name)
                if fobj is None:
                    raise FileNotFoundError(f"Member {member_name!r} not found in {tar_path}")
                raw = fobj.read()
        else:
            raise ValueError(f"Invalid tar:// URI (missing offset/size or member): {ref_audio}")

        with tempfile.NamedTemporaryFile(suffix=ext, dir=shm_dir, delete=False) as tf_out:
            tf_out.write(raw)
            tmp_path = Path(tf_out.name)
        yield str(tmp_path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _infer_duration_factor(instruct: str) -> float:
    """Map emotion/pacing hints to IndexTTS-2.5 native `duration_factor` (<1.0 faster, >1.0 slower)."""
    low = instruct.lower()
    if any(k in low for k in ("急促", "赶时间", "语速偏快", "急切", "fast-paced", "rushed", "brisk", "urgent")):
        return 0.86
    if any(k in low for k in ("疲惫", "慵懒", "语速稍慢", "偏慢", "语速不快", "weary", "slower", "tired", "unhurried")):
        return 1.15
    if any(k in low for k in ("兴奋", "热情", "开心", "excited", "enthusiastic", "upbeat")):
        return 0.92
    return 1.0


def _load_indextts_model(
    model_path: str,
    cfg_path: Optional[str],
    indextts_repo: Optional[str],
    fp16: bool,
    device: str,
    use_qwen_emo: bool = True,
) -> tuple[Any, bool]:
    if indextts_repo:
        repo = Path(indextts_repo).resolve()
        if repo.exists() and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resolved_cfg = cfg_path or str(Path(model_path) / "config.yaml")

    # Try IndexTTS-2.5 first, then IndexTTS-2, then IndexTTS-1
    v25_candidates = (
        ("indextts.infer_v2_5", "IndexTTS2"),
        ("indextts.infer_v2_5", "IndexTTS2_5"),
        ("indextts.infer_v25", "IndexTTS2"),
    )
    for mod_name, cls_name in v25_candidates:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
        except Exception:
            continue
        init_params = set(inspect.signature(cls.__init__).parameters.keys())
        init_kwargs: dict[str, Any] = {"cfg_path": resolved_cfg, "model_dir": model_path}
        if "use_bf16" in init_params:
            init_kwargs["use_bf16"] = True
        elif "use_fp16" in init_params:
            init_kwargs["use_fp16"] = fp16
        if "use_qwen_emo" in init_params:
            init_kwargs["use_qwen_emo"] = use_qwen_emo
        if "device" in init_params:
            init_kwargs["device"] = device
        model = cls(**init_kwargs)
        return model, True

    try:
        from indextts.infer_v2 import IndexTTS2

        model = IndexTTS2(
            cfg_path=resolved_cfg,
            model_dir=model_path,
            use_fp16=fp16,
            device=device,
        )
        return model, True
    except Exception:
        from indextts.infer import IndexTTS

        model = IndexTTS(
            cfg_path=resolved_cfg,
            model_dir=model_path,
            is_fp16=fp16,
            device=device,
        )
        return model, False


def _build_app(
    model_path: str,
    mode: Literal["instruct_clone", "voice_clone"],
    cfg_path: Optional[str],
    indextts_repo: Optional[str],
    fp16: bool,
    device: str,
    emo_alpha: float,
    max_text_tokens_per_segment: int = 38,
    interval_silence: int = 180,
) -> FastAPI:
    print(f"[serve_indextts] Loading {model_path} (mode={mode}, fp16={fp16}) on {device} ...")
    model, is_v2 = _load_indextts_model(
        model_path=model_path,
        cfg_path=cfg_path,
        indextts_repo=indextts_repo,
        fp16=fp16,
        device=device,
        use_qwen_emo=(mode == "instruct_clone"),
    )
    infer_params = set(inspect.signature(model.infer).parameters.keys())
    print(
        f"[serve_indextts] Model ready (v2={is_v2}, mode={mode}, "
        f"max_text_tokens_per_segment={max_text_tokens_per_segment}, interval_silence={interval_silence}ms)."
    )

    infer_lock = threading.Lock()
    app = FastAPI(title="IndexTTS Local Worker")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": "indextts",
            "is_v2": is_v2,
            "mode": mode,
            "model_path": model_path,
        }

    @app.post("/tts")
    def synthesize(req: TTSRequest) -> Response:
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Empty text")
        if not req.ref_audio:
            raise HTTPException(status_code=400, detail="IndexTTS worker requires `ref_audio` in voice profile.")

        eff_mode = (req.mode or mode).strip().lower()
        instruct = (req.instruct or "").strip()

        shm_dir = "/dev/shm" if Path("/dev/shm").is_dir() else None
        tmp_path: Optional[Path] = None
        try:
            # Materialize reference audio & allocate RAM output path OUTSIDE infer_lock so the next
            # queued request finishes all I/O while the GPU is busy, keeping GPU utilization continuous.
            with tempfile.NamedTemporaryFile(suffix=".wav", dir=shm_dir, delete=False) as tf:
                tmp_path = Path(tf.name)

            with _materialize_ref_audio(req.ref_audio) as local_ref:
                kwargs: dict[str, Any] = {"text": text, "output_path": str(tmp_path)}
                if "spk_audio_prompt" in infer_params:
                    kwargs["spk_audio_prompt"] = local_ref
                elif "audio_prompt" in infer_params:
                    kwargs["audio_prompt"] = local_ref
                if "lang" in infer_params:
                    kwargs["lang"] = "EN" if req.language.strip().lower() in ("en", "english") else "ZH"
                # Prevent long single-segment GPT attention collapse (mid-sentence dead silence + gibberish)
                # by segmenting long 40~90 char replies at natural punctuation via IndexTTS's native segmenter.
                if "max_text_tokens_per_segment" in infer_params and max_text_tokens_per_segment > 0:
                    kwargs["max_text_tokens_per_segment"] = max_text_tokens_per_segment
                if "interval_silence" in infer_params and interval_silence >= 0:
                    kwargs["interval_silence"] = interval_silence

                if is_v2 and eff_mode == "instruct_clone" and instruct:
                    if "use_emo_text" in infer_params:
                        kwargs["use_emo_text"] = True
                    if "emo_text" in infer_params:
                        kwargs["emo_text"] = instruct
                    if "emo_alpha" in infer_params:
                        kwargs["emo_alpha"] = emo_alpha
                    if "duration_factor" in infer_params:
                        dur_factor = _infer_duration_factor(instruct)
                        if dur_factor != 1.0:
                            kwargs["duration_factor"] = dur_factor

                with infer_lock:
                    if req.seed is not None:
                        torch.manual_seed(req.seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(req.seed)
                    with torch.inference_mode():
                        model.infer(**kwargs)

            wav_bytes = tmp_path.read_bytes()
        except HTTPException:
            raise
        except Exception as exc:
            if _is_sticky_cuda_error(exc):
                print(
                    f"[serve_indextts] FATAL sticky CUDA error detected ({exc}); exiting so supervisor auto-respawns.",
                    file=sys.stderr,
                    flush=True,
                )
                threading.Timer(0.15, os._exit, args=(1,)).start()
            raise HTTPException(status_code=500, detail=f"IndexTTS inference failed: {exc}") from exc
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        return Response(content=wav_bytes, media_type="audio/wav")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local IndexTTS2/IndexTTS over HTTP (/tts + /health).")
    parser.add_argument("--model-path", required=True, help="Local directory of IndexTTS-2 checkpoint")
    parser.add_argument("--cfg-path", default=None, help="Optional config.yaml path (defaults to <model-path>/config.yaml)")
    parser.add_argument(
        "--mode",
        default="instruct_clone",
        choices=["instruct_clone", "voice_clone"],
        help="instruct_clone enables IndexTTS2 emo_text control alongside speaker cloning",
    )
    parser.add_argument("--indextts-repo", default=None, help="Optional path to local index-tts git repo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9030)
    parser.add_argument("--emo-alpha", type=float, default=0.75, help="Emotion strength (0.0~1.0) for IndexTTS2")
    parser.add_argument(
        "--max-text-tokens-per-segment",
        type=int,
        default=38,
        help="Max BPE text tokens per IndexTTS segment (default 38, prevents long-sentence silence/gibberish collapse)",
    )
    parser.add_argument(
        "--interval-silence",
        type=int,
        default=180,
        help="Inter-segment silence in ms when IndexTTS splits a long utterance (default 180)",
    )
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    args = parser.parse_args()

    app = _build_app(
        model_path=args.model_path,
        mode=args.mode,
        cfg_path=args.cfg_path,
        indextts_repo=args.indextts_repo,
        fp16=args.fp16,
        device=args.device,
        emo_alpha=args.emo_alpha,
        max_text_tokens_per_segment=args.max_text_tokens_per_segment,
        interval_silence=args.interval_silence,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
