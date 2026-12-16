#!/usr/bin/env python3
"""Lightweight FastAPI serving wrapper for local Qwen3-ForcedAligner-0.6B.

Provides exact word/character millisecond timestamps for Full-Duplex barge-in cutoffs,
ensuring `actual_spoken_text` matches the truncated WAV audio 100%.

Install in an isolated venv (avoids transformers version conflict with qwen-tts):
  uv venv --python 3.11 envs/aligner
  uv pip install --python envs/aligner/bin/python qwen-asr fastapi uvicorn soundfile

Usage:
  CUDA_VISIBLE_DEVICES=2 ./envs/aligner/bin/python scripts/serve_aligner.py \
      --model-path /mnt/yanshuchang/lizhou/models/Qwen3-ForcedAligner-0.6B \
      --device cuda:0 \
      --port 9100
"""

from __future__ import annotations

import argparse
import base64
import io
import threading
from typing import Any

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class AlignRequest(BaseModel):
    audio_base64: str
    text: str
    language: str = "zh"


def _normalize_language(lang: str) -> str:
    low = lang.strip().lower()
    if low in ("zh", "cn", "chinese", "mandarin"):
        return "Chinese"
    if low in ("en", "eng", "english"):
        return "English"
    return lang


def _load_aligner_model(model_path: str, device: str) -> tuple[Any, str]:
    from qwen_asr import Qwen3ForcedAligner

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    candidates: list[str | None] = []
    try:
        import flash_attn  # noqa: F401

        candidates.append("flash_attention_2")
    except Exception:
        pass
    candidates.extend(["sdpa", None])

    last_err: Exception | None = None
    for attn_impl in candidates:
        kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "device_map": device,
        }
        if attn_impl is not None:
            kwargs["attn_implementation"] = attn_impl
        try:
            model = Qwen3ForcedAligner.from_pretrained(model_path, **kwargs)
            return model, (attn_impl or "default")
        except Exception as exc:
            last_err = exc
            print(f"[serve_aligner] attn_implementation={attn_impl} unavailable ({exc}), trying fallback...")

    raise RuntimeError(f"Failed to load Qwen3-ForcedAligner from {model_path}: {last_err}")


def _build_app(model_path: str, device: str) -> FastAPI:
    print(f"[serve_aligner] Loading {model_path} on {device} ...")
    model, attn_impl = _load_aligner_model(model_path, device)
    print(f"[serve_aligner] Model ready on {device} (attn={attn_impl}).")

    infer_lock = threading.Lock()
    app = FastAPI(title="Qwen3-ForcedAligner Local Worker")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_path": model_path, "attn_implementation": attn_impl}

    @app.post("/align")
    def align(req: AlignRequest) -> dict[str, Any]:
        text = req.text.strip()
        if not text:
            return {"timestamps": []}

        try:
            wav_bytes = base64.b64decode(req.audio_base64)
            wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid audio_base64 WAV: {exc}") from exc

        wav_np = np.asarray(wav, dtype=np.float32)
        if wav_np.ndim == 2:
            wav_np = wav_np.mean(axis=1)

        lang_name = _normalize_language(req.language)

        with infer_lock:
            try:
                with torch.inference_mode():
                    results = model.align(
                        audio=(wav_np, int(sr)),
                        text=text,
                        language=lang_name,
                    )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Forced alignment failed: {exc}") from exc

        items = results[0] if results else []
        timestamps: list[dict[str, Any]] = []
        for item in items:
            tok = str(getattr(item, "text", "")).strip()
            if not tok:
                continue
            t0 = max(0, int(round(float(getattr(item, "start_time", 0.0)) * 1000.0)))
            t1 = max(t0 + 1, int(round(float(getattr(item, "end_time", 0.0)) * 1000.0)))
            timestamps.append({"text": tok, "start_ms": t0, "end_ms": t1})

        return {"timestamps": timestamps}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local Qwen3-ForcedAligner-0.6B over HTTP.")
    parser.add_argument("--model-path", required=True, help="Local path to Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device inside CUDA_VISIBLE_DEVICES")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    args = parser.parse_args()

    app = _build_app(model_path=args.model_path, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
