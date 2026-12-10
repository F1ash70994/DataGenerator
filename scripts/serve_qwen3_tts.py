#!/usr/bin/env python3
"""Lightweight FastAPI serving wrapper for local Qwen3-TTS models on H200.

Supports all three Qwen3-TTS checkpoint variants:
  1) voice_design : /lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign
  2) voice_clone  : /lizhou/models/Qwen3-TTS-12Hz-1.7B-Base (recommended for locked multi-turn voices!)
  3) custom_voice : /lizhou/models/Qwen3-TTS-12Hz-1.7B-CustomVoice

Usage:
  CUDA_VISIBLE_DEVICES=1 python scripts/serve_qwen3_tts.py \
      --model-path /lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
      --mode voice_design \
      --port 9001
"""

from __future__ import annotations

import argparse
import io
import threading
from typing import Any, Literal, Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel


class TTSRequest(BaseModel):
    text: str
    language: str = "Chinese"
    speaker: Optional[str] = None
    instruct: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    seed: Optional[int] = None


def _build_app(model_path: str, mode: Literal["voice_design", "voice_clone", "custom_voice"], device: str) -> FastAPI:
    from qwen_tts import Qwen3TTSModel

    print(f"[serve_qwen3_tts] Loading {model_path} (mode={mode}) on {device} ...")
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map=device,
        dtype=torch.bfloat16,
    )
    print(f"[serve_qwen3_tts] Model ready on {device}.")

    infer_lock = threading.Lock()
    clone_prompt_cache: dict[tuple[str, str], Any] = {}

    app = FastAPI(title="Qwen3-TTS Local Worker")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "mode": mode, "model_path": model_path}

    @app.post("/tts")
    def synthesize(req: TTSRequest) -> Response:
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Empty text")

        with infer_lock:
            if req.seed is not None:
                torch.manual_seed(req.seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(req.seed)

            try:
                if mode == "voice_design":
                    instruct = req.instruct or "自然清晰、语速适中的日常口语声音"
                    wavs, sr = model.generate_voice_design(
                        text=text,
                        language=req.language,
                        instruct=instruct,
                    )
                elif mode == "voice_clone":
                    if not req.ref_audio:
                        raise HTTPException(
                            status_code=400,
                            detail="voice_clone mode requires `ref_audio` in voice profile.",
                        )
                    cache_key = (req.ref_audio, req.ref_text or "")
                    if cache_key not in clone_prompt_cache:
                        clone_prompt_cache[cache_key] = model.create_voice_clone_prompt(
                            ref_audio=req.ref_audio,
                            ref_text=req.ref_text or "",
                            x_vector_only_mode=(not bool(req.ref_text)),
                        )
                    wavs, sr = model.generate_voice_clone(
                        text=text,
                        language=req.language,
                        voice_clone_prompt=clone_prompt_cache[cache_key],
                    )
                elif mode == "custom_voice":
                    speaker = req.speaker or "Vivian"
                    kwargs: dict[str, Any] = {
                        "text": text,
                        "language": req.language,
                        "speaker": speaker,
                    }
                    if req.instruct:
                        kwargs["instruct"] = req.instruct
                    wavs, sr = model.generate_custom_voice(**kwargs)
                else:
                    raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"TTS inference failed: {exc}") from exc

        wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        wav_np = np.asarray(wav, dtype=np.float32)
        if wav_np.ndim == 2:
            wav_np = wav_np[0] if wav_np.shape[0] <= 2 else wav_np.mean(axis=1)

        buf = io.BytesIO()
        sf.write(buf, wav_np, int(sr), format="WAV", subtype="PCM_16")
        return Response(content=buf.getvalue(), media_type="audio/wav")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local Qwen3-TTS over HTTP.")
    parser.add_argument("--model-path", required=True, help="Local checkpoint path, e.g. /lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    parser.add_argument("--mode", required=True, choices=["voice_design", "voice_clone", "custom_voice"])
    parser.add_argument("--device", default="cuda:0", help="PyTorch device inside CUDA_VISIBLE_DEVICES")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9001)
    args = parser.parse_args()

    app = _build_app(model_path=args.model_path, mode=args.mode, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
