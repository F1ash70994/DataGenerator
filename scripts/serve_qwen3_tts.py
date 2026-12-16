#!/usr/bin/env python3
"""High-throughput FastAPI serving wrapper for local Qwen3-TTS models.

Features:
  - Dynamic micro-batching (groups concurrent /tts requests arriving within `--batch-wait-ms`
    up to `--max-batch-size` into a single GPU forward pass, with automatic fallback).
  - Auto-selects fastest available Attention backend (`flash_attention_2` -> `sdpa` -> default)
    plus `torch.inference_mode()` and TF32 matmul acceleration.
  - Supports all three Qwen3-TTS checkpoint variants:
      1) voice_design : Qwen3-TTS-12Hz-1.7B-VoiceDesign
      2) voice_clone  : Qwen3-TTS-12Hz-1.7B-Base (recommended for locked multi-turn voices)
      3) custom_voice : Qwen3-TTS-12Hz-1.7B-CustomVoice

Usage:
  CUDA_VISIBLE_DEVICES=2 ./envs/datagen/bin/python scripts/serve_qwen3_tts.py \
      --model-path /mnt/yanshuchang/lizhou/models/Qwen3-TTS-12Hz-1.7B-Base \
      --mode voice_clone \
      --max-batch-size 6 \
      --port 9001
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

logger = logging.getLogger("serve_qwen3_tts")


class TTSRequest(BaseModel):
    text: str
    language: str = "Chinese"
    speaker: Optional[str] = None
    instruct: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    seed: Optional[int] = None


@dataclass
class _PendingJob:
    req: TTSRequest
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[bytes]


def _load_tts_model(model_path: str, device: str) -> tuple[Any, str]:
    from qwen_tts import Qwen3TTSModel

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
            "device_map": device,
            "dtype": torch.bfloat16,
        }
        if attn_impl is not None:
            kwargs["attn_implementation"] = attn_impl
        try:
            model = Qwen3TTSModel.from_pretrained(model_path, **kwargs)
            return model, (attn_impl or "default")
        except Exception as exc:
            last_err = exc
            print(f"[serve_qwen3_tts] attn_implementation={attn_impl} unavailable ({exc}), trying fallback...")

    raise RuntimeError(f"Failed to load Qwen3-TTS from {model_path}: {last_err}")


def _encode_wav_pcm16(wav: Any, sr: int) -> bytes:
    wav_np = np.asarray(wav, dtype=np.float32)
    if wav_np.ndim == 2:
        wav_np = wav_np[0] if wav_np.shape[0] <= 2 else wav_np.mean(axis=1)
    buf = io.BytesIO()
    sf.write(buf, wav_np, int(sr), format="WAV", subtype="PCM_16")
    return buf.getvalue()


class _TTSBatchEngine:
    """Background GPU thread that micro-batches concurrent /tts requests cleanly."""

    def __init__(
        self,
        model: Any,
        mode: Literal["voice_design", "voice_clone", "custom_voice"],
        max_batch_size: int = 6,
        batch_wait_ms: float = 35.0,
    ) -> None:
        self.model = model
        self.mode = mode
        self.max_batch_size = max(1, max_batch_size)
        self.batch_wait_s = max(0.0, batch_wait_ms / 1000.0)
        self._clone_prompt_cache: dict[tuple[str, str], Any] = {}
        self._mixed_clone_batch_ok = True
        self._cond = threading.Condition()
        self._queue: deque[_PendingJob] = deque()
        self._stop = False
        self._thread = threading.Thread(target=self._worker_loop, name="qwen3_tts_batcher", daemon=True)
        self._thread.start()

    async def submit(self, req: TTSRequest) -> bytes:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bytes] = loop.create_future()
        job = _PendingJob(req=req, loop=loop, future=fut)
        with self._cond:
            self._queue.append(job)
            self._cond.notify()
        return await fut

    def _get_clone_prompt(self, ref_audio: str, ref_text: str) -> Any:
        key = (ref_audio, ref_text)
        if key not in self._clone_prompt_cache:
            with torch.inference_mode():
                self._clone_prompt_cache[key] = self.model.create_voice_clone_prompt(
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    x_vector_only_mode=(not bool(ref_text)),
                )
        return self._clone_prompt_cache[key]

    @staticmethod
    def _set_result(job: _PendingJob, data: bytes) -> None:
        if not job.future.done():
            job.loop.call_soon_threadsafe(job.future.set_result, data)

    @staticmethod
    def _set_exception(job: _PendingJob, exc: Exception) -> None:
        if not job.future.done():
            job.loop.call_soon_threadsafe(job.future.set_exception, exc)

    def _infer_single(self, req: TTSRequest) -> bytes:
        text = req.text.strip()
        if req.seed is not None:
            torch.manual_seed(req.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(req.seed)

        with torch.inference_mode():
            if self.mode == "voice_design":
                instruct = req.instruct or "自然清晰、语速适中的日常口语声音"
                wavs, sr = self.model.generate_voice_design(
                    text=text,
                    language=req.language,
                    instruct=instruct,
                )
            elif self.mode == "voice_clone":
                if not req.ref_audio:
                    raise ValueError("voice_clone mode requires `ref_audio` in voice profile.")
                prompt = self._get_clone_prompt(req.ref_audio, req.ref_text or "")
                wavs, sr = self.model.generate_voice_clone(
                    text=text,
                    language=req.language,
                    voice_clone_prompt=prompt,
                )
            elif self.mode == "custom_voice":
                speaker = req.speaker or "Vivian"
                kwargs: dict[str, Any] = {
                    "text": text,
                    "language": req.language,
                    "speaker": speaker,
                }
                if req.instruct:
                    kwargs["instruct"] = req.instruct
                wavs, sr = self.model.generate_custom_voice(**kwargs)
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")

        wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        return _encode_wav_pcm16(wav, int(sr))

    def _infer_batch(self, batch: list[_PendingJob]) -> list[bytes]:
        texts = [j.req.text.strip() for j in batch]
        langs = [j.req.language for j in batch]

        with torch.inference_mode():
            if self.mode == "voice_design":
                instructs = [j.req.instruct or "自然清晰、语速适中的日常口语声音" for j in batch]
                wavs, sr = self.model.generate_voice_design(
                    text=texts,
                    language=langs,
                    instruct=instructs,
                )
            elif self.mode == "voice_clone":
                for j in batch:
                    if not j.req.ref_audio:
                        raise ValueError("voice_clone mode requires `ref_audio` in voice profile.")
                prompts = [self._get_clone_prompt(j.req.ref_audio or "", j.req.ref_text or "") for j in batch]
                flat_prompts = [p[0] if isinstance(p, list) and len(p) == 1 else p for p in prompts]
                wavs, sr = self.model.generate_voice_clone(
                    text=texts,
                    language=langs,
                    voice_clone_prompt=flat_prompts,
                )
            elif self.mode == "custom_voice":
                speakers = [j.req.speaker or "Vivian" for j in batch]
                kwargs: dict[str, Any] = {
                    "text": texts,
                    "language": langs,
                    "speaker": speakers,
                }
                if any(j.req.instruct for j in batch):
                    kwargs["instruct"] = [j.req.instruct or "" for j in batch]
                wavs, sr = self.model.generate_custom_voice(**kwargs)
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")

        if not isinstance(wavs, (list, tuple)) or len(wavs) != len(batch):
            raise RuntimeError(f"Unexpected batched output size: expected {len(batch)}, got {type(wavs)}")

        return [_encode_wav_pcm16(w, int(sr)) for w in wavs]

    def _process_group(self, group: list[_PendingJob]) -> None:
        if len(group) == 1 or any(j.req.seed is not None for j in group):
            for job in group:
                try:
                    self._set_result(job, self._infer_single(job.req))
                except Exception as exc:
                    self._set_exception(job, exc)
            return

        # If mixed-speaker voice_clone batching isn't supported by the installed qwen-tts build,
        # automatically sub-group by voice so same-voice requests still batch cleanly.
        if self.mode == "voice_clone" and not self._mixed_clone_batch_ok:
            by_voice: dict[tuple[str, str], list[_PendingJob]] = {}
            for job in group:
                key = (job.req.ref_audio or "", job.req.ref_text or "")
                by_voice.setdefault(key, []).append(job)
            if len(by_voice) > 1:
                for sub in by_voice.values():
                    self._process_group(sub)
                return

        try:
            outputs = self._infer_batch(group)
            for job, wav_bytes in zip(group, outputs):
                self._set_result(job, wav_bytes)
        except Exception as batch_exc:
            if self.mode == "voice_clone":
                unique_voices = {(j.req.ref_audio or "", j.req.ref_text or "") for j in group}
                if len(unique_voices) > 1 and self._mixed_clone_batch_ok:
                    self._mixed_clone_batch_ok = False
                    print(
                        f"[serve_qwen3_tts] Mixed-voice batch failed ({batch_exc}); "
                        "switching to same-voice micro-batching + safe fallback."
                    )
            else:
                print(f"[serve_qwen3_tts] Batch inference failed ({batch_exc}); falling back to single-item.")

            for job in group:
                try:
                    self._set_result(job, self._infer_single(job.req))
                except Exception as exc:
                    self._set_exception(job, exc)

    def _collect_batch(self) -> list[_PendingJob]:
        with self._cond:
            while not self._queue and not self._stop:
                self._cond.wait()
            if self._stop and not self._queue:
                return []

            batch = [self._queue.popleft()]
            if self.max_batch_size <= 1 or batch[0].req.seed is not None:
                return batch

            deadline = time.monotonic() + self.batch_wait_s
            while len(batch) < self.max_batch_size:
                if self._queue:
                    if self._queue[0].req.seed is not None:
                        break
                    batch.append(self._queue.popleft())
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            return batch

    def _worker_loop(self) -> None:
        while not self._stop:
            batch = self._collect_batch()
            if not batch:
                continue
            self._process_group(batch)


def _build_app(
    model_path: str,
    mode: Literal["voice_design", "voice_clone", "custom_voice"],
    device: str,
    max_batch_size: int = 6,
    batch_wait_ms: float = 35.0,
) -> FastAPI:
    print(
        f"[serve_qwen3_tts] Loading {model_path} (mode={mode}, max_batch_size={max_batch_size}) on {device} ..."
    )
    model, attn_impl = _load_tts_model(model_path, device)
    print(f"[serve_qwen3_tts] Model ready on {device} (attn={attn_impl}, max_batch_size={max_batch_size}).")

    engine = _TTSBatchEngine(
        model=model,
        mode=mode,
        max_batch_size=max_batch_size,
        batch_wait_ms=batch_wait_ms,
    )

    app = FastAPI(title="Qwen3-TTS Local Worker")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": mode,
            "model_path": model_path,
            "attn_implementation": attn_impl,
            "max_batch_size": max_batch_size,
        }

    @app.post("/tts")
    async def synthesize(req: TTSRequest) -> Response:
        if not req.text.strip():
            raise HTTPException(status_code=400, detail="Empty text")
        if mode == "voice_clone" and not req.ref_audio:
            raise HTTPException(
                status_code=400,
                detail="voice_clone mode requires `ref_audio` in voice profile.",
            )
        try:
            wav_bytes = await engine.submit(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"TTS inference failed: {exc}") from exc

        return Response(content=wav_bytes, media_type="audio/wav")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local Qwen3-TTS over HTTP with dynamic micro-batching.")
    parser.add_argument("--model-path", required=True, help="Local checkpoint path, e.g. Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--mode", required=True, choices=["voice_design", "voice_clone", "custom_voice"])
    parser.add_argument("--device", default="cuda:0", help="PyTorch device inside CUDA_VISIBLE_DEVICES")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--max-batch-size", type=int, default=6, help="Max concurrent requests batched per GPU step")
    parser.add_argument("--batch-wait-ms", type=float, default=35.0, help="Micro-batching coalesce window in ms")
    args = parser.parse_args()

    app = _build_app(
        model_path=args.model_path,
        mode=args.mode,
        device=args.device,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
