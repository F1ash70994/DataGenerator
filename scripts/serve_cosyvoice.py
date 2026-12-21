#!/usr/bin/env python3
"""FastAPI serving wrapper for local CosyVoice2 / CosyVoice3 models.

Speaks the exact same `/health` + `POST /tts` protocol as `serve_qwen3_tts.py`,
so ElasticServiceSupervisor and Qwen3TTSProvider can manage and load-balance
CosyVoice workers seamlessly alongside Qwen3-TTS on shared H200 GPUs.

Key capability:
  - `instruct_clone` (default): combines `ref_audio` voice cloning WITH natural-language
    emotion / pace / dialect instruction (`inference_instruct2`), solving the limitation
    of pure voice-clone models that ignore emotion instructions!
  - `zero_shot`: high-fidelity zero-shot voice cloning (`inference_zero_shot`).
  - `cross_lingual`: cross-lingual voice cloning (`inference_cross_lingual`).

Usage:
  CUDA_VISIBLE_DEVICES=2 ./envs/cosyvoice/bin/python scripts/serve_cosyvoice.py \
      --model-path /mnt/yanshuchang/lizhou/models/CosyVoice2-0.5B \
      --cosyvoice-repo /mnt/yanshuchang/lizhou/repos/CosyVoice \
      --mode instruct_clone \
      --port 9020
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import sys
import tarfile
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, Literal, Optional
from urllib.parse import parse_qs, unquote, urlparse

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
    voice_id: Optional[str] = None
    gender: Optional[str] = None
    mode: Optional[str] = None
    instruct: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    seed: Optional[int] = None


def _encode_wav_pcm16(wav: Any, sr: int) -> bytes:
    if isinstance(wav, torch.Tensor):
        wav_np = wav.detach().cpu().float().numpy()
    else:
        wav_np = np.asarray(wav, dtype=np.float32)
    if wav_np.ndim == 2:
        wav_np = wav_np[0] if wav_np.shape[0] <= 2 else wav_np.mean(axis=1)
    wav_np = np.clip(wav_np, -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, wav_np, int(sr), format="WAV", subtype="PCM_16")
    return buf.getvalue()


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


def _load_prompt_16k(ref_audio: str) -> torch.Tensor:
    with _materialize_ref_audio(ref_audio) as local_ref:
        try:
            wav, sr = sf.read(local_ref, dtype="float32", always_2d=False)
            arr = np.asarray(wav, dtype=np.float32)
        except Exception:
            import torchaudio

            t_wav, sr = torchaudio.load(local_ref)
            arr = t_wav.mean(dim=0).cpu().float().numpy()
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if int(sr) != 16000:
        try:
            from scipy.signal import resample_poly

            g = math.gcd(int(sr), 16000)
            arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
        except Exception:
            new_len = max(1, int(round(len(arr) * 16000.0 / float(sr))))
            x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0)


def _load_cosyvoice_model(
    model_path: str,
    cosyvoice_repo: Optional[str],
    fp16: bool,
    load_jit: bool,
    load_trt: bool,
) -> Any:
    if cosyvoice_repo:
        repo = Path(cosyvoice_repo).resolve()
        for p in (repo, repo / "third_party" / "Matcha-TTS"):
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    try:
        from cosyvoice.cli.cosyvoice import AutoModel

        return AutoModel(model_dir=model_path)
    except ImportError:
        pass
    except Exception as exc:
        print(f"[serve_cosyvoice] AutoModel(model_dir=...) failed ({exc}); trying CosyVoice2 fallback...")

    from cosyvoice.cli.cosyvoice import CosyVoice2

    return CosyVoice2(
        model_path,
        load_jit=load_jit,
        load_trt=load_trt,
        fp16=fp16,
    )


def _collect_audio(chunks: Any) -> np.ndarray:
    parts: list[np.ndarray] = []
    for item in chunks:
        speech = item["tts_speech"] if isinstance(item, dict) else item
        if isinstance(speech, torch.Tensor):
            arr = speech.detach().cpu().float().numpy()
        else:
            arr = np.asarray(speech, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[0] if arr.shape[0] <= 2 else arr.mean(axis=1)
        parts.append(arr)
    if not parts:
        raise RuntimeError("CosyVoice returned zero audio chunks.")
    return np.concatenate(parts, axis=0)


def _build_app(
    model_path: str,
    mode: Literal["instruct_clone", "zero_shot", "cross_lingual"],
    cosyvoice_repo: Optional[str],
    fp16: bool,
    load_jit: bool,
    load_trt: bool,
) -> FastAPI:
    print(f"[serve_cosyvoice] Loading {model_path} (mode={mode}, fp16={fp16}) ...")
    model = _load_cosyvoice_model(
        model_path=model_path,
        cosyvoice_repo=cosyvoice_repo,
        fp16=fp16,
        load_jit=load_jit,
        load_trt=load_trt,
    )
    is_v3 = "cosyvoice3" in Path(model_path).name.lower() or "cosyvoice3" in type(model).__name__.lower()
    sample_rate = int(getattr(model, "sample_rate", 24000))
    print(f"[serve_cosyvoice] Model ready (sr={sample_rate}, mode={mode}, is_v3={is_v3}).")

    def _format_v3_instruct(raw_instruct: str) -> str:
        s = raw_instruct.strip()
        if "<|endofprompt|>" in s:
            return s
        prefix = "You are a helpful assistant. " if not s.lower().startswith("you are a helpful assistant") else ""
        return f"{prefix}{s}<|endofprompt|>"

    def _format_v3_prompt_text(raw_ref_text: str) -> str:
        s = raw_ref_text.strip()
        if "<|endofprompt|>" in s:
            return s
        return f"You are a helpful assistant.<|endofprompt|>{s}"

    infer_lock = threading.Lock()
    prompt_cache_size = 512
    prompt_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

    def _get_prompt_tensor(ref_audio: str) -> torch.Tensor:
        cached = prompt_cache.get(ref_audio)
        if cached is not None:
            prompt_cache.move_to_end(ref_audio)
            return cached
        tensor = _load_prompt_16k(ref_audio)
        prompt_cache[ref_audio] = tensor
        prompt_cache.move_to_end(ref_audio)
        while len(prompt_cache) > prompt_cache_size:
            prompt_cache.popitem(last=False)
        return tensor

    app = FastAPI(title="CosyVoice Local Worker")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": "cosyvoice",
            "mode": mode,
            "model_path": model_path,
            "sample_rate": sample_rate,
        }

    @app.post("/tts")
    def synthesize(req: TTSRequest) -> Response:
        text = req.text.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Empty text")
        if not req.ref_audio:
            raise HTTPException(status_code=400, detail="CosyVoice worker requires `ref_audio` in voice profile.")

        eff_mode = (req.mode or mode).strip().lower()
        instruct = (req.instruct or "").strip()

        with infer_lock:
            try:
                if req.seed is not None:
                    torch.manual_seed(req.seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(req.seed)

                with (_materialize_ref_audio(req.ref_audio) if is_v3 else contextlib.nullcontext(None)) as v3_path:
                    prompt_in = v3_path if is_v3 else _get_prompt_tensor(req.ref_audio)
                    with torch.inference_mode():
                        if eff_mode == "cross_lingual":
                            tts_in = _format_v3_prompt_text(text) if is_v3 else text
                            out_iter = model.inference_cross_lingual(tts_in, prompt_in, stream=False)
                        elif eff_mode == "instruct_clone" and instruct and hasattr(model, "inference_instruct2"):
                            inst_in = _format_v3_instruct(instruct) if is_v3 else instruct
                            out_iter = model.inference_instruct2(text, inst_in, prompt_in, stream=False)
                        elif req.ref_text and hasattr(model, "inference_zero_shot"):
                            ref_txt_in = _format_v3_prompt_text(req.ref_text) if is_v3 else req.ref_text
                            out_iter = model.inference_zero_shot(text, ref_txt_in, prompt_in, stream=False)
                        elif hasattr(model, "inference_cross_lingual"):
                            tts_in = _format_v3_prompt_text(text) if is_v3 else text
                            out_iter = model.inference_cross_lingual(tts_in, prompt_in, stream=False)
                        else:
                            raise RuntimeError("Loaded CosyVoice model exposes no compatible inference method.")
                        wav = _collect_audio(out_iter)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"CosyVoice inference failed: {exc}") from exc

        return Response(content=_encode_wav_pcm16(wav, sample_rate), media_type="audio/wav")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local CosyVoice2/3 over HTTP (/tts + /health).")
    parser.add_argument("--model-path", required=True, help="Local path to CosyVoice2-0.5B or CosyVoice3 checkpoint")
    parser.add_argument(
        "--mode",
        default="instruct_clone",
        choices=["instruct_clone", "zero_shot", "cross_lingual"],
        help="instruct_clone combines ref_audio cloning with emotion/style instruct",
    )
    parser.add_argument("--cosyvoice-repo", default=None, help="Optional path to local CosyVoice git repo")
    parser.add_argument("--device", default="cuda:0", help="Unused (controlled via CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9020)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.add_argument("--load-jit", action="store_true", default=False)
    parser.add_argument("--load-trt", action="store_true", default=False)
    args = parser.parse_args()

    app = _build_app(
        model_path=args.model_path,
        mode=args.mode,
        cosyvoice_repo=args.cosyvoice_repo,
        fp16=args.fp16,
        load_jit=args.load_jit,
        load_trt=args.load_trt,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
