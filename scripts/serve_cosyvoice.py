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
import os
import re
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


def _patch_modelscope_offline_cache() -> None:
    """Short-circuit `modelscope.snapshot_download` to local cache when already present.

    `wetext` (imported by CosyVoice3) invokes `modelscope.snapshot_download("pengzhendong/wetext")`
    on every worker startup. When ModelScope rate-limits / returns HTTP 403 for unused language
    subfolders (e.g. `es/`), urllib3 retries stall each worker's startup by 3-5 minutes even though
    `zh/` and `en/` are already cached locally.
    """
    try:
        import modelscope  # type: ignore
        import modelscope.hub.snapshot_download as ms_sd  # type: ignore
    except Exception:
        return

    orig_fn = getattr(ms_sd, "snapshot_download", None) or getattr(modelscope, "snapshot_download", None)
    if orig_fn is None or getattr(orig_fn, "_datagen_offline_patched", False):
        return

    cache_roots: list[Path] = []
    for env_key in ("MODELSCOPE_CACHE", "MODELSCOPE_HUB_CACHE"):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = Path(val).expanduser()
            cache_roots.extend([p / "hub", p / "hub" / "models", p / "models", p])
    try:
        from modelscope.hub.file_download import get_cache_dir  # type: ignore

        ms_dir = Path(get_cache_dir()).expanduser()
        cache_roots.extend([ms_dir / "hub", ms_dir / "hub" / "models", ms_dir / "models", ms_dir])
    except Exception:
        pass
    home_ms = Path.home() / ".cache" / "modelscope"
    cache_roots.extend([home_ms / "hub", home_ms / "hub" / "models", home_ms / "models", home_ms])

    def _find_local_repo(model_id: str, cache_dir: Optional[str] = None) -> Optional[Path]:
        if not model_id:
            return None
        direct = Path(model_id)
        if direct.is_dir():
            return direct
        roots = list(cache_roots)
        if cache_dir:
            cd = Path(cache_dir).expanduser()
            roots = [cd / "hub", cd / "hub" / "models", cd / "models", cd] + roots
        rel = model_id.strip("/")
        seen: set[Path] = set()
        for root in roots:
            cand = root / rel
            if cand in seen:
                continue
            seen.add(cand)
            if not cand.is_dir():
                continue
            if rel.endswith("wetext"):
                if (cand / "zh").is_dir() and (cand / "en").is_dir():
                    return cand
            elif any(cand.iterdir()):
                return cand
        return None

    def _fast_snapshot_download(model_id: str = "", *args: Any, **kwargs: Any) -> str:
        mid = model_id or str(kwargs.get("model_id") or kwargs.get("repo_id") or "")
        local_dir = _find_local_repo(mid, cache_dir=kwargs.get("cache_dir"))
        if local_dir is not None:
            print(f"[serve_cosyvoice] Using local modelscope cache for {mid!r}: {local_dir}", flush=True)
            return str(local_dir)
        # Never stall 3-5 minutes downloading 30+ unused wetext languages (ar/de/es/fr/hu/...)
        # and hitting ModelScope HTTP 403 retries on every worker startup.
        if mid.strip("/").endswith("wetext") and os.environ.get("COSYVOICE_DOWNLOAD_WETEXT", "0") != "1":
            print(
                "[serve_cosyvoice] Local wetext cache lacks zh/; skipping online ModelScope download "
                "(set COSYVOICE_DOWNLOAD_WETEXT=1 to download zh/en only).",
                flush=True,
            )
            raise RuntimeError("Skipped online wetext ModelScope download in offline worker mode.")
        if mid.strip("/").endswith("wetext") and "allow_patterns" not in kwargs:
            kwargs["allow_patterns"] = ["zh/*", "en/*", "*.fst", "configuration.json"]
        return orig_fn(model_id, *args, **kwargs) if model_id else orig_fn(*args, **kwargs)

    setattr(_fast_snapshot_download, "_datagen_offline_patched", True)
    ms_sd.snapshot_download = _fast_snapshot_download
    modelscope.snapshot_download = _fast_snapshot_download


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

    _patch_modelscope_offline_cache()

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


def _normalize_cosyvoice_fallback_text(text: str) -> str:
    """Rewrite tricky ultra-short/hyphenated fillers (e.g. 'mm-hmm.') that trigger CosyVoice3 0-chunk failures."""
    s = text.strip()
    core = s.strip(" \t\r\n.,!?;:~'\"()[]")
    low = core.lower()
    punct = s[len(s.rstrip(".,!?")) :] if s and s[-1] in ".,!?" else ""
    if low in ("mm-hmm", "mm hmm", "mhm", "mhmm", "uh-huh", "uh huh"):
        return f"uh huh{punct or '.'}"
    if low in ("hmm", "hm", "umm", "um", "uh"):
        return f"um{punct or '.'}"
    # Replace intra-word hyphens (e.g., "well-known" / "uh-oh") with spaces on fallback
    s2 = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", s)
    return s2.strip() or s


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
        if arr.size > 0:
            parts.append(arr)
    if not parts:
        raise RuntimeError("CosyVoice returned zero audio chunks.")
    audio = np.concatenate(parts, axis=0)
    if audio.size == 0:
        raise RuntimeError("CosyVoice returned empty audio.")
    return audio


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

        def _run_once(
            cur_text: str,
            cur_mode: str,
            cur_instruct: str,
            cur_seed: Optional[int],
            prompt_in: Any,
        ) -> np.ndarray:
            if cur_seed is not None:
                torch.manual_seed(cur_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(cur_seed)
            with torch.inference_mode():
                if cur_mode == "cross_lingual":
                    tts_in = _format_v3_prompt_text(cur_text) if is_v3 else cur_text
                    out_iter = model.inference_cross_lingual(tts_in, prompt_in, stream=False)
                elif cur_mode == "instruct_clone" and cur_instruct and hasattr(model, "inference_instruct2"):
                    inst_in = _format_v3_instruct(cur_instruct) if is_v3 else cur_instruct
                    out_iter = model.inference_instruct2(cur_text, inst_in, prompt_in, stream=False)
                elif req.ref_text and hasattr(model, "inference_zero_shot"):
                    ref_txt_in = _format_v3_prompt_text(req.ref_text) if is_v3 else req.ref_text
                    out_iter = model.inference_zero_shot(cur_text, ref_txt_in, prompt_in, stream=False)
                elif hasattr(model, "inference_cross_lingual"):
                    tts_in = _format_v3_prompt_text(cur_text) if is_v3 else cur_text
                    out_iter = model.inference_cross_lingual(tts_in, prompt_in, stream=False)
                else:
                    raise RuntimeError("Loaded CosyVoice model exposes no compatible inference method.")
                return _collect_audio(out_iter)

        try:
            # Materialize reference audio from NFS/tar OUTSIDE infer_lock so the next queued request
            # finishes disk I/O in parallel while the GPU is busy with the current utterance.
            with (_materialize_ref_audio(req.ref_audio) if is_v3 else contextlib.nullcontext(None)) as v3_path:
                with infer_lock:
                    prompt_in = v3_path if is_v3 else _get_prompt_tensor(req.ref_audio)
                    try:
                        wav = _run_once(text, eff_mode, instruct, req.seed, prompt_in)
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as first_exc:
                        alt_text = _normalize_cosyvoice_fallback_text(text)
                        fallback_attempts: list[tuple[str, str, Optional[int]]] = []
                        if hasattr(model, "inference_cross_lingual"):
                            fallback_attempts.append(
                                (alt_text, "cross_lingual", (req.seed + 1009) if req.seed is not None else None)
                            )
                        if req.ref_text and hasattr(model, "inference_zero_shot"):
                            fallback_attempts.append(
                                (alt_text, "zero_shot", (req.seed + 2027) if req.seed is not None else None)
                            )
                        wav = None
                        last_exc: Exception = first_exc
                        for fb_text, fb_mode, fb_seed in fallback_attempts:
                            try:
                                wav = _run_once(fb_text, fb_mode, "", fb_seed, prompt_in)
                                print(
                                    f"[serve_cosyvoice] Recovered via fallback (mode={fb_mode}, "
                                    f"text={text[:32]!r}->{fb_text[:32]!r}) after: {first_exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                break
                            except torch.cuda.OutOfMemoryError:
                                raise
                            except Exception as fb_exc:
                                last_exc = fb_exc
                        if wav is None:
                            raise last_exc
        except HTTPException:
            raise
        except Exception as exc:
            print(
                f"[serve_cosyvoice] ERROR (mode={eff_mode}, voice={req.voice_id}, text={text[:48]!r}): {exc}",
                file=sys.stderr,
                flush=True,
            )
            if _is_sticky_cuda_error(exc):
                print(
                    "[serve_cosyvoice] FATAL sticky CUDA error detected; exiting so supervisor auto-respawns.",
                    file=sys.stderr,
                    flush=True,
                )
                threading.Timer(0.15, os._exit, args=(1,)).start()
            raise HTTPException(
                status_code=500,
                detail=f"CosyVoice inference failed (mode={eff_mode}, text={text[:32]!r}): {exc}",
            ) from exc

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
