from __future__ import annotations

import io
import math
import os
import random
import wave
from pathlib import Path

import numpy as np

try:
    import soundfile as _sf
except ImportError:  # pragma: no cover
    _sf = None

try:
    from scipy.signal import resample_poly as _resample_poly
except ImportError:  # pragma: no cover
    _resample_poly = None


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def rms_dbfs(samples: np.ndarray, eps: float = 1e-8) -> float:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(arr * arr) + eps * eps))
    return float(20.0 * math.log10(max(rms, eps)))


def normalize_rms(samples: np.ndarray, target_dbfs: float = -20.0, peak_ceiling: float = 0.95) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    cur_db = rms_dbfs(arr)
    if cur_db <= -90.0:
        return arr.copy()
    gain = db_to_linear(target_dbfs - cur_db)
    out = arr * gain
    peak = float(np.max(np.abs(out)))
    if peak > peak_ceiling and peak > 0:
        out = out * (peak_ceiling / peak)
    return out.astype(np.float32)


def soft_limit(samples: np.ndarray, ceiling: float = 0.98) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak <= ceiling or peak <= 0:
        return arr
    return (arr * (ceiling / peak)).astype(np.float32)


def resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if orig_sr == target_sr or arr.size == 0:
        return arr.copy()
    if _resample_poly is not None:
        g = math.gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        return _resample_poly(arr, up, down, axis=0).astype(np.float32)

    # Pure-NumPy fallback when scipy is not installed
    new_len = max(1, int(round(arr.shape[0] * target_sr / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    if arr.ndim == 1:
        return np.interp(x_new, x_old, arr).astype(np.float32)
    cols = [np.interp(x_new, x_old, arr[:, c]) for c in range(arr.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def trim_silence(
    samples: np.ndarray,
    sample_rate: int,
    threshold: float = 0.006,
    pad_ms: int = 25,
) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        energy = np.max(np.abs(arr), axis=1)
    else:
        energy = np.abs(arr)
    idx = np.where(energy >= threshold)[0]
    if len(idx) == 0:
        return arr.copy()
    pad = int(sample_rate * pad_ms / 1000.0)
    start = max(0, int(idx[0]) - pad)
    end = min(len(arr), int(idx[-1]) + 1 + pad)
    return arr[start:end].copy()


def apply_fade(
    samples: np.ndarray,
    sample_rate: int,
    fade_in_ms: int = 0,
    fade_out_ms: int = 0,
) -> np.ndarray:
    out = np.asarray(samples, dtype=np.float32).copy()
    n = out.shape[0]
    if n == 0:
        return out

    if fade_in_ms > 0:
        k = min(n, int(round(sample_rate * fade_in_ms / 1000.0)))
        if k > 1:
            # Smooth raised-cosine fade-in
            ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, k, dtype=np.float32)))).astype(np.float32)
            if out.ndim == 2:
                out[:k] *= ramp[:, None]
            else:
                out[:k] *= ramp

    if fade_out_ms > 0:
        k = min(n, int(round(sample_rate * fade_out_ms / 1000.0)))
        if k > 1:
            # Smooth raised-cosine fade-out (click-free barge-in stop)
            ramp = (0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, k, dtype=np.float32)))).astype(np.float32)
            if out.ndim == 2:
                out[-k:] *= ramp[:, None]
            else:
                out[-k:] *= ramp

    return out


def cut_with_fade_out(
    samples: np.ndarray,
    sample_rate: int,
    cutoff_ms: int,
    fade_out_ms: int = 60,
) -> np.ndarray:
    """Truncate waveform at `cutoff_ms` and apply a smooth raised-cosine fade-out."""
    arr = np.asarray(samples, dtype=np.float32)
    cut_samples = max(1, min(len(arr), int(round(sample_rate * cutoff_ms / 1000.0))))
    sliced = arr[:cut_samples].copy()
    return apply_fade(sliced, sample_rate, fade_out_ms=fade_out_ms)


def _pinkish_noise(n_samples: int, rng: random.Random) -> np.ndarray:
    """Generate low-frequency-tilted room-like ambient noise using NumPy only."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    white = np_rng.standard_normal(n_samples).astype(np.float32)
    # Simple 1-pole low-pass + multi-scale smoothing approximates indoor room tone
    kernel = np.array([0.08, 0.14, 0.22, 0.24, 0.16, 0.10, 0.06], dtype=np.float32)
    shaped = np.convolve(white, kernel, mode="same").astype(np.float32)
    return shaped


def generate_ambient_noise(
    n_samples: int,
    sample_rate: int,
    target_dbfs: float,
    rng: random.Random,
    noise_dir: str | None = None,
) -> np.ndarray:
    """Produce continuous non-zero ambient floor (from noise_dir WAVs if available, else room tone)."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    noise: np.ndarray | None = None
    if noise_dir:
        wavs = sorted(Path(noise_dir).glob("*.wav"))
        if wavs:
            chosen = rng.choice(wavs)
            raw, sr = load_wav(chosen)
            if raw.ndim == 2:
                raw = raw.mean(axis=1)
            raw = resample(raw, sr, sample_rate)
            if len(raw) > 0:
                if len(raw) < n_samples:
                    reps = (n_samples // len(raw)) + 1
                    raw = np.tile(raw, reps)
                max_offset = max(0, len(raw) - n_samples)
                off = rng.randint(0, max_offset) if max_offset > 0 else 0
                noise = raw[off : off + n_samples].astype(np.float32)

    if noise is None:
        noise = _pinkish_noise(n_samples, rng)

    return normalize_rms(noise, target_dbfs=target_dbfs, peak_ceiling=0.3)


def generate_transient_noise(
    duration_ms: int,
    sample_rate: int,
    target_dbfs: float,
    rng: random.Random,
    noise_dir: str | None = None,
) -> np.ndarray:
    """Produce a short non-speech burst (cough/rustle/tap proxy) for interference negative samples."""
    n_samples = max(1, int(round(sample_rate * duration_ms / 1000.0)))
    base = generate_ambient_noise(n_samples, sample_rate, target_dbfs=target_dbfs, rng=rng, noise_dir=noise_dir)
    # Shape with a sharp attack and decay envelope like a real transient sound
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    env = np.maximum(0.0, np.sin(math.pi * t)) ** 1.5
    shaped = base * env
    return normalize_rms(shaped, target_dbfs=target_dbfs, peak_ceiling=0.6)


def apply_aec_echo_leakage(
    user_track: np.ndarray,
    assistant_track: np.ndarray,
    sample_rate: int,
    attenuation_db: float = 22.0,
    delay_ms: int = 35,
) -> np.ndarray:
    """Simulate imperfect speakerphone AEC residual leaking Assistant audio into User microphone."""
    n = len(user_track)
    if n == 0 or len(assistant_track) == 0:
        return user_track.copy()

    asst = assistant_track[:n].astype(np.float32)
    if len(asst) < n:
        asst = np.pad(asst, (0, n - len(asst)))

    # Mild low-pass (speaker + room coloration)
    lpf = np.array([0.15, 0.25, 0.30, 0.20, 0.10], dtype=np.float32)
    colored = np.convolve(asst, lpf, mode="same").astype(np.float32)

    delay_samples = max(0, int(round(sample_rate * delay_ms / 1000.0)))
    delayed = np.zeros(n, dtype=np.float32)
    if delay_samples < n:
        delayed[delay_samples:] = colored[: n - delay_samples]

    gain = db_to_linear(-abs(attenuation_db))
    return (user_track + delayed * gain).astype(np.float32)


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    if _sf is not None:
        arr, sr = _sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        return np.asarray(arr, dtype=np.float32), int(sr)

    with wave.open(io.BytesIO(data), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (install soundfile).")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels)
    return arr, sr


def encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    buf = io.BytesIO()
    if _sf is not None:
        _sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    pcm16 = (arr * 32767.0).astype(np.int16)
    n_channels = 1 if pcm16.ndim == 1 else pcm16.shape[1]
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    return decode_wav_bytes(Path(path).read_bytes())


def save_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.stem}.tmp.{os.getpid()}.wav")
    try:
        tmp.write_bytes(encode_wav_bytes(samples, sample_rate))
        tmp.replace(p)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
