from __future__ import annotations

import io
import logging
import math
import os
import random
import threading
import wave
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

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


_AUDIO_EXTS = {".wav", ".flac", ".ogg"}
_SOUND_SUBDIR_NAMES = {"sound", "sounds", "noise", "noises", "free-sound", "sound-bible", "sfx", "ambient"}
_TRANSIENT_PATH_HINTS = {"sound-bible", "sound_bible", "soundbible", "transient", "transients", "sfx"}
_MUSIC_SUBDIR_NAMES = {"music", "bgm", "songs", "instrumental"}
_EXCLUDED_SUBDIR_NAMES = {"speech", "voice", "voices", "librispeech", "us-gov"}

_NOISE_INDEX_LOCK = threading.Lock()
_NOISE_INDEX_CACHE: dict[tuple[str, tuple[str, ...], tuple[str, ...]], tuple[list[Path], list[Path]]] = {}


def _scan_audio_files_recursive(root: Path, exclude_dirs: set[str] | None = None) -> list[Path]:
    """Recursively collect audio files under `root`, pruning excluded subdirectories (e.g. MUSAN speech/)."""
    if not root.exists():
        return []
    if root.is_file():
        return [root] if root.suffix.lower() in _AUDIO_EXTS else []

    excluded = exclude_dirs or set()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d.lower() not in excluded and not d.startswith("."))
        for fname in sorted(filenames):
            if Path(fname).suffix.lower() in _AUDIO_EXTS and not fname.startswith("."):
                files.append(Path(dirpath) / fname)
    return files


def get_noise_pools(
    noise_dir: str | None = None,
    sound_dirs: list[str] | None = None,
    music_dirs: list[str] | None = None,
) -> tuple[list[Path], list[Path]]:
    """Discover and cache (sound_pool, music_pool) from MUSAN or custom noise directories.

    - Supports passing MUSAN root via `noise_dir` (auto-scans `sound`/`noise` & `music`, skips `speech`).
    - Supports explicit `sound_dirs` and `music_dirs` lists.
    - Scans disk ONCE per unique path tuple and caches in memory (fast on NFS).
    """
    key = (
        str(noise_dir or ""),
        tuple(sound_dirs or ()),
        tuple(music_dirs or ()),
    )
    with _NOISE_INDEX_LOCK:
        cached = _NOISE_INDEX_CACHE.get(key)
        if cached is not None:
            return cached

    sounds: list[Path] = []
    musics: list[Path] = []

    for d in sound_dirs or ():
        if d:
            sounds.extend(_scan_audio_files_recursive(Path(d), exclude_dirs=_EXCLUDED_SUBDIR_NAMES))
    for d in music_dirs or ():
        if d:
            musics.extend(_scan_audio_files_recursive(Path(d), exclude_dirs=_EXCLUDED_SUBDIR_NAMES))

    if noise_dir:
        root = Path(noise_dir)
        if root.is_dir():
            # Unwrap single-child wrapper directories (e.g. `/data/musan/musan/{noise,music,speech}`)
            while root.is_dir():
                children = [p for p in sorted(root.iterdir()) if not p.name.startswith(".")]
                child_dirs = [p for p in children if p.is_dir()]
                child_files = [p for p in children if p.is_file() and p.suffix.lower() in _AUDIO_EXTS]
                if len(child_dirs) == 1 and not child_files and child_dirs[0].name.lower() not in (
                    _SOUND_SUBDIR_NAMES | _MUSIC_SUBDIR_NAMES | _EXCLUDED_SUBDIR_NAMES
                ):
                    root = child_dirs[0]
                    continue
                break

            subdirs = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
            matched_structured = False
            for sd in subdirs:
                low = sd.name.lower()
                if low in _EXCLUDED_SUBDIR_NAMES:
                    matched_structured = True
                    continue
                if low in _SOUND_SUBDIR_NAMES:
                    matched_structured = True
                    sounds.extend(_scan_audio_files_recursive(sd, exclude_dirs=_EXCLUDED_SUBDIR_NAMES))
                elif low in _MUSIC_SUBDIR_NAMES:
                    matched_structured = True
                    musics.extend(_scan_audio_files_recursive(sd, exclude_dirs=_EXCLUDED_SUBDIR_NAMES))
            if not matched_structured:
                for p in _scan_audio_files_recursive(root, exclude_dirs=_EXCLUDED_SUBDIR_NAMES):
                    parts_low = {part.lower() for part in p.parts}
                    if parts_low & _MUSIC_SUBDIR_NAMES:
                        musics.append(p)
                    else:
                        sounds.append(p)

    # Deduplicate preserving order
    sounds = list(dict.fromkeys(sounds))
    musics = list(dict.fromkeys(musics))

    if sounds or musics:
        logger.info(
            "[NoisePool] Indexed %d sound/noise file(s) and %d music file(s) (noise_dir=%s)",
            len(sounds),
            len(musics),
            noise_dir,
        )

    with _NOISE_INDEX_LOCK:
        _NOISE_INDEX_CACHE[key] = (sounds, musics)
    return sounds, musics


def get_categorized_noise_pools(
    noise_dir: str | None = None,
    sound_dirs: list[str] | None = None,
    music_dirs: list[str] | None = None,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Split sound/noise files into `(ambient_sounds, transient_sounds, musics)`.

    Recognizes standard MUSAN `noise/free-sound` (steady ambient) vs `noise/sound-bible` (sharp transients).
    """
    sounds, musics = get_noise_pools(noise_dir=noise_dir, sound_dirs=sound_dirs, music_dirs=music_dirs)
    transient: list[Path] = []
    ambient: list[Path] = []
    for p in sounds:
        parts_low = {part.lower() for part in p.parts}
        if parts_low & _TRANSIENT_PATH_HINTS:
            transient.append(p)
        else:
            ambient.append(p)
    return ambient, transient, musics


def _read_random_audio_slice(
    path: Path,
    n_samples: int,
    target_sr: int,
    rng: random.Random,
) -> np.ndarray | None:
    """Fast random-offset slice reader using soundfile/wave seeking (avoids reading whole 5-min music WAVs)."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    raw: np.ndarray | None = None
    orig_sr = target_sr

    if _sf is not None:
        try:
            with _sf.SoundFile(str(path), mode="r") as sf_obj:
                orig_sr = int(sf_obj.samplerate)
                total_frames = int(len(sf_obj))
                if orig_sr <= 0 or total_frames <= 0:
                    return None
                need_orig = int(math.ceil(n_samples * orig_sr / float(target_sr))) + 32
                if total_frames > need_orig:
                    start = rng.randint(0, total_frames - need_orig)
                    sf_obj.seek(start)
                    raw = sf_obj.read(need_orig, dtype="float32", always_2d=False)
                else:
                    raw = sf_obj.read(dtype="float32", always_2d=False)
        except Exception:
            raw = None

    if raw is None:
        try:
            raw, orig_sr = load_wav(path)
        except Exception:
            return None

    arr = np.asarray(raw, dtype=np.float32)
    if arr.size == 0:
        return None
    if arr.ndim == 2:
        arr = arr.mean(axis=1)

    arr = resample(arr, orig_sr, target_sr)
    if arr.size == 0:
        return None

    if len(arr) < n_samples:
        # Seamless crossfade loop when the noise clip is shorter than the target dialogue
        xfade = min(int(target_sr * 0.08), len(arr) // 4)
        chunks = [arr]
        total_len = len(arr)
        while total_len < n_samples:
            nxt = arr.copy()
            if xfade > 1 and len(chunks[-1]) > xfade and len(nxt) > xfade:
                fade_out = np.linspace(1.0, 0.0, xfade, dtype=np.float32)
                fade_in = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
                chunks[-1][-xfade:] = chunks[-1][-xfade:] * fade_out + nxt[:xfade] * fade_in
                nxt = nxt[xfade:]
            chunks.append(nxt)
            total_len += len(nxt)
        arr = np.concatenate(chunks, axis=0)

    max_off = max(0, len(arr) - n_samples)
    off = rng.randint(0, max_off) if max_off > 0 else 0
    return arr[off : off + n_samples].astype(np.float32)


def _sample_active_slice(
    pool: list[Path],
    n_samples: int,
    sample_rate: int,
    rng: random.Random,
    retries: int = 4,
    exclude_names: set[str] | None = None,
) -> tuple[np.ndarray, Path] | None:
    """Pick a random clip slice from `pool` that actually contains audible energy (> -62 dBFS)."""
    if not pool:
        return None
    candidates = [p for p in pool if p.name not in exclude_names] if exclude_names else pool
    active_pool = candidates or pool
    for _ in range(retries):
        chosen = rng.choice(active_pool)
        clip = _read_random_audio_slice(chosen, n_samples, sample_rate, rng)
        if clip is not None and len(clip) == n_samples and rms_dbfs(clip) > -62.0:
            return clip, chosen
    return None


def _find_peak_center_index(arr: np.ndarray, sample_rate: int, win_ms: int = 50) -> int:
    """Return the sample index of the highest-energy ~50ms frame using O(N) prefix sums."""
    n = len(arr)
    if n <= 1:
        return 0
    k = max(1, min(n, int(round(sample_rate * win_ms / 1000.0))))
    sq = np.square(arr, dtype=np.float64)
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    win_energy = cs[k:] - cs[:-k]
    best_start = int(np.argmax(win_energy))
    return min(n - 1, best_start + k // 2)


def _sample_peak_slice(
    pool: list[Path],
    n_samples: int,
    sample_rate: int,
    rng: random.Random,
    num_windows: int = 5,
    file_retries: int = 3,
    exclude_names: set[str] | None = None,
) -> tuple[np.ndarray, Path] | None:
    """Sample multiple random windows, find the strongest energy peak, and re-center the slice around it.

    Re-framing keeps 32%~45% before the peak (preserving full attack) and 55%~68% after the peak
    (preserving natural decay/tail) so transient events are not sliced in half at window boundaries.
    """
    if not pool:
        return None
    candidates = [p for p in pool if p.name not in exclude_names] if exclude_names else pool
    active_pool = candidates or pool

    for _ in range(file_retries):
        chosen = rng.choice(active_pool)

        # Fast path: soundfile seeking without loading full multi-minute files
        if _sf is not None:
            try:
                with _sf.SoundFile(str(chosen), mode="r") as sf_obj:
                    orig_sr = int(sf_obj.samplerate)
                    total_frames = int(len(sf_obj))
                    if orig_sr > 0 and total_frames > 0:
                        need_orig = int(math.ceil(n_samples * orig_sr / float(sample_rate))) + 32
                        if total_frames > need_orig:
                            best_start = 0
                            best_raw: np.ndarray | None = None
                            best_score = -1.0
                            for _ in range(max(1, num_windows)):
                                st = rng.randint(0, total_frames - need_orig)
                                sf_obj.seek(st)
                                chunk = sf_obj.read(need_orig, dtype="float32", always_2d=False)
                                arr = np.asarray(chunk, dtype=np.float32)
                                if arr.ndim == 2:
                                    arr = arr.mean(axis=1)
                                if arr.size == 0:
                                    continue
                                rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
                                peak = float(np.max(np.abs(arr)))
                                score = 0.65 * rms + 0.35 * peak
                                if score > best_score:
                                    best_score = score
                                    best_start = st
                                    best_raw = arr
                            if best_raw is not None:
                                local_peak = _find_peak_center_index(best_raw, orig_sr)
                                abs_peak = best_start + local_peak
                                pre_ratio = rng.uniform(0.32, 0.45)
                                centered_start = max(
                                    0, min(total_frames - need_orig, abs_peak - int(round(need_orig * pre_ratio)))
                                )
                                sf_obj.seek(centered_start)
                                final_chunk = sf_obj.read(need_orig, dtype="float32", always_2d=False)
                                final_arr = np.asarray(final_chunk, dtype=np.float32)
                                if final_arr.ndim == 2:
                                    final_arr = final_arr.mean(axis=1)
                                final_arr = resample(final_arr, orig_sr, sample_rate)
                                if len(final_arr) >= n_samples:
                                    clip = final_arr[:n_samples].astype(np.float32)
                                    if rms_dbfs(clip) > -62.0:
                                        return clip, chosen
                        else:
                            clip = _read_random_audio_slice(chosen, n_samples, sample_rate, rng)
                            if clip is not None and len(clip) == n_samples and rms_dbfs(clip) > -62.0:
                                return clip, chosen
                continue
            except Exception:
                pass

        # Fallback path when soundfile is unavailable (pure stdlib wave)
        try:
            raw, orig_sr = load_wav(chosen)
        except Exception:
            continue
        arr = np.asarray(raw, dtype=np.float32)
        if arr.size == 0:
            continue
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        arr = resample(arr, orig_sr, sample_rate)
        if len(arr) <= n_samples:
            clip = _read_random_audio_slice(chosen, n_samples, sample_rate, rng)
            if clip is not None and len(clip) == n_samples and rms_dbfs(clip) > -62.0:
                return clip, chosen
            continue

        best_start = 0
        best_win: np.ndarray | None = None
        best_score = -1.0
        for _ in range(max(1, num_windows)):
            st = rng.randint(0, len(arr) - n_samples)
            win = arr[st : st + n_samples]
            rms = float(np.sqrt(np.mean(win * win) + 1e-12))
            peak = float(np.max(np.abs(win)))
            score = 0.65 * rms + 0.35 * peak
            if score > best_score:
                best_score = score
                best_start = st
                best_win = win
        if best_win is not None:
            local_peak = _find_peak_center_index(best_win, sample_rate)
            abs_peak = best_start + local_peak
            pre_ratio = rng.uniform(0.32, 0.45)
            centered_start = max(0, min(len(arr) - n_samples, abs_peak - int(round(n_samples * pre_ratio))))
            clip = arr[centered_start : centered_start + n_samples].astype(np.float32)
            if rms_dbfs(clip) > -62.0:
                return clip, chosen
    return None


def _apply_slow_dynamic_envelope(samples: np.ndarray, sample_rate: int, rng: random.Random) -> np.ndarray:
    """Apply a realistic non-stationary gain swell/fade (passing traffic, music swelling, door opening)."""
    n = len(samples)
    if n < sample_rate // 2:
        return samples
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    # 1~2 smooth bumps across the dialogue (+4~+8 dB dynamic variation)
    cycles = rng.uniform(0.6, 2.0)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    depth = rng.uniform(0.35, 0.65)
    env = (1.0 - depth) + depth * (0.5 + 0.5 * np.sin(2.0 * math.pi * cycles * t + phase))
    return (samples * env.astype(np.float32)).astype(np.float32)


def generate_ambient_noise(
    n_samples: int,
    sample_rate: int,
    target_dbfs: float,
    rng: random.Random,
    noise_dir: str | None = None,
    sound_dirs: list[str] | None = None,
    music_dirs: list[str] | None = None,
) -> np.ndarray:
    """Produce continuous non-zero ambient floor (from real WAVs if available, else room tone)."""
    wav, _ = generate_ambient_scene(
        n_samples=n_samples,
        sample_rate=sample_rate,
        room_dbfs_range=(target_dbfs, target_dbfs),
        real_noise_dbfs_range=(target_dbfs, target_dbfs),
        music_noise_dbfs_range=(target_dbfs, target_dbfs),
        rng=rng,
        noise_dir=noise_dir,
        sound_dirs=sound_dirs,
        music_dirs=music_dirs,
    )
    return wav


def generate_room_floor(
    n_samples: int,
    sample_rate: int,
    dbfs_range: tuple[float, float],
    zero_floor_prob: float,
    rng: random.Random,
) -> tuple[np.ndarray, str]:
    """Generate the independent base microphone/room floor (with a small `zero_floor_prob` of exact digital zero)."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32), "zero_floor"
    if zero_floor_prob > 0.0 and rng.random() < zero_floor_prob:
        return np.zeros(n_samples, dtype=np.float32), "zero_floor"
    db = rng.uniform(*dbfs_range)
    wav = normalize_rms(_pinkish_noise(n_samples, rng), target_dbfs=db, peak_ceiling=0.25)
    return wav, f"room_tone({db:.1f}dBFS)"


def generate_musan_overlay(
    n_samples: int,
    sample_rate: int,
    real_noise_dbfs_range: tuple[float, float],
    music_noise_dbfs_range: tuple[float, float],
    rng: random.Random,
    noise_dir: str | None = None,
    sound_dirs: list[str] | None = None,
    music_dirs: list[str] | None = None,
    weights: dict[str, float] | None = None,
    exclude_names: set[str] | None = None,
    attenuation_db: float = 0.0,
) -> tuple[np.ndarray, list[dict[str, object]], str]:
    """Generate an optional MUSAN noise/music overlay + explicit Noise-track event descriptors.

    Prioritizes `free-sound/` (steady ambient) for continuous background beds while leaving
    `sound-bible/` (sharp event SFX) for transient interference bursts.
    Coexists independently with the base room floor. Returns `(overlay_wav, noise_events, scene_label)`.
    """
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32), [], ""

    ambient_sounds, transient_sounds, musics = get_categorized_noise_pools(
        noise_dir=noise_dir, sound_dirs=sound_dirs, music_dirs=music_dirs
    )
    sounds = ambient_sounds if ambient_sounds else transient_sounds
    if not sounds and not musics:
        return np.zeros(n_samples, dtype=np.float32), [], ""

    att = abs(attenuation_db)
    sound_db_range = (real_noise_dbfs_range[0] - att, real_noise_dbfs_range[1] - att)
    music_db_range = (music_noise_dbfs_range[0] - att, music_noise_dbfs_range[1] - att)

    w_cfg = weights or {
        "real_sound": 0.45,
        "real_music": 0.25,
        "layered_sound_music": 0.20,
        "dynamic_ambient": 0.10,
    }
    candidates: list[tuple[str, float]] = []
    if sounds and w_cfg.get("real_sound", 0.0) > 0:
        candidates.append(("real_sound", float(w_cfg["real_sound"])))
    if musics and w_cfg.get("real_music", 0.0) > 0:
        candidates.append(("real_music", float(w_cfg["real_music"])))
    if sounds and musics and w_cfg.get("layered_sound_music", 0.0) > 0:
        candidates.append(("layered_sound_music", float(w_cfg["layered_sound_music"])))
    if (sounds or musics) and w_cfg.get("dynamic_ambient", 0.0) > 0:
        candidates.append(("dynamic_ambient", float(w_cfg["dynamic_ambient"])))
    if not candidates:
        return np.zeros(n_samples, dtype=np.float32), [], ""

    choice = rng.choices([c[0] for c in candidates], weights=[c[1] for c in candidates], k=1)[0]
    total_ms = int(round(n_samples * 1000.0 / sample_rate))

    if choice == "real_sound":
        picked = _sample_active_slice(sounds, n_samples, sample_rate, rng, exclude_names=exclude_names)
        if picked is not None:
            clip, path = picked
            db = rng.uniform(*sound_db_range)
            bed = apply_fade(normalize_rms(clip, target_dbfs=db, peak_ceiling=0.35), sample_rate, fade_in_ms=60, fade_out_ms=60)
            label = f"ambient_sound:{path.name}"
            ev = {"event_type": "ambient_sound", "start_ms": 0, "end_ms": total_ms, "label": label}
            return bed, [ev], label

    if choice == "real_music":
        picked = _sample_active_slice(musics, n_samples, sample_rate, rng, exclude_names=exclude_names)
        if picked is not None:
            clip, path = picked
            db = rng.uniform(*music_db_range)
            music = normalize_rms(clip, target_dbfs=db, peak_ceiling=0.35)
            # 35% chance: partial-window music (fades in or out mid-dialogue) with exact Noise-track interval
            if rng.random() < 0.35 and n_samples > sample_rate * 3:
                span = int(n_samples * rng.uniform(0.40, 0.80))
                start = rng.randint(0, max(0, n_samples - span))
                seg = apply_fade(music[start : start + span], sample_rate, fade_in_ms=350, fade_out_ms=450)
                out = np.zeros(n_samples, dtype=np.float32)
                out[start : start + span] = seg
                s_ms = int(round(start * 1000.0 / sample_rate))
                e_ms = int(round((start + span) * 1000.0 / sample_rate))
                label = f"ambient_music_partial:{path.name}"
                ev = {"event_type": "ambient_music", "start_ms": s_ms, "end_ms": e_ms, "label": label}
                return out, [ev], label
            bed = apply_fade(music, sample_rate, fade_in_ms=120, fade_out_ms=120)
            label = f"ambient_music:{path.name}"
            ev = {"event_type": "ambient_music", "start_ms": 0, "end_ms": total_ms, "label": label}
            return bed, [ev], label

    if choice == "layered_sound_music":
        p_snd = _sample_active_slice(sounds, n_samples, sample_rate, rng, exclude_names=exclude_names)
        p_mus = _sample_active_slice(musics, n_samples, sample_rate, rng, exclude_names=exclude_names)
        if p_snd is not None and p_mus is not None:
            snd_clip, snd_path = p_snd
            mus_clip, mus_path = p_mus
            snd_db = rng.uniform(*sound_db_range) - 2.0
            mus_db = rng.uniform(*music_db_range) - 2.0
            mixed = normalize_rms(snd_clip, target_dbfs=snd_db, peak_ceiling=0.3) + normalize_rms(
                mus_clip, target_dbfs=mus_db, peak_ceiling=0.3
            )
            bed = apply_fade(soft_limit(mixed, ceiling=0.4), sample_rate, fade_in_ms=100, fade_out_ms=100)
            label = f"layered_sound_music:{snd_path.name}+{mus_path.name}"
            evs = [
                {"event_type": "ambient_sound", "start_ms": 0, "end_ms": total_ms, "label": f"ambient_sound:{snd_path.name}"},
                {"event_type": "ambient_music", "start_ms": 0, "end_ms": total_ms, "label": f"ambient_music:{mus_path.name}"},
            ]
            return bed, evs, label

    # dynamic_ambient: non-stationary loudness modulation
    src_pool = sounds if (sounds and (not musics or rng.random() < 0.65)) else musics
    picked = _sample_active_slice(src_pool, n_samples, sample_rate, rng, exclude_names=exclude_names)
    if picked is not None:
        clip, path = picked
        db_range = sound_db_range if src_pool is sounds else music_db_range
        db = rng.uniform(*db_range)
        modulated = _apply_slow_dynamic_envelope(clip, sample_rate, rng)
        bed = normalize_rms(modulated, target_dbfs=db, peak_ceiling=0.4)
        ev_type = "ambient_sound" if src_pool is sounds else "ambient_music"
        label = f"dynamic_ambient:{path.name}"
        ev = {"event_type": ev_type, "start_ms": 0, "end_ms": total_ms, "label": label}
        return bed, [ev], label

    return np.zeros(n_samples, dtype=np.float32), [], ""


def generate_ambient_scene(
    n_samples: int,
    sample_rate: int,
    room_dbfs_range: tuple[float, float],
    real_noise_dbfs_range: tuple[float, float],
    music_noise_dbfs_range: tuple[float, float],
    rng: random.Random,
    noise_dir: str | None = None,
    sound_dirs: list[str] | None = None,
    music_dirs: list[str] | None = None,
    zero_floor_prob: float = 0.0,
    musan_ambient_prob: float = 0.80,
    musan_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, str]:
    """Backwards-compatible helper combining base room floor + optional MUSAN overlay."""
    room, room_label = generate_room_floor(n_samples, sample_rate, room_dbfs_range, zero_floor_prob, rng)
    if rng.random() < musan_ambient_prob:
        overlay, _, ov_label = generate_musan_overlay(
            n_samples=n_samples,
            sample_rate=sample_rate,
            real_noise_dbfs_range=real_noise_dbfs_range,
            music_noise_dbfs_range=music_noise_dbfs_range,
            rng=rng,
            noise_dir=noise_dir,
            sound_dirs=sound_dirs,
            music_dirs=music_dirs,
            weights=musan_weights,
        )
        if ov_label:
            return soft_limit(room + overlay, ceiling=0.45), f"{room_label}+{ov_label}"
    return room, room_label


def generate_transient_noise(
    duration_ms: int,
    sample_rate: int,
    target_dbfs: float,
    rng: random.Random,
    noise_dir: str | None = None,
    sound_dirs: list[str] | None = None,
    music_dirs: list[str] | None = None,
    prefer_music: bool = False,
) -> np.ndarray:
    """Produce a realistic non-speech burst (real MUSAN sound/music clip, or shaped transient fallback)."""
    wav, _ = generate_transient_noise_with_label(
        duration_ms=duration_ms,
        sample_rate=sample_rate,
        target_dbfs=target_dbfs,
        rng=rng,
        noise_dir=noise_dir,
        sound_dirs=sound_dirs,
        music_dirs=music_dirs,
        prefer_music=prefer_music,
    )
    return wav


def generate_transient_noise_with_label(
    duration_ms: int,
    sample_rate: int,
    target_dbfs: float,
    rng: random.Random,
    noise_dir: str | None = None,
    sound_dirs: list[str] | None = None,
    music_dirs: list[str] | None = None,
    prefer_music: bool = False,
    exclude_names: set[str] | None = None,
) -> tuple[np.ndarray, str]:
    """Produce a realistic non-speech burst and return `(waveform, source_label)`.

    Prioritizes MUSAN `sound-bible/` (75%) over `free-sound/` (25%) for sharp event bursts.
    """
    n_samples = max(1, int(round(sample_rate * duration_ms / 1000.0)))
    ambient_sounds, transient_sounds, musics = get_categorized_noise_pools(
        noise_dir=noise_dir, sound_dirs=sound_dirs, music_dirs=music_dirs
    )

    if prefer_music and musics:
        primary = musics
        kind = "music_burst"
    elif transient_sounds and ambient_sounds:
        if rng.random() < 0.75:
            primary = transient_sounds
            kind = "sfx_burst"
        else:
            primary = ambient_sounds
            kind = "sound_burst"
    elif transient_sounds:
        primary = transient_sounds
        kind = "sfx_burst"
    elif ambient_sounds:
        primary = ambient_sounds
        kind = "sound_burst"
    else:
        primary = musics
        kind = "music_burst"

    picked = (
        _sample_peak_slice(primary, n_samples, sample_rate, rng, num_windows=5, exclude_names=exclude_names)
        if primary
        else None
    )
    if picked is not None:
        clip, path = picked
        # Independently randomize whether to apply short fade-in / fade-out (short upper bounds)
        max_fi = min(28, max(5, duration_ms // 12))
        max_fo = min(38, max(8, duration_ms // 10))
        fade_in_ms = rng.randint(5, max_fi) if rng.random() < 0.70 else 0
        fade_out_ms = rng.randint(8, max_fo) if rng.random() < 0.75 else 0
        shaped = apply_fade(clip, sample_rate, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)
        return normalize_rms(shaped, target_dbfs=target_dbfs, peak_ceiling=0.7), f"{kind}:{path.name}"

    base = normalize_rms(_pinkish_noise(n_samples, rng), target_dbfs=target_dbfs, peak_ceiling=0.5)
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    env = np.maximum(0.0, np.sin(math.pi * t)) ** 1.5
    shaped = base * env
    return normalize_rms(shaped, target_dbfs=target_dbfs, peak_ceiling=0.6), "synthetic_burst"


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
