from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import math
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from datagen.audio.ops import decode_wav_bytes, load_wav, save_wav
from datagen.core.config import TTSEndpointConfig
from datagen.core.schema import VoiceProfile
from datagen.providers.base import AudioBuffer, TTSProvider

logger = logging.getLogger(__name__)

_CJK_UNIT_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD_UNIT_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_DIGIT_UNIT_RE = re.compile(r"[0-9]")


def estimate_spoken_units(text: str) -> float:
    """Estimate spoken syllable/word units across ZH chars, EN words, and individual spoken digits."""
    n_cjk = len(_CJK_UNIT_RE.findall(text))
    n_en = len(_EN_WORD_UNIT_RE.findall(text))
    n_digits = len(_DIGIT_UNIT_RE.findall(text))
    return max(1.0, n_cjk * 1.0 + n_en * 1.6 + n_digits * 1.1)


def check_tts_duration_anomaly(duration_ms: int, text: str) -> str | None:
    """Detect AR TTS hallucination / babbling loops (way too long) or dropped speech (way too short).

    Returns a short diagnostic reason string if anomalous, else None.
    """
    stripped = text.strip()
    if not stripped:
        return None
    dur_s = duration_ms / 1000.0
    units = estimate_spoken_units(stripped)

    # Upper bound catches EOS-collapse / infinite babbling loops (e.g. 20 chars -> 22.8s, 6 chars -> 7.3s,
    # 55 chars -> >26s) while comfortably allowing slow/tired speech and long digit strings.
    max_allowed_s = max(4.0, units * 0.42 + 2.6)
    if dur_s > max_allowed_s:
        return f"too_long({dur_s:.2f}s>{max_allowed_s:.2f}s,units={units:.1f})"

    # Lower bound catches dropped/truncated synthesis on substantial sentences
    if units >= 10.0:
        min_allowed_s = max(0.55, units * 0.08)
        if dur_s < min_allowed_s:
            return f"too_short({dur_s:.2f}s<{min_allowed_s:.2f}s,units={units:.1f})"

    return None


def check_tts_audio_anomaly(
    samples: np.ndarray,
    sample_rate: int,
    text: str,
    *,
    check_duration: bool = True,
    max_internal_silence_ms: int = 1500,
    min_speech_density: float = 0.45,
) -> str | None:
    """Detect AR TTS duration anomalies, mid-sentence dead-silence dropouts, and silence+gibberish collapses.

    Inspects 20ms frame RMS energy between the first and last active speech frames (ignoring normal
    leading/trailing silence). A continuous internal silence gap >= `max_internal_silence_ms` (e.g.
    1.5s+ dead silence inside a single non-hesitation utterance) or abnormally low active-speech density
    is a hallmark of AR TTS attention collapse followed by hallucinated gibberish.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.size == 0 or sample_rate <= 0:
        return "empty_audio"

    dur_ms = int(round(len(arr) * 1000.0 / float(sample_rate)))
    if check_duration:
        dur_err = check_tts_duration_anomaly(dur_ms, text)
        if dur_err is not None:
            return dur_err

    # Short clips (e.g. backchannels or early-interrupted stubs) cannot meaningfully have a 1.5s internal hole
    if dur_ms < max(2000, max_internal_silence_ms + 400):
        return None

    frame_ms = 20
    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    n_frames = len(arr) // frame_len
    if n_frames < 10:
        return None

    trimmed = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    p90 = float(np.percentile(frame_rms, 90))
    if p90 < 1e-4:
        return "all_silent"

    # Relative threshold (~-27 dB below speaker's 90th-percentile speech level) + absolute -50 dBFS floor
    silence_thresh = max(0.003, p90 * 0.045)
    active = frame_rms >= silence_thresh
    active_idx = np.flatnonzero(active)
    if active_idx.size == 0:
        return "all_silent"

    inner = active[int(active_idx[0]) : int(active_idx[-1]) + 1]
    if inner.size < 10:
        return None

    # Find longest contiguous run of silent frames strictly between speech onset and speech offset
    max_silent_run = 0
    cur_run = 0
    for is_act in inner:
        if is_act:
            cur_run = 0
        else:
            cur_run += 1
            if cur_run > max_silent_run:
                max_silent_run = cur_run

    max_gap_ms = max_silent_run * frame_ms
    if max_gap_ms >= max_internal_silence_ms:
        return f"internal_silence_gap({max_gap_ms}ms>={max_internal_silence_ms}ms,dur={dur_ms / 1000.0:.2f}s)"

    # Also catch fragmented speech with excessive silence overall on longer utterances
    stripped = text.strip()
    if dur_ms >= 3500 and stripped and estimate_spoken_units(stripped) >= 10.0:
        density = float(np.mean(inner))
        if density < min_speech_density:
            return f"low_speech_density(ratio={density:.2f}<{min_speech_density:.2f},dur={dur_ms / 1000.0:.2f}s)"

    return None


class _TTSDiskCache:
    """Content-addressed local WAV cache so identical utterances are never synthesized twice."""

    def __init__(self, cache_dir: str | Path | None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key_path(self, key_parts: tuple[Any, ...]) -> Path | None:
        if self.cache_dir is None:
            return None
        raw = "|".join("" if p is None else str(p) for p in key_parts)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.wav"

    def get(self, key_parts: tuple[Any, ...]) -> AudioBuffer | None:
        path = self._key_path(key_parts)
        if path is not None and path.exists():
            samples, sr = load_wav(path)
            return AudioBuffer(samples=samples, sample_rate=sr)
        return None

    def put(self, key_parts: tuple[Any, ...], audio: AudioBuffer) -> None:
        path = self._key_path(key_parts)
        if path is None:
            return
        save_wav(path, audio.samples, audio.sample_rate)


class _EndpointSlot:
    def __init__(self, url: str, max_concurrency: int) -> None:
        self.url = url.rstrip("/")
        self._max_concurrency = max(1, max_concurrency)
        self._sem: asyncio.Semaphore | None = None
        self.inflight = 0
        self.draining = False

    @property
    def sem(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self._max_concurrency)
        return self._sem


class _LeastInflightPool:
    """Elastic least-inflight pool supporting live endpoint add & graceful drain."""

    def __init__(
        self,
        endpoints: list[str],
        max_concurrency_per_endpoint: int,
        allow_empty: bool = False,
    ) -> None:
        if not endpoints and not allow_empty:
            raise ValueError("TTS provider requires at least one endpoint URL.")
        self._max_conc = max(1, max_concurrency_per_endpoint)
        self._slots: dict[str, _EndpointSlot] = {}
        self.set_endpoints(endpoints, allow_empty=allow_empty)

    def set_endpoints(self, endpoints: list[str], allow_empty: bool = False) -> None:
        normalized = [u.rstrip("/") for u in endpoints if u.strip()]
        if not normalized and not allow_empty:
            raise ValueError("Cannot set empty TTS endpoint list.")
        target_set = set(normalized)

        # Mark removed slots as draining (keep them in dict until inflight == 0)
        for url, slot in list(self._slots.items()):
            if url not in target_set:
                slot.draining = True
                if slot.inflight <= 0:
                    del self._slots[url]

        # Add or un-drain target slots
        for url in normalized:
            if url in self._slots:
                self._slots[url].draining = False
            else:
                self._slots[url] = _EndpointSlot(url, self._max_conc)

    @property
    def active_endpoints(self) -> list[str]:
        return [u for u, s in self._slots.items() if not s.draining]

    def inflight_count(self, url: str) -> int:
        slot = self._slots.get(url.rstrip("/"))
        return slot.inflight if slot is not None else 0

    def pick_slot(self, exclude: set[str] | None = None) -> _EndpointSlot:
        active = [s for s in self._slots.values() if not s.draining]
        if not active:
            raise RuntimeError("No active TTS endpoints available.")
        if exclude:
            candidates = [s for s in active if s.url not in exclude]
            if candidates:
                return min(candidates, key=lambda s: s.inflight)
        return min(active, key=lambda s: s.inflight)


_QWEN3_CUSTOM_VOICE_SPEAKERS: dict[str, dict[str, list[str]]] = {
    "Chinese": {
        "female": ["Vivian", "Serena"],
        "male": ["Uncle_Fu", "Dylan", "Eric", "Ryan"],
    },
    "English": {
        "female": ["Vivian", "Serena", "Ono_Anna", "Sohee"],
        "male": ["Ryan", "Aiden", "Dylan", "Eric"],
    },
}
_ALL_QWEN3_CUSTOM_VOICE_SPEAKERS = {
    spk for by_gender in _QWEN3_CUSTOM_VOICE_SPEAKERS.values() for spks in by_gender.values() for spk in spks
}


def resolve_qwen3_custom_voice_speaker(
    speaker: str | None = None,
    voice_id: str | None = None,
    gender: str | None = None,
    language: str = "Chinese",
) -> str:
    """Resolve a valid built-in Qwen3-TTS CustomVoice speaker deterministically from voice metadata."""
    if speaker and speaker in _ALL_QWEN3_CUSTOM_VOICE_SPEAKERS:
        return speaker
    lang_key = "English" if language.strip().lower() in ("en", "english") else "Chinese"
    lang_map = _QWEN3_CUSTOM_VOICE_SPEAKERS.get(lang_key, _QWEN3_CUSTOM_VOICE_SPEAKERS["Chinese"])
    g = (gender or "").strip().lower()
    pool = lang_map.get(g) or (lang_map["female"] + lang_map["male"])
    key = voice_id or speaker or "default"
    idx = sum(ord(ch) * (i + 1) for i, ch in enumerate(key)) % len(pool)
    return pool[idx]


def combine_tts_instruct(
    voice_instruct: str | None,
    style_instruct: str | None,
    language: str = "zh",
    kind: str = "qwen3_tts",
    mode: str | None = None,
) -> str | None:
    """Resolve effective TTS style/emotion instruct without clobbering speaker timbre in voice_design mode."""
    v = (voice_instruct or "").strip()
    s = (style_instruct or "").strip()
    mode_low = (mode or "").strip().lower()

    # Qwen3-TTS Base voice_clone ignores text instruct (style comes from ref_audio)
    if kind == "qwen3_tts" and mode_low == "voice_clone":
        return None

    # For reference-audio cloning backends with emotion instruct (CosyVoice3 / IndexTTS-2.5),
    # timbre is already locked by `ref_audio`. Only pass explicit `style_instruct` (emotion/pace);
    # when `style_instruct` is empty (e.g. neutral assistant turns), return None so the server uses
    # clean zero-shot cloning (`ref_audio` + `ref_text`) instead of feeding a bio into emotion parsing.
    if kind in ("cosyvoice", "indextts") or mode_low in ("instruct_clone", "zero_shot", "cross_lingual"):
        return s or None

    # For built-in speaker backends (Qwen3 CustomVoice / OpenAI speech) without `ref_audio`,
    # prefer `style_instruct`, falling back to `voice.instruct` to shape assistant persona.
    if kind == "openai_speech" or mode_low == "custom_voice":
        return s or v or None

    # For voice_design / generic_http where `voice.instruct` defines timbre (age/gender/voice quality),
    # concatenate both so emotion never overwrites speaker identity.
    if v and s:
        if s in v:
            return v
        if v in s:
            return s
        sep = "；当前说话情绪与语气：" if language == "zh" else ". Current emotion and speaking style: "
        return f"{v}{sep}{s}"
    return s or v or None


class Qwen3TTSProvider(TTSProvider):
    """Multi-endpoint async HTTP TTS client supporting Qwen3-TTS, CosyVoice, IndexTTS, and OpenAI speech APIs.

    Supports live endpoint hot-reload via `set_endpoints()` for elastic multi-GPU scaling.
    """

    def __init__(
        self,
        cfg: TTSEndpointConfig,
        cache_dir: str | Path | None = None,
        allow_empty_endpoints: bool = False,
    ) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self._pool = _LeastInflightPool(
            cfg.endpoints,
            cfg.max_concurrency_per_endpoint,
            allow_empty=allow_empty_endpoints,
        )
        self._cache = _TTSDiskCache(cache_dir)
        headers: dict[str, str] = {}
        if cfg.api_key and cfg.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(cfg.timeout_s),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
        )

    @property
    def mode(self) -> str | None:
        return self.cfg.mode

    @property
    def supports_emotion_instruct(self) -> bool:
        if self.cfg.supports_emotion_instruct is not None:
            return self.cfg.supports_emotion_instruct
        mode_low = (self.cfg.mode or "").strip().lower()
        if self.cfg.kind == "qwen3_tts":
            return mode_low != "voice_clone"
        if self.cfg.kind in ("cosyvoice", "indextts", "openai_speech", "generic_http"):
            return mode_low not in ("zero_shot", "voice_clone")
        return False

    @property
    def requires_ref_audio(self) -> bool:
        if self.cfg.requires_ref_audio is not None:
            return self.cfg.requires_ref_audio
        mode_low = (self.cfg.mode or "").strip().lower()
        if self.cfg.kind in ("cosyvoice", "indextts"):
            return True
        if self.cfg.kind == "qwen3_tts" and mode_low == "voice_clone":
            return True
        return False

    @property
    def ignores_ref_audio(self) -> bool:
        """True for built-in speaker backends (e.g. Qwen3 CustomVoice) that ignore `ref_audio_path`."""
        mode_low = (self.cfg.mode or "").strip().lower()
        return self.cfg.kind == "qwen3_tts" and mode_low == "custom_voice"

    @property
    def has_active_endpoints(self) -> bool:
        return len(self._pool.active_endpoints) > 0

    def set_endpoints(self, endpoints: list[str], allow_empty: bool = False) -> None:
        """Hot-update active TTS worker URLs; removed URLs stop receiving new requests and drain cleanly."""
        self._pool.set_endpoints(endpoints, allow_empty=allow_empty)

    @property
    def active_endpoints(self) -> list[str]:
        return self._pool.active_endpoints

    def inflight_count(self, url: str) -> int:
        return self._pool.inflight_count(url)

    async def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        language: str = "zh",
        style_instruct: str | None = None,
        seed: int | None = None,
        use_cache: bool = True,
        cache_variant: int | None = None,
    ) -> AudioBuffer:
        instruct = combine_tts_instruct(
            voice_instruct=voice.instruct,
            style_instruct=style_instruct,
            language=language,
            kind=self.cfg.kind,
            mode=self.cfg.mode,
        )
        cache_key = (
            self.name,
            self.cfg.kind,
            self.cfg.model,
            self.cfg.mode,
            self.cfg.api_format,
            voice.voice_id,
            voice.speaker_name,
            voice.ref_audio_path,
            language,
            instruct,
            text,
            seed,
            cache_variant,
        )
        if use_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        tried: set[str] = set()
        last_err: Exception | None = None
        for attempt in range(3):
            slot = self._pool.pick_slot(exclude=tried)
            tried.add(slot.url)
            slot.inflight += 1
            try:
                attempt_seed = (seed + attempt * 997) if (seed is not None and attempt > 0) else seed
                async with slot.sem:
                    audio = await self._request_once(
                        endpoint=slot.url,
                        text=text,
                        voice=voice,
                        language=language,
                        instruct=instruct,
                        seed=attempt_seed,
                    )
                if use_cache:
                    # Never poison disk cache with AR TTS hallucination / internal-silence collapse audio
                    anomaly = check_tts_audio_anomaly(audio.samples, audio.sample_rate, text)
                    if anomaly is None:
                        self._cache.put(cache_key, audio)
                    else:
                        logger.warning(
                            "Skipping TTS cache write for anomalous clip [%s/%s] %s: %r",
                            self.name,
                            voice.voice_id,
                            anomaly,
                            text[:32],
                        )
                return audio
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    await asyncio.sleep(0.4 * (2**attempt))
            finally:
                slot.inflight -= 1
                if slot.draining and slot.inflight <= 0:
                    self._pool._slots.pop(slot.url, None)

        err_type = type(last_err).__name__ if last_err is not None else "UnknownError"
        err_msg = str(last_err).strip() or repr(last_err)
        raise RuntimeError(
            f"TTS [{self.name}] failed after retries (voice={voice.voice_id}, text={text[:32]!r}, "
            f"endpoints={sorted(tried)}): {err_type}: {err_msg}"
        )

    async def _request_once(
        self,
        endpoint: str,
        text: str,
        voice: VoiceProfile,
        language: str,
        instruct: str | None,
        seed: int | None,
    ) -> AudioBuffer:
        speaker = voice.speaker_name or voice.voice_id
        lang_name = "Chinese" if language == "zh" else "English"
        if self.cfg.kind == "qwen3_tts" and (self.cfg.mode or "").strip().lower() == "custom_voice":
            speaker = resolve_qwen3_custom_voice_speaker(
                speaker=voice.speaker_name,
                voice_id=voice.voice_id,
                gender=voice.gender,
                language=lang_name,
            )

        if self.cfg.api_format == "openai" or self.cfg.kind == "openai_speech":
            url = f"{endpoint}/v1/audio/speech"
            payload: dict[str, Any] = {
                "model": self.cfg.model,
                "input": text,
                "voice": speaker,
                "response_format": "wav",
            }
            if instruct:
                payload["instructions"] = instruct
            if self.cfg.kind == "qwen3_tts":
                payload["language"] = lang_name
        else:
            url = f"{endpoint}/tts"
            payload = {
                "model": self.cfg.model,
                "text": text,
                "speaker": speaker,
                "voice_id": voice.voice_id,
                "gender": voice.gender,
                "language": lang_name,
            }
            if self.cfg.mode:
                payload["mode"] = self.cfg.mode
            if instruct:
                payload["instruct"] = instruct
            if voice.ref_audio_path:
                payload["ref_audio"] = voice.ref_audio_path
            if voice.ref_text:
                payload["ref_text"] = voice.ref_text
            if seed is not None:
                payload["seed"] = seed

        if self.cfg.extra_params:
            payload.update(self.cfg.extra_params)

        resp = await self._client.post(url, json=payload)
        if resp.status_code >= 400:
            detail = ""
            try:
                body = resp.json()
                if isinstance(body, dict) and body.get("detail"):
                    detail = str(body["detail"])
                else:
                    detail = str(body)[:300]
            except Exception:
                detail = (resp.text or "").strip()[:300]
            raise RuntimeError(
                f"HTTP {resp.status_code} from {url} (voice={voice.voice_id}, text={text[:32]!r}): "
                f"{detail or resp.reason_phrase}"
            )
        ctype = resp.headers.get("content-type", "")
        if "application/json" in ctype:
            body = resp.json()
            b64 = body.get("audio_base64") or body.get("wav_base64") or body.get("audio")
            if not b64:
                raise ValueError(f"JSON TTS response missing audio_base64 field: {list(body)}")
            wav_bytes = base64.b64decode(b64)
        else:
            wav_bytes = resp.content
        samples, sr = decode_wav_bytes(wav_bytes)
        return AudioBuffer(samples=samples, sample_rate=sr)

    async def close(self) -> None:
        await self._client.aclose()


# Backwards-compatible alias emphasizing heterogeneous multi-TTS HTTP support
HTTPMultiEndpointTTSProvider = Qwen3TTSProvider


class MockTTSProvider(TTSProvider):
    """Fast local Mock TTS that synthesizes distinct harmonic speech-like waveforms per voice.

    Duration scales realistically with ZH character / EN word count so alignment,
    barge-in truncation, fade-outs, and stereo rendering can be verified end-to-end.
    """

    name = "mock-tts"

    def __init__(self, sample_rate: int = 16000, cache_dir: str | Path | None = None) -> None:
        self.sample_rate = sample_rate
        self._cache = _TTSDiskCache(cache_dir)

    async def synthesize(
        self,
        text: str,
        voice: VoiceProfile,
        language: str = "zh",
        style_instruct: str | None = None,
        seed: int | None = None,
        use_cache: bool = True,
        cache_variant: int | None = None,
    ) -> AudioBuffer:
        cache_key = (self.name, voice.voice_id, language, text, self.sample_rate, cache_variant)
        if use_cache:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        # Realistic speech duration heuristic: ~210ms per CJK char, ~340ms per EN word
        cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        latin_words = [w for w in text.replace(",", " ").replace(".", " ").split() if any(c.isascii() and c.isalpha() for c in w)]
        est_ms = int(max(260, cjk_count * 210 + len(latin_words) * 340))

        n_samples = int(self.sample_rate * est_ms / 1000.0)
        t = np.arange(n_samples, dtype=np.float32) / float(self.sample_rate)

        # Deterministic fundamental frequency per voice (female higher, male lower)
        h = int(hashlib.md5(voice.voice_id.encode("utf-8")).hexdigest()[:8], 16)
        base_f0 = 215.0 + (h % 45) if voice.gender == "female" else 125.0 + (h % 40)

        # Subtle natural variation across cache_variant / uncached calls so tests can verify prosody diversity
        if not use_cache:
            var_salt = int(hashlib.md5(f"{voice.voice_id}:{text}:{id(t)}".encode("utf-8")).hexdigest()[:6], 16) % 17
            base_f0 += (var_salt - 8) * 1.1
        elif cache_variant is not None:
            base_f0 += ((cache_variant % 11) - 5) * 1.3

        # Syllable-like amplitude envelope (4.5 Hz modulation) + gentle pitch vibrato
        env = 0.55 + 0.45 * np.sin(2.0 * math.pi * 4.5 * t)
        f0_mod = base_f0 * (1.0 + 0.04 * np.sin(2.0 * math.pi * 2.2 * t))
        phase = np.cumsum(2.0 * math.pi * f0_mod / self.sample_rate)
        wav = (
            0.60 * np.sin(phase)
            + 0.28 * np.sin(2.0 * phase)
            + 0.12 * np.sin(3.0 * phase)
        ) * env

        # Gentle 15ms onset/offset ramps
        ramp = min(int(self.sample_rate * 0.015), n_samples // 4)
        if ramp > 1:
            wav[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            wav[-ramp:] *= np.linspace(1.0, 0.0, ramp, dtype=np.float32)

        wav = (wav * 0.25).astype(np.float32)
        audio = AudioBuffer(samples=wav, sample_rate=self.sample_rate)
        if use_cache:
            self._cache.put(cache_key, audio)
        return audio
