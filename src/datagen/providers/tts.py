from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from datagen.audio.ops import decode_wav_bytes, load_wav, save_wav
from datagen.core.config import TTSEndpointConfig
from datagen.core.schema import VoiceProfile
from datagen.providers.base import AudioBuffer, TTSProvider

logger = logging.getLogger(__name__)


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

    def __init__(self, endpoints: list[str], max_concurrency_per_endpoint: int) -> None:
        if not endpoints:
            raise ValueError("TTS provider requires at least one endpoint URL.")
        self._max_conc = max(1, max_concurrency_per_endpoint)
        self._slots: dict[str, _EndpointSlot] = {}
        self.set_endpoints(endpoints)

    def set_endpoints(self, endpoints: list[str]) -> None:
        normalized = [u.rstrip("/") for u in endpoints if u.strip()]
        if not normalized:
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


class Qwen3TTSProvider(TTSProvider):
    """Multi-endpoint async client for locally deployed Qwen3-TTS (and OpenAI-speech compat servers).

    Supports live endpoint hot-reload via `set_endpoints()` for elastic multi-GPU scaling.
    """

    def __init__(self, cfg: TTSEndpointConfig, cache_dir: str | Path | None = None) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self._pool = _LeastInflightPool(cfg.endpoints, cfg.max_concurrency_per_endpoint)
        self._cache = _TTSDiskCache(cache_dir)
        headers: dict[str, str] = {}
        if cfg.api_key and cfg.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(cfg.timeout_s),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
        )

    def set_endpoints(self, endpoints: list[str]) -> None:
        """Hot-update active TTS worker URLs; removed URLs stop receiving new requests and drain cleanly."""
        self._pool.set_endpoints(endpoints)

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
    ) -> AudioBuffer:
        instruct = style_instruct or voice.instruct
        cache_key = (
            self.name,
            self.cfg.model,
            self.cfg.api_format,
            voice.voice_id,
            voice.speaker_name,
            voice.ref_audio_path,
            language,
            instruct,
            text,
            seed,
        )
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
                async with slot.sem:
                    audio = await self._request_once(
                        endpoint=slot.url,
                        text=text,
                        voice=voice,
                        language=language,
                        instruct=instruct,
                        seed=seed,
                    )
                self._cache.put(cache_key, audio)
                return audio
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    await asyncio.sleep(0.4 * (2**attempt))
            finally:
                slot.inflight -= 1
                if slot.draining and slot.inflight <= 0:
                    self._pool._slots.pop(slot.url, None)

        raise RuntimeError(f"TTS [{self.name}] failed after retries: {last_err}")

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
                "language": lang_name,
            }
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
        resp.raise_for_status()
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
    ) -> AudioBuffer:
        cache_key = (self.name, voice.voice_id, language, text, self.sample_rate)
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
        self._cache.put(cache_key, audio)
        return audio
