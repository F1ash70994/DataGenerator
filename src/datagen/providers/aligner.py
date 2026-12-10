from __future__ import annotations

import asyncio
import base64
import logging
import re
from typing import Any

import httpx
import numpy as np

from datagen.audio.ops import encode_wav_bytes
from datagen.core.config import AlignerConfig
from datagen.core.schema import WordTimestamp
from datagen.providers.base import AlignerProvider, AudioBuffer

logger = logging.getLogger(__name__)

# Matches CJK characters individually OR Latin word/number chunks
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_PUNCT_RE = re.compile(r"[，。！？、；：,.!?;:…]+")


def tokenize_bilingual(text: str) -> list[str]:
    """Split bilingual ZH/EN text into CJK characters and English words."""
    return _TOKEN_RE.findall(text)


def join_bilingual_tokens(tokens: list[str]) -> str:
    """Join bilingual tokens cleanly (no space between CJK chars, space between Latin words)."""
    if not tokens:
        return ""
    out: list[str] = [tokens[0]]
    for tok in tokens[1:]:
        prev = out[-1]
        prev_is_latin = prev[-1].isascii() and prev[-1].isalnum()
        curr_is_latin = tok[0].isascii() and tok[0].isalnum()
        if prev_is_latin and curr_is_latin:
            out.append(" " + tok)
        else:
            out.append(tok)
    return "".join(out)


def _token_weight(tok: str) -> float:
    if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
        return 1.0
    return max(0.75, 0.28 * len(tok))


def _active_speech_bounds_ms(audio: AudioBuffer, threshold: float = 0.008) -> tuple[int, int]:
    """Detect approximate active speech start/end in ms to avoid weighting leading/trailing silence."""
    total_ms = audio.duration_ms
    if total_ms <= 0 or len(audio.samples) == 0:
        return 0, 0
    abs_wav = np.abs(audio.samples)
    idx = np.where(abs_wav >= threshold)[0]
    if len(idx) == 0:
        return 0, total_ms
    start_ms = int(round(idx[0] * 1000.0 / audio.sample_rate))
    end_ms = int(round((idx[-1] + 1) * 1000.0 / audio.sample_rate))
    return start_ms, max(start_ms + 1, end_ms)


class ProportionalAligner(AlignerProvider):
    """Zero-dependency bilingual token aligner estimating timestamps from active speech bounds."""

    name = "proportional-aligner"

    async def align(
        self,
        audio: AudioBuffer,
        text: str,
        language: str = "zh",
    ) -> list[WordTimestamp]:
        tokens = tokenize_bilingual(text)
        if not tokens:
            return []

        start_ms, end_ms = _active_speech_bounds_ms(audio)
        span_ms = max(1, end_ms - start_ms)

        weights = [_token_weight(tok) for tok in tokens]
        total_w = sum(weights) or 1.0

        timestamps: list[WordTimestamp] = []
        cursor = float(start_ms)
        for tok, w in zip(tokens, weights):
            dur = span_ms * (w / total_w)
            t0 = int(round(cursor))
            cursor += dur
            t1 = int(round(cursor))
            timestamps.append(WordTimestamp(text=tok, start_ms=t0, end_ms=max(t0 + 1, t1)))

        if timestamps:
            timestamps[-1].end_ms = max(timestamps[-1].start_ms + 1, end_ms)
        return timestamps


class HTTPAlignerProvider(AlignerProvider):
    """Client for a local FunASR / WhisperX / CTC forced-alignment HTTP endpoint.

    Expected endpoint contract:
      POST {endpoint}/align
      JSON body: {"audio_base64": "<wav>", "text": "...", "language": "zh"|"en"}
      Response:  {"timestamps": [{"text": "...", "start_ms": 120, "end_ms": 280}, ...]}

    Falls back gracefully to ProportionalAligner if an endpoint call fails or returns empty.
    """

    name = "http-aligner"

    def __init__(self, cfg: AlignerConfig) -> None:
        self.cfg = cfg
        self._endpoints = [u.rstrip("/") for u in cfg.endpoints]
        self._sems = [asyncio.Semaphore(max(1, cfg.max_concurrency_per_endpoint)) for _ in self._endpoints]
        self._rr = 0
        self._fallback = ProportionalAligner()
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(cfg.timeout_s))

    async def align(
        self,
        audio: AudioBuffer,
        text: str,
        language: str = "zh",
    ) -> list[WordTimestamp]:
        if not self._endpoints:
            return await self._fallback.align(audio, text, language)

        idx = self._rr % len(self._endpoints)
        self._rr += 1
        url = f"{self._endpoints[idx]}/align"
        wav_b64 = base64.b64encode(encode_wav_bytes(audio.samples, audio.sample_rate)).decode("ascii")
        payload: dict[str, Any] = {"audio_base64": wav_b64, "text": text, "language": language}

        try:
            async with self._sems[idx]:
                resp = await self._client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                raw_ts = data.get("timestamps", [])
                if raw_ts:
                    return [WordTimestamp.model_validate(item) for item in raw_ts]
        except Exception as exc:
            logger.warning("HTTP aligner failed (%s), falling back to ProportionalAligner.", exc)

        return await self._fallback.align(audio, text, language)

    async def close(self) -> None:
        await self._client.aclose()


def find_prefix_end_ms(
    timestamps: list[WordTimestamp],
    spoken_prefix: str,
    fallback_duration_ms: int,
) -> int:
    """Locate the millisecond offset where `spoken_prefix` finishes in `timestamps`."""
    prefix_tokens = tokenize_bilingual(spoken_prefix)
    if not timestamps or not prefix_tokens:
        return int(fallback_duration_ms * 0.55)

    n = min(len(prefix_tokens), len(timestamps))
    # Match greedily from the start (robust to minor aligner normalization differences)
    matched_idx = n - 1
    p_idx = 0
    for i, ts in enumerate(timestamps):
        if p_idx >= len(prefix_tokens):
            break
        if ts.text.lower() == prefix_tokens[p_idx].lower():
            matched_idx = i
            p_idx += 1

    # If exact match matched most tokens, trust matched_idx; otherwise use proportional count n
    idx = matched_idx if p_idx >= max(1, int(len(prefix_tokens) * 0.6)) else max(0, n - 1)
    return timestamps[idx].end_ms


def slice_text_until_ms(
    timestamps: list[WordTimestamp],
    cutoff_ms: int,
) -> str:
    """Reconstruct the exact spoken text whose midpoint falls before `cutoff_ms`."""
    kept: list[str] = []
    for ts in timestamps:
        mid_ms = (ts.start_ms + ts.end_ms) / 2.0
        if mid_ms <= cutoff_ms:
            kept.append(ts.text)
    return join_bilingual_tokens(kept)
