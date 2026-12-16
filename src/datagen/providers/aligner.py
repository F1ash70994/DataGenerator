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
_PUNCT_PAUSE_RE = re.compile(r"([，、；：,;:])|([。！？!?…]+)")
_MINOR_PAUSE_WEIGHT = 1.6
_MAJOR_PAUSE_WEIGHT = 2.4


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
    """Zero-dependency bilingual token aligner estimating timestamps from active speech bounds.

    Accounts for approximate punctuation pause durations (commas / sentence breaks) as a fallback
    when no neural forced aligner (e.g. Qwen3-ForcedAligner-0.6B) is configured.
    """

    name = "proportional-aligner"

    async def align(
        self,
        audio: AudioBuffer,
        text: str,
        language: str = "zh",
    ) -> list[WordTimestamp]:
        # Build token + pause-after-token sequence from original text
        entries: list[tuple[str, float, float]] = []  # (token, token_weight, trailing_pause_weight)
        matches = list(_TOKEN_RE.finditer(text))
        if not matches:
            return []

        for idx, m in enumerate(matches):
            tok = m.group(0)
            gap_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            between = text[m.end() : gap_end]
            pause_w = 0.0
            if idx < len(matches) - 1 and between:
                if any(ch in between for ch in "。！？!?…"):
                    pause_w = _MAJOR_PAUSE_WEIGHT
                elif any(ch in between for ch in "，、；：,;:"):
                    pause_w = _MINOR_PAUSE_WEIGHT
            entries.append((tok, _token_weight(tok), pause_w))

        start_ms, end_ms = _active_speech_bounds_ms(audio)
        span_ms = max(1, end_ms - start_ms)

        total_w = sum(tw + pw for _, tw, pw in entries) or 1.0

        timestamps: list[WordTimestamp] = []
        cursor = float(start_ms)
        for tok, tw, pw in entries:
            t0 = int(round(cursor))
            cursor += span_ms * (tw / total_w)
            t1 = int(round(cursor))
            timestamps.append(WordTimestamp(text=tok, start_ms=t0, end_ms=max(t0 + 1, t1)))
            cursor += span_ms * (pw / total_w)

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


def snap_cutoff_to_word_boundary(
    timestamps: list[WordTimestamp],
    target_cutoff_ms: int,
    min_cutoff_ms: int,
    max_cutoff_ms: int,
    duration_ms: int,
    tail_pad_ms: int = 15,
) -> int:
    """Snap a barge-in cutoff cleanly to the boundary between two spoken words/characters.

    Prevents slicing mid-syllable and prevents audible extra characters bleeding past `actual_spoken_text`.
    """
    if not timestamps:
        return min(duration_ms, max(min_cutoff_ms, target_cutoff_ms))

    # Candidate cutoffs right after each token finishes, without intruding into the next token
    candidates: list[int] = []
    for i, ts in enumerate(timestamps):
        if i + 1 < len(timestamps):
            next_start = timestamps[i + 1].start_ms
            # If target_cutoff_ms already lands cleanly inside an inter-word silence/comma pause, keep it!
            if ts.end_ms <= target_cutoff_ms <= next_start and min_cutoff_ms <= target_cutoff_ms <= max_cutoff_ms:
                return min(duration_ms, target_cutoff_ms)
            # Stay cleanly between ts.end_ms and next_start
            if next_start > ts.end_ms:
                cut = min(ts.end_ms + tail_pad_ms, next_start)
            else:
                cut = ts.end_ms
        else:
            cut = min(duration_ms, ts.end_ms + tail_pad_ms)
        candidates.append(min(duration_ms, cut))

    in_range = [c for c in candidates if min_cutoff_ms <= c <= max_cutoff_ms]
    if in_range:
        return min(in_range, key=lambda c: abs(c - target_cutoff_ms))

    # If no boundary falls strictly inside [min, max], pick the earliest boundary >= min_cutoff_ms
    after_min = [c for c in candidates if c >= min_cutoff_ms]
    if after_min:
        return min(duration_ms, after_min[0])

    return min(duration_ms, max(min_cutoff_ms, target_cutoff_ms))


def slice_text_until_ms(
    timestamps: list[WordTimestamp],
    cutoff_ms: int,
    full_text: str | None = None,
) -> str:
    """Reconstruct the exact spoken text whose midpoint falls before `cutoff_ms`.

    When `full_text` is provided, maps the kept tokens back to a clean prefix of `full_text`
    so original punctuation inside the spoken portion is preserved.
    """
    kept: list[str] = []
    for ts in timestamps:
        mid_ms = (ts.start_ms + ts.end_ms) / 2.0
        if mid_ms <= cutoff_ms:
            kept.append(ts.text)
    if not kept:
        return ""

    if full_text:
        pos = 0
        matched_end = 0
        low_full = full_text.lower()
        all_matched = True
        for tok in kept:
            low_tok = tok.lower()
            idx = low_full.find(low_tok, pos)
            if idx == -1:
                all_matched = False
                break
            pos = idx + len(low_tok)
            matched_end = pos
        if all_matched and matched_end > 0:
            return full_text[:matched_end]

    return join_bilingual_tokens(kept)
