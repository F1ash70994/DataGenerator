from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from datagen.core.config import LLMEndpointConfig
from datagen.providers.base import TextLLMProvider

logger = logging.getLogger(__name__)

_NON_RETRYABLE_STATUSES = {401, 403, 404, 422}
_RETRYABLE_STATUSES = {408, 409, 429, 500, 502, 503, 504}


class _NonRetryableLLMError(RuntimeError):
    """Raised on fatal client errors (401/403/404/422 or bad request) that should fail fast."""


class _AsyncRPMLimiter:
    """Lightweight async pacing limiter enforcing a max requests-per-minute rate."""

    def __init__(self, rpm: float) -> None:
        self._min_interval = 60.0 / max(1e-3, float(rpm))
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait_s = self._next_allowed - now
            if wait_s > 0:
                await asyncio.sleep(wait_s)
                now = time.monotonic()
            self._next_allowed = max(now, self._next_allowed) + self._min_interval


@dataclass
class LLMUsageStats:
    requests: int = 0
    errors: int = 0
    retries: int = 0
    rate_limited: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_latency_s: float = 0.0

    def summary(self, name: str) -> str:
        avg_s = self.total_latency_s / max(1, self.requests)
        return (
            f"LLM[{name}] req={self.requests} err={self.errors} retry={self.retries} "
            f"429={self.rate_limited} avg={avg_s:.2f}s "
            f"tokens(in={self.prompt_tokens}, out={self.completion_tokens}, cached={self.cached_tokens})"
        )


def _extract_message_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"LLM response missing choices: {str(data)[:300]}")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _parse_retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        val = float(raw.strip())
        if val > 0:
            return min(30.0, max(0.5, val))
    except ValueError:
        pass
    return None


class OpenAICompatLLM(TextLLMProvider):
    """Unified Text LLM client for local vLLM/SGLang/Ollama and external OpenAI-compatible APIs.

    Production features for external gateways:
      - Classified retry & backoff: respects HTTP 429 `Retry-After` + jitter; fails fast on 401/403/404.
      - Automatic `response_format: json_object` fallback if an API gateway rejects JSON mode.
      - Optional async RPM rate limiter alongside concurrency semaphore.
      - Token usage & latency accounting + lightweight startup `probe()`.
    """

    def __init__(self, cfg: LLMEndpointConfig) -> None:
        self.cfg = cfg
        self.name = cfg.name
        self._sem = asyncio.Semaphore(max(1, cfg.max_concurrency))
        self._rpm_limiter = _AsyncRPMLimiter(cfg.rpm_limit) if (cfg.rpm_limit and cfg.rpm_limit > 0) else None
        self._supports_json_mode = bool(cfg.supports_json_mode)
        self._extra_body = dict(cfg.extra_body or {})
        self.stats = LLMUsageStats()

        headers = {"Content-Type": "application/json"}
        if cfg.api_key and cfg.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        connect_t = min(15.0, float(cfg.timeout_s))
        write_t = min(30.0, float(cfg.timeout_s))
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(
                connect=connect_t,
                read=float(cfg.timeout_s),
                write=write_t,
                pool=write_t,
            ),
            limits=httpx.Limits(
                max_connections=max(32, cfg.max_concurrency * 2),
                max_keepalive_connections=max(16, cfg.max_concurrency),
            ),
        )

    def _record_usage(self, data: dict[str, Any], latency_s: float) -> None:
        self.stats.requests += 1
        self.stats.total_latency_s += latency_s
        usage = data.get("usage")
        if isinstance(usage, dict):
            self.stats.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.stats.completion_tokens += int(usage.get("completion_tokens") or 0)
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                self.stats.cached_tokens += int(details.get("cached_tokens") or 0)
            elif "prompt_cache_hit_tokens" in usage:
                self.stats.cached_tokens += int(usage.get("prompt_cache_hit_tokens") or 0)

    async def probe(self) -> float:
        """Send a minimal request at startup to verify gateway connectivity, API key, and model name."""
        t0 = time.monotonic()
        await self.generate(
            messages=[{"role": "user", "content": "Reply OK."}],
            json_mode=False,
            temperature=0.0,
            max_tokens=32,
        )
        return time.monotonic() - t0

    async def generate(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int = 2048,
    ) -> str:
        max_attempts = max(1, int(self.cfg.max_retries) + 1)
        last_err: Exception | None = None

        async with self._sem:
            for attempt in range(max_attempts):
                if self._rpm_limiter is not None:
                    await self._rpm_limiter.acquire()

                use_json = bool(json_mode and self._supports_json_mode)
                payload: dict[str, Any] = {
                    "model": self.cfg.model,
                    "messages": messages,
                    "temperature": self.cfg.temperature if temperature is None else temperature,
                    "max_tokens": max_tokens,
                }
                if use_json:
                    payload["response_format"] = {"type": "json_object"}
                if self._extra_body:
                    payload.update(self._extra_body)

                t0 = time.monotonic()
                retry_delay: float | None = None
                try:
                    resp = await self._client.post("/chat/completions", json=payload)
                    status = resp.status_code
                    if status >= 400:
                        detail = resp.text.strip()[:400]
                        detail_low = detail.lower()
                        if status == 400 and use_json and (
                            "response_format" in detail_low or "json_object" in detail_low
                        ):
                            logger.warning(
                                "LLM [%s] gateway rejected response_format=json_object; disabling json_mode and retrying.",
                                self.name,
                            )
                            self._supports_json_mode = False
                            if attempt + 1 < max_attempts:
                                self.stats.retries += 1
                                continue
                        if status == 400 and "thinking" in self._extra_body and "thinking" in detail_low:
                            logger.warning(
                                "LLM [%s] gateway rejected extra_body.thinking; dropping it and retrying.",
                                self.name,
                            )
                            self._extra_body.pop("thinking", None)
                            if attempt + 1 < max_attempts:
                                self.stats.retries += 1
                                continue
                        if status in _NON_RETRYABLE_STATUSES or (status < 500 and status not in _RETRYABLE_STATUSES):
                            self.stats.errors += 1
                            raise _NonRetryableLLMError(
                                f"LLM [{self.name}] non-retryable HTTP {status} from {resp.request.url}: {detail}"
                            )
                        if status == 429:
                            self.stats.rate_limited += 1
                            ra = _parse_retry_after(resp)
                            retry_delay = ra if ra is not None else min(20.0, 1.0 * (2**attempt)) + random.uniform(
                                0.1, 0.7
                            )
                        else:
                            retry_delay = min(15.0, 0.5 * (2**attempt)) + random.uniform(0.05, 0.4)
                        raise RuntimeError(f"HTTP {status} from {resp.request.url}: {detail}")

                    data = resp.json()
                    content = _extract_message_content(data)
                    if not content.strip():
                        choice0 = (data.get("choices") or [{}])[0]
                        finish_reason = choice0.get("finish_reason")
                        rc = (choice0.get("message") or {}).get("reasoning_content") or ""
                        raise RuntimeError(
                            f"Empty message.content (finish_reason={finish_reason}, reasoning_chars={len(str(rc))})"
                        )
                    self._record_usage(data, time.monotonic() - t0)
                    return content
                except _NonRetryableLLMError:
                    raise
                except Exception as exc:
                    last_err = exc
                    if attempt + 1 < max_attempts:
                        self.stats.retries += 1
                        wait_s = (
                            retry_delay
                            if retry_delay is not None
                            else min(15.0, 0.5 * (2**attempt)) + random.uniform(0.05, 0.4)
                        )
                        await asyncio.sleep(wait_s)
                    else:
                        self.stats.errors += 1
        raise RuntimeError(f"LLM [{self.name}] failed after {max_attempts} attempt(s): {last_err}")

    async def close(self) -> None:
        await self._client.aclose()


class MockTextLLM(TextLLMProvider):
    """Deterministic bilingual Mock LLM generating realistic full-duplex scripts for local testing."""

    name = "mock-text-llm"

    async def generate(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int = 2048,
    ) -> str:
        prompt = "\n".join(m.get("content", "") for m in messages)
        if "STAGE: causal_qc" in prompt:
            return json.dumps(
                {
                    "passed": True,
                    "user_leakage": False,
                    "assistant_hallucination": False,
                    "reason": "Mock causal check passed.",
                },
                ensure_ascii=False,
            )

        lang = "en" if "LANGUAGE: en" in prompt else "zh"

        m = re.search(r"PATTERN:\s*([a-z_]+)", prompt)
        pattern = m.group(1) if m else "low_latency_turn"

        user_prompt = messages[-1].get("content", "") if messages else prompt
        if pattern == "multi_turn_mixed":
            dynamic_turns = self._build_dynamic_mixed_turns(user_prompt=user_prompt, lang=lang)
            if dynamic_turns:
                return json.dumps({"turns": dynamic_turns}, ensure_ascii=False)

        turns = self._build_mock_turns(pattern=pattern, lang=lang)
        if "STAGE: barge_in_pass1" in prompt:
            cut_idx = 4 if pattern == "multi_turn_mixed" else 2
            return json.dumps({"turns": turns[:cut_idx]}, ensure_ascii=False)
        if "STAGE: barge_in_pass2" in prompt:
            cut_idx = 4 if pattern == "multi_turn_mixed" else 2
            return json.dumps({"turns": turns[cut_idx:]}, ensure_ascii=False)
        return json.dumps({"turns": turns}, ensure_ascii=False)

    def _build_dynamic_mixed_turns(self, user_prompt: str, lang: str) -> list[dict[str, Any]]:
        """Parse dynamic turn-by-turn schedule from multi_turn_mixed prompts so every random combo is mock-testable."""
        pat_zh = re.compile(r"^-\s*第\s*(\d+)\s*轮\s*(user|assistant).*?event_type='([a-z_]+)'")
        pat_en = re.compile(r"^-\s*Turn\s*(\d+)\s*(user|assistant).*?event_type='([a-z_]+)'")
        parsed_slots: list[tuple[int, str, str, bool, bool]] = []
        for raw_line in user_prompt.splitlines():
            line = raw_line.strip()
            m = pat_en.match(line) if lang == "en" else pat_zh.match(line)
            if not m:
                continue
            tid = int(m.group(1))
            spk = m.group(2)
            ev = m.group(3)
            is_cut = "spoken_prefix" in line
            is_early_cut = is_cut and ("15%" in line or "15%-" in line)
            parsed_slots.append((tid, spk, ev, is_cut, is_early_cut))
        if not parsed_slots:
            return []

        turns: list[dict[str, Any]] = []
        for idx, (tid, spk, ev, is_cut, is_early_cut) in enumerate(parsed_slots):
            prev_ev = parsed_slots[idx - 1][2] if idx > 0 else ""
            if lang == "en":
                if is_cut:
                    if is_early_cut:
                        prefix = "Sure, let me check tomorrow's nonstop flights to Denver"
                        suffix = ". There is a ten thirty morning flight and an afternoon flight with extra legroom."
                    else:
                        prefix = "There is a three twenty nonstop flight to Denver for two hundred sixty dollars"
                        suffix = ", and a six fifteen evening flight for two hundred eighty with free carry-on."
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "normal",
                            "text": f"{prefix}{suffix}",
                            "spoken_prefix": prefix,
                            "unspoken_suffix": suffix,
                        }
                    )
                elif ev == "user_hesitation":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "user_hesitation",
                            "text": "I want to reschedule my dentist visit to... uh, next Thursday afternoon if open.",
                            "hesitation_parts": [
                                "I want to reschedule my dentist visit to",
                                "uh, next Thursday afternoon if open.",
                            ],
                        }
                    )
                elif ev == "user_backchannel":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "user_backchannel",
                            "text": "There are several nonstop flights to Denver next Friday afternoon, starting around two hundred forty dollars in economy with free carry-on.",
                            "backchannels": [{"speaker": "user", "text": "uh-huh", "trigger_ratio": 0.48}],
                        }
                    )
                elif ev == "assistant_backchannel":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "assistant_backchannel",
                            "text": "I am planning a weekend family trip to Portland and want a quiet hotel near the riverfront with easy parking and good local coffee shops nearby.",
                            "backchannels": [{"speaker": "assistant", "text": "got it", "trigger_ratio": 0.52}],
                        }
                    )
                elif ev == "bystander_during_user":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "bystander_during_user",
                            "text": "Can you check direct afternoon trains leaving for Boston this Friday?",
                            "background_speeches": [
                                {"text": "Did you remember to water the patio plants before heading out?", "trigger_ratio": 0.24, "speaker_idx": 1}
                            ],
                        }
                    )
                elif ev == "bystander_during_assistant":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "bystander_during_assistant",
                            "text": "The direct train to Boston departs at two fifteen and arrives around six thirty, with plenty of standard seats left.",
                            "background_speeches": [
                                {"text": "Let us grab sushi downstairs right after the design review wraps up.", "trigger_ratio": 0.30, "speaker_idx": 1}
                            ],
                        }
                    )
                elif ev == "double_start" and spk == "assistant":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "double_start",
                            "text": "Would you also like me to add a reminder for your departure gate?",
                        }
                    )
                elif ev == "double_start" and spk == "user":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "double_start",
                            "text": "Oh actually, can you check hotel options near downtown too?",
                        }
                    )
                elif ev == "barge_in_modify":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "barge_in_modify",
                            "text": "Actually switch that to Saturday morning instead, and make it a window seat.",
                        }
                    )
                elif ev == "barge_in_correction":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "barge_in_correction",
                            "text": "Wait, I meant Seattle rather than Denver, sorry about that.",
                        }
                    )
                elif ev == "barge_in_pivot":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "barge_in_pivot",
                            "text": "Let's go with that three twenty option, does it include a checked bag?",
                        }
                    )
                elif ev == "barge_in_stop":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "barge_in_stop",
                            "text": "Okay stop, that is enough for now, thanks.",
                        }
                    )
                elif prev_ev == "barge_in_stop":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "normal",
                            "text": "Sure, stopping now.",
                        }
                    )
                elif spk == "user":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "normal",
                            "text": "Could you check the best afternoon option and let me know the total price?",
                        }
                    )
                else:
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "normal",
                            "text": "Got it, I have updated your request and the afternoon option comes to two hundred sixty dollars total.",
                        }
                    )
            else:
                if is_cut:
                    if is_early_cut:
                        prefix = "好的，我帮您查一下明天北京到上海的高铁票"
                        suffix = "。目前中午十二点左右有复兴号二等座余票，下午两点还有一班直达车。"
                    else:
                        prefix = "下午两点十分有一班经济舱六百五十元，直飞只需要两个半小时"
                        suffix = "，另外晚上六点半还有一班七百二十元，都包含二十公斤托运行李额。"
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "normal",
                            "text": f"{prefix}{suffix}",
                            "spoken_prefix": prefix,
                            "unspoken_suffix": suffix,
                        }
                    )
                elif ev == "user_hesitation":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "user_hesitation",
                            "text": "帮我查一下下周五从北京飞……嗯，飞成都或者重庆的直飞航班。",
                            "hesitation_parts": [
                                "帮我查一下下周五从北京飞",
                                "嗯，飞成都或者重庆的直飞航班。",
                            ],
                        }
                    )
                elif ev == "user_backchannel":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "user_backchannel",
                            "text": "下周五飞成都的直飞航班挺多的，上午九点和十一点各有两班，票价大概在七百到九百元之间。",
                            "backchannels": [{"speaker": "user", "text": "嗯", "trigger_ratio": 0.48}],
                        }
                    )
                elif ev == "assistant_backchannel":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "assistant_backchannel",
                            "text": "我周末想带家里人去杭州玩两天，主要是逛逛西湖吃点本地菜，顺便找个离景区近又安静的酒店住一晚。",
                            "backchannels": [{"speaker": "assistant", "text": "嗯嗯", "trigger_ratio": 0.50}],
                        }
                    )
                elif ev == "bystander_during_user":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "bystander_during_user",
                            "text": "帮我查一下明天下午北京去深圳的直飞航班。",
                            "background_speeches": [
                                {"text": "阳台那盆绿萝好几天没浇水了，待会儿记得浇一下。", "trigger_ratio": 0.24, "speaker_idx": 1}
                            ],
                        }
                    )
                elif ev == "bystander_during_assistant":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "bystander_during_assistant",
                            "text": "明天下午北京飞深圳两点半和四点十分各有一班直飞，经济舱目前都有充足余票。",
                            "background_speeches": [
                                {"text": "晚上咱们去小区门口新开的那家潮汕牛肉火锅吧。", "trigger_ratio": 0.30, "speaker_idx": 1}
                            ],
                        }
                    )
                elif ev == "double_start" and spk == "assistant":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "double_start",
                            "text": "请问还需要帮您顺便查一下机场大巴时刻表吗？",
                        }
                    )
                elif ev == "double_start" and spk == "user":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "double_start",
                            "text": "哦对了，帮我顺便看看目的地附近安静点的酒店。",
                        }
                    )
                elif ev == "barge_in_modify":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "barge_in_modify",
                            "text": "哎改一下，我不要中午的了，帮我换查明天晚上六点以后的商务座。",
                        }
                    )
                elif ev == "barge_in_correction":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "barge_in_correction",
                            "text": "不对不对，我说错了，是要去重庆不是成都。",
                        }
                    )
                elif ev == "barge_in_pivot":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "barge_in_pivot",
                            "text": "就两点十分那个吧，请问含托运行李额吗？",
                        }
                    )
                elif ev == "barge_in_stop":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "barge_in_stop",
                            "text": "行了行了，不用念了，停一下。",
                        }
                    )
                elif prev_ev == "barge_in_stop":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "normal",
                            "text": "好的，已停止播报。",
                        }
                    )
                elif spk == "user":
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "user",
                            "event_type": "normal",
                            "text": "那帮我看看最合适的一班，确认一下总价是多少。",
                        }
                    )
                else:
                    turns.append(
                        {
                            "turn_id": tid,
                            "speaker": "assistant",
                            "event_type": "normal",
                            "text": "好的，已经按您的最新要求为您查好了，这班机票含税总价是七百元，现在可以随时预订。",
                        }
                    )
        return turns

    def _build_mock_turns(self, pattern: str, lang: str) -> list[dict[str, Any]]:
        if lang == "en":
            return self._en_turns(pattern)
        return self._zh_turns(pattern)

    def _zh_turns(self, pattern: str) -> list[dict[str, Any]]:
        if pattern == "user_hesitation_hold":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "user_hesitation",
                    "text": "我想订一张去……嗯，下周三下午去上海的高铁票。",
                    "hesitation_parts": ["我想订一张去", "嗯，下周三下午去上海的高铁票。"],
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "好的，帮您查一下下周三下午前往上海的高铁车次，请问您有偏好的出发时间段吗？",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "两点到四点之间就行，二等座。",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "明白，下午两点半有一班复兴号，二等座还有余票，需要为您预订吗？",
                },
            ]

        if pattern == "barge_in_modify":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "帮我查一下明天中午北京到上海的高铁票。",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "好的，我帮您查一下明天北京到上海的高铁票。目前中午十二点左右有G一二三次和G一二五次复兴号，二等座都有余票。",
                    "spoken_prefix": "好的，我帮您查一下明天北京到上海的高铁票",
                    "unspoken_suffix": "。目前中午十二点左右有G一二三次和G一二五次复兴号，二等座都有余票。",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "barge_in_modify",
                    "text": "哎改一下，我不要中午的了，帮我查明天晚上六点以后出发的商务座。",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "明白，马上帮您换成明天晚上六点以后北京到上海的商务座车次，六点半和七点十分各有一班有余票。",
                },
            ]

        if pattern == "barge_in_correction":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "帮我看看明天北京的天气怎么样。",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "明天北京天气晴朗，最高气温二十八度，紫外线较强，建议您出门做好防晒措施并多喝水。",
                    "spoken_prefix": "明天北京天气晴朗，最高气温二十八度",
                    "unspoken_suffix": "，紫外线较强，建议您出门做好防晒措施并多喝水。",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "barge_in_correction",
                    "text": "哎不对不对，我说错了，我要查的是南京不是北京。",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "不好意思，帮您换成南京。明天南京多云转小雨，最高气温二十二度，出门记得带伞。",
                },
            ]

        if pattern == "barge_in_pivot":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "给我介绍一下这个会员套餐有哪些权益。",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "这个年卡会员包含每月两张免邮券，专属客服通道，全场九五折优惠以及免费退换货服务。",
                    "spoken_prefix": "这个年卡会员包含每月两张免邮券，专属客服通道",
                    "unspoken_suffix": "，全场九五折优惠以及免费退换货服务。",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "barge_in_pivot",
                    "text": "等等，你先告诉我一年多少钱吧。",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "年卡目前活动价是一百二十八元一年，折合每个月十块多。",
                },
            ]

        if pattern == "barge_in_stop":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "念一下今天早上的财经新闻摘要。",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "第一条，今日早盘三大指数小幅高开，新能源与半导体板块领涨，成交额较昨日同期放大两成。",
                    "spoken_prefix": "第一条，今日早盘三大指数小幅高开",
                    "unspoken_suffix": "，新能源与半导体板块领涨，成交额较昨日同期放大两成。",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "barge_in_stop",
                    "text": "行了行了，不用念了，停一下。",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "好的，已停止播报。",
                },
            ]

        if pattern == "user_backchannel":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "怎么把手机里的照片快速传到电脑上？",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "user_backchannel",
                    "text": "最省事的办法有两种，第一种直接用数据线连电脑导出原图，第二种在同一局域网下用互传工具批量发送，速度都很快。",
                    "backchannels": [
                        {"speaker": "user", "text": "嗯", "trigger_ratio": 0.4},
                        {"speaker": "user", "text": "明白", "trigger_ratio": 0.75},
                    ],
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "好的，那我直接用数据线吧，谢谢。",
                },
            ]

        if pattern == "noise_interference":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "帮我说明一下明天会议的议程安排。",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "noise_interference",
                    "text": "明天上午九点半先同步项目进度，十点半由技术组汇报评测结果，最后半小时讨论下阶段排期。",
                    "inject_noise": True,
                    "noise_trigger_ratio": 0.45,
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "收到，我提前把评测数据整理好。",
                },
            ]

        if pattern == "bystander_during_user":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "bystander_during_user",
                    "text": "帮我查一下明天北京飞深圳早上的直飞航班。",
                    "background_speeches": [
                        {"text": "中午咱们去楼下吃面还是点外卖呀？", "trigger_ratio": 0.2, "speaker_idx": 1},
                        {"text": "去吃面吧，顺便买两杯咖啡回来。", "trigger_ratio": 0.58, "speaker_idx": 2},
                    ],
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "明天早上北京飞深圳的直飞航班有八点十五分和九点四十分两班，经济舱目前都有余票。",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "九点四十分那班挺合适的，帮我记到备忘录里。",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "好的，已经把明天九点四十分北京飞深圳的航班记进备忘录了。",
                },
            ]

        if pattern == "bystander_during_assistant":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "帮我说明一下明天上午项目评审的流程安排。",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "bystander_during_assistant",
                    "text": "明天上午九点半先由产品组介绍新版功能方案，十点十五分技术组同步压测数据，最后半小时确认上线排期。",
                    "background_speeches": [
                        {"text": "刚才快递放前台了，你记得下楼拿一下。", "trigger_ratio": 0.25, "speaker_idx": 1},
                        {"text": "好嘞，我开完会就下去取。", "trigger_ratio": 0.62, "speaker_idx": 2},
                    ],
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "收到，我提前把压测报告发群里。",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "好的，明天会议前十五分钟我再提醒您。",
                },
            ]

        if pattern == "assistant_backchannel":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "assistant_backchannel",
                    "text": "我周末想带家里人去杭州玩两天，主要是逛逛西湖，吃点本地菜，顺便找个离景区近一点又安静的酒店住一晚。",
                    "backchannels": [
                        {"speaker": "assistant", "text": "嗯嗯", "trigger_ratio": 0.42},
                        {"speaker": "assistant", "text": "明白", "trigger_ratio": 0.78},
                    ],
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "没问题，两天时间很充裕，我帮您按西湖周边安静酒店和经典本地菜馆整理一份轻松行程。",
                },
            ]

        if pattern == "double_start":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "帮我定个明天早上七点的闹钟。",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "好的，明天早上七点的闹钟已经设好了。",
                },
                {
                    "turn_id": 3,
                    "speaker": "assistant",
                    "event_type": "double_start",
                    "text": "请问还需要帮您播报明天的天气提醒吗？",
                },
                {
                    "turn_id": 4,
                    "speaker": "user",
                    "event_type": "double_start",
                    "text": "哦对了，再加一个七点半的备用闹钟。",
                },
                {
                    "turn_id": 5,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "好的，七点半的备用闹钟也给您加上了。",
                },
            ]

        if pattern == "multi_turn_mixed":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "user_hesitation",
                    "text": "我想查一下……嗯，下周五飞成都的航班。",
                    "hesitation_parts": ["我想查一下", "嗯，下周五飞成都的航班。"],
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "user_backchannel",
                    "text": "下周五飞成都的直飞航班挺多的，上午九点和十一点各有两班，票价大概在七百到九百元之间。",
                    "backchannels": [{"speaker": "user", "text": "嗯", "trigger_ratio": 0.5}],
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "帮我看下下午有没有便宜点的。",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "下午两点十分有一班经济舱六百五十元，另外晚上六点半还有一班七百二十元，都包含二十公斤托运行李额。",
                    "spoken_prefix": "下午两点十分有一班经济舱六百五十元",
                    "unspoken_suffix": "，另外晚上六点半还有一班七百二十元，都包含二十公斤托运行李额。",
                },
                {
                    "turn_id": 5,
                    "speaker": "user",
                    "event_type": "barge_in_pivot",
                    "text": "就两点十分那个吧，帮我先锁定一下。",
                },
                {
                    "turn_id": 6,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "好的，已经为您锁定下午两点十分飞成都的航班，请问乘机人还是您本人吗？",
                },
            ]

        # default: low_latency_turn
        return [
            {
                "turn_id": 1,
                "speaker": "user",
                "event_type": "normal",
                "text": "帮我把客厅空调调到二十五度。",
            },
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "好的，客厅空调已调至二十五度。",
            },
            {
                "turn_id": 3,
                "speaker": "user",
                "event_type": "normal",
                "text": "再顺便打开加湿器吧。",
            },
            {
                "turn_id": 4,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "没问题，加湿器已经开启，当前室内湿度百分之四十五。",
            },
        ]

    def _en_turns(self, pattern: str) -> list[dict[str, Any]]:
        if pattern == "user_hesitation_hold":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "user_hesitation",
                    "text": "I want to book a table for... uh, four people this Friday evening.",
                    "hesitation_parts": [
                        "I want to book a table for",
                        "uh, four people this Friday evening.",
                    ],
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Sure, four guests for this Friday evening. What time would you prefer?",
                },
            ]

        if pattern == "multi_turn_mixed":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "user_hesitation",
                    "text": "I want to check... uh, flights to Denver next Friday afternoon.",
                    "hesitation_parts": [
                        "I want to check",
                        "uh, flights to Denver next Friday afternoon.",
                    ],
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "user_backchannel",
                    "text": "There are several nonstop flights to Denver next Friday afternoon, starting around two hundred forty dollars in economy.",
                    "backchannels": [{"speaker": "user", "text": "uh-huh", "trigger_ratio": 0.5}],
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "What about something leaving after three p m?",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "There is a three twenty nonstop flight for two hundred sixty dollars, and a six fifteen evening flight for two hundred eighty with free carry-on.",
                    "spoken_prefix": "There is a three twenty nonstop flight for two hundred sixty dollars",
                    "unspoken_suffix": ", and a six fifteen evening flight for two hundred eighty with free carry-on.",
                },
                {
                    "turn_id": 5,
                    "speaker": "user",
                    "event_type": "barge_in_pivot",
                    "text": "Let's go with the three twenty one, can you hold a window seat?",
                },
                {
                    "turn_id": 6,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Sure thing, holding a window seat on the three twenty flight to Denver.",
                },
            ]

        if pattern == "barge_in_modify":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "Can you check nonstop flights to Seattle tomorrow afternoon?",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Sure, let me check tomorrow's flights to Seattle. There is a two fifteen nonstop for two hundred forty dollars and a four thirty flight with extra legroom.",
                    "spoken_prefix": "Sure, let me check tomorrow's flights to Seattle",
                    "unspoken_suffix": ". There is a two fifteen nonstop for two hundred forty dollars and a four thirty flight with extra legroom.",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "barge_in_modify",
                    "text": "Actually make that Friday morning instead, and I need a window seat.",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Got it, switching to Friday morning flights to Seattle with window seats available.",
                },
            ]

        if pattern in ("barge_in_correction", "barge_in_pivot", "barge_in_stop"):
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "Can you check the weather in Seattle tomorrow?",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Tomorrow in Seattle will be mostly rainy with a high of fifty eight degrees and light winds in the afternoon.",
                    "spoken_prefix": "Tomorrow in Seattle will be mostly rainy with a high of fifty eight",
                    "unspoken_suffix": " degrees and light winds in the afternoon.",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "barge_in_correction"
                    if pattern == "barge_in_correction"
                    else ("barge_in_stop" if pattern == "barge_in_stop" else "barge_in_pivot"),
                    "text": "Wait, sorry, I meant San Diego, not Seattle."
                    if pattern != "barge_in_stop"
                    else "Alright stop, that is enough, thanks.",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Got it, switching to San Diego. It will be sunny and seventy two degrees tomorrow."
                    if pattern != "barge_in_stop"
                    else "Sure, stopping now.",
                },
            ]

        if pattern == "user_backchannel":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "How do I reset the office router safely?",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "user_backchannel",
                    "text": "First unplug the power cable for thirty seconds, then plug it back in and wait until the status light turns solid green.",
                    "backchannels": [
                        {"speaker": "user", "text": "uh-huh", "trigger_ratio": 0.45},
                        {"speaker": "user", "text": "got it", "trigger_ratio": 0.78},
                    ],
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "Great, I will do that right now.",
                },
            ]

        if pattern == "assistant_backchannel":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "assistant_backchannel",
                    "text": "We are planning a quick two day team offsite next month somewhere near the coast with good meeting rooms and easy airport access.",
                    "backchannels": [{"speaker": "assistant", "text": "mm-hmm", "trigger_ratio": 0.5}],
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Sounds great. I can put together three coastal venues within forty minutes of the airport.",
                },
            ]

        if pattern == "noise_interference":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "Walk me through tomorrow's standup agenda.",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "noise_interference",
                    "text": "At nine thirty we review release blockers, then spend fifteen minutes on benchmark latency, and wrap up with sprint assignments.",
                    "inject_noise": True,
                    "noise_trigger_ratio": 0.5,
                },
            ]

        if pattern == "bystander_during_user":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "bystander_during_user",
                    "text": "Can you check direct morning flights from Boston to Chicago tomorrow?",
                    "background_speeches": [
                        {"text": "Hey, are we grabbing sandwiches downstairs for lunch?", "trigger_ratio": 0.2, "speaker_idx": 1},
                        {"text": "Sure, give me five minutes to finish this email.", "trigger_ratio": 0.58, "speaker_idx": 2},
                    ],
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Tomorrow morning there are nonstop flights from Boston to Chicago at eight ten and nine thirty five.",
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "Nine thirty five works best, please add a reminder to book it tonight.",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Got it, I set a reminder for tonight to book the nine thirty five flight to Chicago.",
                },
            ]

        if pattern == "bystander_during_assistant":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "Walk me through tomorrow morning's product review schedule.",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "bystander_during_assistant",
                    "text": "At nine thirty product walks through the updated design, at ten fifteen engineering shares benchmark latency, and the last half hour locks the release date.",
                    "background_speeches": [
                        {"text": "Does anyone have a spare adapter for the conference room?", "trigger_ratio": 0.25, "speaker_idx": 1},
                        {"text": "Yeah, there is one on the shelf by the whiteboard.", "trigger_ratio": 0.62, "speaker_idx": 2},
                    ],
                },
                {
                    "turn_id": 3,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "Thanks, I will upload the benchmark slides ahead of time.",
                },
                {
                    "turn_id": 4,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Sounds good, I will send you a reminder fifteen minutes before it starts.",
                },
            ]

        if pattern == "double_start":
            return [
                {
                    "turn_id": 1,
                    "speaker": "user",
                    "event_type": "normal",
                    "text": "Set a timer for ten minutes.",
                },
                {
                    "turn_id": 2,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Done, ten minute timer is running.",
                },
                {
                    "turn_id": 3,
                    "speaker": "assistant",
                    "event_type": "double_start",
                    "text": "Would you also like me to remind you before it finishes?",
                },
                {
                    "turn_id": 4,
                    "speaker": "user",
                    "event_type": "double_start",
                    "text": "Actually make that fifteen minutes instead.",
                },
                {
                    "turn_id": 5,
                    "speaker": "assistant",
                    "event_type": "normal",
                    "text": "Updated, your timer is now set for fifteen minutes.",
                },
            ]

        return [
            {
                "turn_id": 1,
                "speaker": "user",
                "event_type": "normal",
                "text": "Can you lower the living room lights to forty percent?",
            },
            {
                "turn_id": 2,
                "speaker": "assistant",
                "event_type": "normal",
                "text": "Done, the living room lights are now at forty percent.",
            },
        ]
