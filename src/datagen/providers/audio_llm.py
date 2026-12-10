from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx

from datagen.core.config import AudioLLMConfig
from datagen.providers.base import AudioLLMProvider


class OpenAICompatAudioLLM(AudioLLMProvider):
    """Audio-Input LLM client (e.g. local Qwen2.5-Omni / Qwen2-Audio via vLLM OpenAI-compatible API)."""

    def __init__(self, cfg: AudioLLMConfig) -> None:
        self.cfg = cfg
        self.name = cfg.model
        self._sem = asyncio.Semaphore(max(1, cfg.max_concurrency))
        headers = {"Content-Type": "application/json"}
        if cfg.api_key and cfg.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(cfg.timeout_s),
        )

    async def evaluate_audio(
        self,
        audio_path: str,
        prompt: str,
        json_mode: bool = True,
    ) -> str:
        wav_bytes = Path(audio_path).read_bytes()
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": b64, "format": "wav"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        async with self._sem:
            resp = await self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"] or ""

    async def close(self) -> None:
        await self._client.aclose()


class MockAudioLLM(AudioLLMProvider):
    """Mock Audio-LLM returning a passing naturalness score for offline testing."""

    name = "mock-audio-llm"

    async def evaluate_audio(
        self,
        audio_path: str,
        prompt: str,
        json_mode: bool = True,
    ) -> str:
        return json.dumps(
            {
                "score": 4.5,
                "natural_timing": True,
                "notes": "Mock Audio-LLM verified smooth turn-taking and barge-in cutoff.",
            },
            ensure_ascii=False,
        )
