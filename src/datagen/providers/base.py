from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

import numpy as np

from datagen.core.schema import VoiceProfile, WordTimestamp


@dataclass
class AudioBuffer:
    """In-memory mono float32 waveform normalized to [-1.0, 1.0]."""

    samples: np.ndarray  # shape: (N,), dtype: float32
    sample_rate: int

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1).astype(np.float32)
        self.samples = arr

    @property
    def duration_ms(self) -> int:
        if self.sample_rate <= 0:
            return 0
        return int(round(len(self.samples) * 1000.0 / self.sample_rate))


class TextLLMProvider(ABC):
    name: str = "text_llm"

    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int = 2048,
    ) -> str:
        """Generate text completion from chat messages."""

    async def close(self) -> None:
        return None


class TTSProvider(ABC):
    name: str = "tts"

    @abstractmethod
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
        """Synthesize mono waveform for the given text and voice profile."""

    async def close(self) -> None:
        return None


class AlignerProvider(ABC):
    name: str = "aligner"

    @abstractmethod
    async def align(
        self,
        audio: AudioBuffer,
        text: str,
        language: str = "zh",
    ) -> list[WordTimestamp]:
        """Return token/word-level timestamps in milliseconds."""

    async def close(self) -> None:
        return None


class AudioLLMProvider(ABC):
    name: str = "audio_llm"

    @abstractmethod
    async def evaluate_audio(
        self,
        audio_path: str,
        prompt: str,
        json_mode: bool = True,
    ) -> str:
        """Analyze an audio file using a local or remote Audio-Input LLM."""

    async def close(self) -> None:
        return None


T = TypeVar("T")


class WeightedRouter(Generic[T]):
    """Simple weighted router for mixing local and external model providers."""

    def __init__(self, providers: list[tuple[T, float]]) -> None:
        filtered = [(p, float(w)) for p, w in providers if float(w) > 0]
        if not filtered:
            raise ValueError("WeightedRouter requires at least one provider with weight > 0.")
        self._providers = [p for p, _ in filtered]
        self._weights = [w for _, w in filtered]

    def pick(self, rng: random.Random | None = None, preferred_name: str | None = None) -> T:
        if preferred_name:
            for p in self._providers:
                if getattr(p, "name", None) == preferred_name:
                    return p
        if len(self._providers) == 1:
            return self._providers[0]
        r = rng or random
        return r.choices(self._providers, weights=self._weights, k=1)[0]

    def pick_matching(
        self,
        predicate: Callable[[T], bool],
        rng: random.Random | None = None,
        preferred_name: str | None = None,
    ) -> T:
        """Pick a weighted provider satisfying `predicate`, falling back to `pick()` if none match."""
        if preferred_name:
            for p in self._providers:
                if getattr(p, "name", None) == preferred_name and predicate(p):
                    return p
        eligible = [(p, w) for p, w in zip(self._providers, self._weights) if predicate(p)]
        if not eligible:
            return self.pick(rng=rng, preferred_name=preferred_name)
        if len(eligible) == 1:
            return eligible[0][0]
        r = rng or random
        return r.choices([p for p, _ in eligible], weights=[w for _, w in eligible], k=1)[0]

    @property
    def all_providers(self) -> list[T]:
        return list(self._providers)

    async def close_all(self) -> None:
        for p in self._providers:
            close_fn = getattr(p, "close", None)
            if close_fn is not None:
                await close_fn()
