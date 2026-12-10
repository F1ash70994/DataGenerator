from __future__ import annotations

from datagen.core.config import ModelsConfig
from datagen.providers.aligner import HTTPAlignerProvider, ProportionalAligner
from datagen.providers.audio_llm import MockAudioLLM, OpenAICompatAudioLLM
from datagen.providers.base import (
    AlignerProvider,
    AudioBuffer,
    AudioLLMProvider,
    TextLLMProvider,
    TTSProvider,
    WeightedRouter,
)
from datagen.providers.llm import MockTextLLM, OpenAICompatLLM
from datagen.providers.tts import MockTTSProvider, Qwen3TTSProvider


def build_providers(
    cfg: ModelsConfig,
    mock: bool = False,
    sample_rate: int = 16000,
) -> tuple[
    WeightedRouter[TextLLMProvider],
    WeightedRouter[TTSProvider],
    AlignerProvider,
    AudioLLMProvider | None,
]:
    """Instantiate configured model routers (or mock providers for zero-GPU testing)."""
    if mock:
        return (
            WeightedRouter([(MockTextLLM(), 1.0)]),
            WeightedRouter([(MockTTSProvider(sample_rate=sample_rate, cache_dir=cfg.tts_cache_dir), 1.0)]),
            ProportionalAligner(),
            MockAudioLLM() if cfg.audio_llm.enabled else None,
        )

    llms: list[tuple[TextLLMProvider, float]] = [
        (OpenAICompatLLM(item), item.weight) for item in cfg.text_llms if item.weight > 0
    ]
    if not llms:
        raise ValueError("No enabled `text_llms` configured in models.yaml.")

    tts_list: list[tuple[TTSProvider, float]] = []
    for item in cfg.tts_providers:
        if item.weight <= 0:
            continue
        if item.kind == "mock":
            tts_list.append((MockTTSProvider(sample_rate=sample_rate, cache_dir=cfg.tts_cache_dir), item.weight))
        else:
            tts_list.append((Qwen3TTSProvider(item, cache_dir=cfg.tts_cache_dir), item.weight))
    if not tts_list:
        raise ValueError("No enabled `tts_providers` configured in models.yaml.")

    aligner: AlignerProvider = (
        HTTPAlignerProvider(cfg.aligner)
        if cfg.aligner.kind == "http_aligner"
        else ProportionalAligner()
    )

    audio_llm: AudioLLMProvider | None = (
        OpenAICompatAudioLLM(cfg.audio_llm)
        if cfg.audio_llm.enabled and cfg.audio_llm.base_url
        else None
    )

    return WeightedRouter(llms), WeightedRouter(tts_list), aligner, audio_llm


__all__ = [
    "AlignerProvider",
    "AudioBuffer",
    "AudioLLMProvider",
    "TextLLMProvider",
    "TTSProvider",
    "WeightedRouter",
    "build_providers",
]
