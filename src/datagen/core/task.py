from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datagen.providers.base import (
    AlignerProvider,
    AudioLLMProvider,
    TextLLMProvider,
    TTSProvider,
    WeightedRouter,
)


@dataclass
class TaskContext:
    """Shared runtime services injected into any data-generation task.

    Future tasks (e.g. TS-ASR, Diarization, Audio-QA) reuse the exact same
    model routers and output directory structure via this context.
    """

    output_dir: Path
    llm_router: WeightedRouter[TextLLMProvider]
    tts_router: WeightedRouter[TTSProvider]
    aligner: AlignerProvider
    audio_llm: AudioLLMProvider | None = None
    qc_llm_router: WeightedRouter[TextLLMProvider] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_qc_llm_router(self) -> WeightedRouter[TextLLMProvider]:
        return self.qc_llm_router or self.llm_router


class BaseTask(ABC):
    """Minimal extension point for all audio data generation tasks.

    To add a new audio dataset later (e.g. TS-ASR, Emotion Speech, Audio-QA),
    subclass BaseTask and implement `generate_one`.
    """

    name: str = "base"

    @abstractmethod
    async def generate_one(self, idx: int, sample_id: str, ctx: TaskContext) -> dict[str, Any] | None:
        """Generate a single dataset sample and return its JSON-serializable dict, or None if filtered."""
