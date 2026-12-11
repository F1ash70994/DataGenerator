from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any, Optional

from datagen.core.config import FullDuplexConfig
from datagen.core.runner import AsyncBatchRunner, RunStats
from datagen.core.schema import DialogueScript, DuplexSample
from datagen.core.task import BaseTask, TaskContext
from datagen.tasks.full_duplex.planner import sample_plan
from datagen.tasks.full_duplex.qc import evaluate_sample
from datagen.tasks.full_duplex.renderer import FullDuplexRenderer, VoiceBank
from datagen.tasks.full_duplex.script_gen import generate_dialogue_script


class FullDuplexTask(BaseTask):
    """Full-Duplex audio dialogue generation task (supports both end-to-end and staged execution)."""

    name = "full_duplex"

    def __init__(self, cfg: FullDuplexConfig) -> None:
        self.cfg = cfg
        self.voice_bank = VoiceBank.from_jsonl(cfg.voices_jsonl)

    def _make_renderer(self, ctx: TaskContext) -> FullDuplexRenderer:
        return FullDuplexRenderer(
            cfg=self.cfg,
            tts_router=ctx.tts_router,
            aligner=ctx.aligner,
            voice_bank=self.voice_bank,
        )

    async def generate_one(
        self,
        idx: int,
        sample_id: str,
        ctx: TaskContext,
    ) -> dict[str, Any] | None:
        """End-to-end single-sample execution (Stage 1 -> Stage 2/3 -> Stage 4)."""
        plan = sample_plan(idx=idx, sample_id=sample_id, cfg=self.cfg)
        script = await generate_dialogue_script(plan=plan, llm_router=ctx.llm_router)

        renderer = self._make_renderer(ctx)
        audio_dir = ctx.output_dir / "audio"
        sample = await renderer.render_sample(script=script, audio_dir=audio_dir)

        qc = await evaluate_sample(
            sample=sample,
            qc_cfg=self.cfg.qc,
            audio_llm=ctx.audio_llm,
            rng=random.Random(plan.seed + 999),
            base_dir=ctx.output_dir,
        )
        sample.qc = qc
        if not qc.passed:
            return None
        return sample.model_dump(mode="json")

    async def run_end_to_end(
        self,
        num_samples: int,
        ctx: TaskContext,
        resume: bool = True,
        id_prefix: str = "fd",
        stop_event: Optional[asyncio.Event] = None,
        concurrency: Optional[int] = None,
    ) -> RunStats:
        runner = AsyncBatchRunner(concurrency=concurrency or self.cfg.concurrency)
        items = [(f"{id_prefix}_{idx:06d}", idx) for idx in range(num_samples)]

        async def _worker(sample_id: str, idx: int) -> dict[str, Any] | None:
            return await self.generate_one(idx=idx, sample_id=sample_id, ctx=ctx)

        return await runner.run(
            items=items,
            worker_fn=_worker,
            output_jsonl=ctx.output_dir / "dataset.jsonl",
            resume=resume,
            stop_event=stop_event,
        )

    async def run_stage1_scripts(
        self,
        num_samples: int,
        ctx: TaskContext,
        resume: bool = True,
        id_prefix: str = "fd",
        stop_event: Optional[asyncio.Event] = None,
        concurrency: Optional[int] = None,
    ) -> RunStats:
        """Stage 1 only: generate scripts.jsonl so scripts can be inspected before GPU TTS."""
        runner = AsyncBatchRunner(concurrency=concurrency or self.cfg.concurrency)
        items = [(f"{id_prefix}_{idx:06d}", idx) for idx in range(num_samples)]

        async def _worker(sample_id: str, idx: int) -> dict[str, Any]:
            plan = sample_plan(idx=idx, sample_id=sample_id, cfg=self.cfg)
            script = await generate_dialogue_script(plan=plan, llm_router=ctx.llm_router)
            return script.model_dump(mode="json")

        return await runner.run(
            items=items,
            worker_fn=_worker,
            output_jsonl=ctx.output_dir / "scripts.jsonl",
            resume=resume,
            stop_event=stop_event,
        )

    async def run_stage2_3_render(
        self,
        ctx: TaskContext,
        scripts_jsonl: Path | None = None,
        resume: bool = True,
        stop_event: Optional[asyncio.Event] = None,
        concurrency: Optional[int] = None,
    ) -> RunStats:
        """Stages 2 & 3 only: render audio from existing scripts.jsonl into rendered.jsonl."""
        src = scripts_jsonl or (ctx.output_dir / "scripts.jsonl")
        if not src.exists():
            raise FileNotFoundError(f"Scripts manifest not found: {src}")

        scripts: list[tuple[str, DialogueScript]] = []
        with src.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sc = DialogueScript.model_validate(json.loads(line))
                scripts.append((sc.sample_id, sc))

        renderer = self._make_renderer(ctx)
        audio_dir = ctx.output_dir / "audio"
        runner = AsyncBatchRunner(concurrency=concurrency or self.cfg.concurrency)

        async def _worker(sample_id: str, script: DialogueScript) -> dict[str, Any]:
            sample = await renderer.render_sample(script=script, audio_dir=audio_dir)
            return sample.model_dump(mode="json")

        return await runner.run(
            items=scripts,
            worker_fn=_worker,
            output_jsonl=ctx.output_dir / "rendered.jsonl",
            resume=resume,
            stop_event=stop_event,
        )

    async def run_stage4_qc(
        self,
        ctx: TaskContext,
        rendered_jsonl: Path | None = None,
        resume: bool = True,
        stop_event: Optional[asyncio.Event] = None,
        concurrency: Optional[int] = None,
    ) -> RunStats:
        """Stage 4 only: filter rendered.jsonl into final dataset.jsonl."""
        src = rendered_jsonl or (ctx.output_dir / "rendered.jsonl")
        if not src.exists():
            raise FileNotFoundError(f"Rendered manifest not found: {src}")

        samples: list[tuple[str, DuplexSample]] = []
        with src.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sp = DuplexSample.model_validate(json.loads(line))
                samples.append((sp.sample_id, sp))

        runner = AsyncBatchRunner(concurrency=concurrency or self.cfg.concurrency)

        async def _worker(sample_id: str, sample: DuplexSample) -> dict[str, Any] | None:
            qc = await evaluate_sample(
                sample=sample,
                qc_cfg=self.cfg.qc,
                audio_llm=ctx.audio_llm,
                rng=random.Random(sample.script.seed + 999),
                base_dir=ctx.output_dir,
            )
            sample.qc = qc
            if not qc.passed:
                return None
            return sample.model_dump(mode="json")

        return await runner.run(
            items=samples,
            worker_fn=_worker,
            output_jsonl=ctx.output_dir / "dataset.jsonl",
            resume=resume,
            stop_event=stop_event,
        )
