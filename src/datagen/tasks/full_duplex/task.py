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
from datagen.tasks.full_duplex.planner import DialoguePlan, build_balanced_plans, sample_plan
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
        plan: Optional[DialoguePlan] = None,
    ) -> dict[str, Any] | None:
        """End-to-end single-sample execution (Stage 1 -> Stage 2/3 -> Stage 4)."""
        chosen_plan = plan or sample_plan(idx=idx, sample_id=sample_id, cfg=self.cfg)
        script = await generate_dialogue_script(plan=chosen_plan, llm_router=ctx.llm_router)

        renderer = self._make_renderer(ctx)
        audio_dir = ctx.output_dir / "audio"
        sample = await renderer.render_sample(script=script, audio_dir=audio_dir)

        qc_rng = random.Random(chosen_plan.seed + 999)
        qc = await evaluate_sample(
            sample=sample,
            qc_cfg=self.cfg.qc,
            audio_llm=ctx.audio_llm,
            rng=qc_rng,
            base_dir=ctx.output_dir,
            text_llm=ctx.llm_router.pick(rng=qc_rng) if self.cfg.qc.causal_llm_qc_enabled else None,
        )
        sample.qc = qc
        if not qc.passed:
            return None
        return sample.model_dump(mode="json")

    def _build_plan_items(
        self,
        num_samples: int,
        id_prefix: str,
        per_pattern: Optional[int],
    ) -> list[tuple[str, tuple[int, Optional[DialoguePlan]]]]:
        if per_pattern is not None and per_pattern > 0:
            plans = build_balanced_plans(per_pattern=per_pattern, cfg=self.cfg, id_prefix=id_prefix)
            return [(p.sample_id, (i, p)) for i, p in enumerate(plans)]
        return [(f"{id_prefix}_{idx:06d}", (idx, None)) for idx in range(num_samples)]

    async def run_end_to_end(
        self,
        num_samples: int,
        ctx: TaskContext,
        resume: bool = True,
        id_prefix: str = "fd",
        stop_event: Optional[asyncio.Event] = None,
        concurrency: Optional[int] = None,
        per_pattern: Optional[int] = None,
    ) -> RunStats:
        runner = AsyncBatchRunner(concurrency=concurrency or self.cfg.concurrency)
        if (per_pattern is None or per_pattern <= 0) and num_samples <= 0:
            async def _cont_worker(sample_id: str, idx: int) -> dict[str, Any] | None:
                return await self.generate_one(idx=idx, sample_id=sample_id, ctx=ctx)

            return await runner.run_continuous(
                id_prefix=id_prefix,
                worker_fn=_cont_worker,
                output_jsonl=ctx.output_dir / "dataset.jsonl",
                resume=resume,
                stop_event=stop_event,
            )

        items = self._build_plan_items(num_samples=num_samples, id_prefix=id_prefix, per_pattern=per_pattern)

        async def _worker(sample_id: str, payload: tuple[int, Optional[DialoguePlan]]) -> dict[str, Any] | None:
            idx, plan = payload
            return await self.generate_one(idx=idx, sample_id=sample_id, ctx=ctx, plan=plan)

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
        per_pattern: Optional[int] = None,
    ) -> RunStats:
        """Stage 1 only: generate scripts.jsonl so scripts can be inspected before GPU TTS."""
        runner = AsyncBatchRunner(concurrency=concurrency or self.cfg.concurrency)
        if (per_pattern is None or per_pattern <= 0) and num_samples <= 0:
            async def _cont_script_worker(sample_id: str, idx: int) -> dict[str, Any]:
                chosen_plan = sample_plan(idx=idx, sample_id=sample_id, cfg=self.cfg)
                script = await generate_dialogue_script(plan=chosen_plan, llm_router=ctx.llm_router)
                return script.model_dump(mode="json")

            return await runner.run_continuous(
                id_prefix=id_prefix,
                worker_fn=_cont_script_worker,
                output_jsonl=ctx.output_dir / "scripts.jsonl",
                resume=resume,
                stop_event=stop_event,
            )

        items = self._build_plan_items(num_samples=num_samples, id_prefix=id_prefix, per_pattern=per_pattern)

        async def _worker(sample_id: str, payload: tuple[int, Optional[DialoguePlan]]) -> dict[str, Any]:
            idx, plan = payload
            chosen_plan = plan or sample_plan(idx=idx, sample_id=sample_id, cfg=self.cfg)
            script = await generate_dialogue_script(plan=chosen_plan, llm_router=ctx.llm_router)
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
            qc_rng = random.Random(sample.script.seed + 999)
            audio_base = ctx.output_dir
            if not (audio_base / sample.stereo_audio.path).exists() and (src.parent / sample.stereo_audio.path).exists():
                audio_base = src.parent
            qc = await evaluate_sample(
                sample=sample,
                qc_cfg=self.cfg.qc,
                audio_llm=ctx.audio_llm,
                rng=qc_rng,
                base_dir=audio_base,
                text_llm=ctx.llm_router.pick(rng=qc_rng) if self.cfg.qc.causal_llm_qc_enabled else None,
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
