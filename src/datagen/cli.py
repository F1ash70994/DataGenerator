from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path

import httpx

from datagen.core.config import FullDuplexConfig, ModelsConfig, load_yaml_config
from datagen.core.task import TaskContext
from datagen.providers import build_providers
from datagen.tasks.full_duplex import FullDuplexTask


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-m", "--models", required=True, help="Path to models.yaml")
    p.add_argument("-c", "--config", required=True, help="Path to task YAML config (e.g. configs/full_duplex.yaml)")
    p.add_argument("-o", "--output-dir", required=True, help="Output directory for JSONL manifests and WAVs")
    p.add_argument("--no-resume", action="store_true", help="Overwrite existing JSONL instead of resuming")
    p.add_argument("--mock", action="store_true", help="Use built-in mock LLM/TTS/AudioLLM for offline testing")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="datagen",
        description="Modular audio data generator (Full-Duplex speech dialogue & extensible tasks).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run full end-to-end pipeline (Stage 1 -> 2/3 -> 4)")
    _add_common_args(p_run)
    p_run.add_argument("-n", "--num-samples", type=int, default=10, help="Number of samples to generate (0 = continuous)")
    p_run.add_argument("--continuous", action="store_true", help="Run indefinitely until interrupted (same as -n 0)")
    p_run.add_argument("--per-pattern", type=int, default=None, help="Exact N samples per full-duplex pattern (overrides -n)")
    p_run.add_argument("--id-prefix", default="fd", help="Sample ID prefix")

    p_s1 = sub.add_parser("scripts", help="Stage 1 only: generate dialogue scripts.jsonl")
    _add_common_args(p_s1)
    p_s1.add_argument("-n", "--num-samples", type=int, default=10, help="Number of scripts to generate (0 = continuous)")
    p_s1.add_argument("--continuous", action="store_true", help="Run indefinitely until interrupted (same as -n 0)")
    p_s1.add_argument("--per-pattern", type=int, default=None, help="Exact N scripts per full-duplex pattern (overrides -n)")
    p_s1.add_argument("--id-prefix", default="fd", help="Sample ID prefix")

    p_s23 = sub.add_parser("render", help="Stages 2 & 3: TTS synthesis, alignment & dual-channel WAV rendering")
    _add_common_args(p_s23)
    p_s23.add_argument("--scripts-jsonl", default=None, help="Optional path to scripts.jsonl")

    p_s4 = sub.add_parser("qc", help="Stage 4: run acoustic + optional Audio-LLM QC filter")
    _add_common_args(p_s4)
    p_s4.add_argument("--rendered-jsonl", default=None, help="Optional path to rendered.jsonl")

    p_chk = sub.add_parser("check", help="Check connectivity of all endpoints in models.yaml before server runs")
    p_chk.add_argument("-m", "--models", required=True, help="Path to models.yaml")
    p_chk.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser


async def _probe_url(client: httpx.AsyncClient, label: str, url: str, headers: dict[str, str]) -> bool:
    t0 = time.perf_counter()
    try:
        resp = await client.get(url, headers=headers)
        ms = int((time.perf_counter() - t0) * 1000)
        ok = resp.status_code < 500
        status = "OK" if ok else f"HTTP {resp.status_code}"
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<28} {url} ({status}, {ms}ms)")
        return ok
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        print(f"  [FAIL] {label:<28} {url} ({exc.__class__.__name__}: {exc}, {ms}ms)")
        return False


async def _run_check(models_path: str) -> None:
    cfg: ModelsConfig = load_yaml_config(models_path, ModelsConfig)
    checks: list[tuple[str, str, dict[str, str]]] = []

    for llm in cfg.text_llms:
        if llm.weight <= 0:
            continue
        hdr = {"Authorization": f"Bearer {llm.api_key}"} if llm.api_key and llm.api_key != "EMPTY" else {}
        checks.append((f"LLM:{llm.name}", f"{llm.base_url.rstrip('/')}/models", hdr))

    for tts in cfg.tts_providers:
        if tts.weight <= 0 or tts.kind == "mock":
            continue
        hdr = {"Authorization": f"Bearer {tts.api_key}"} if tts.api_key and tts.api_key != "EMPTY" else {}
        for idx, ep in enumerate(tts.endpoints):
            probe = f"{ep.rstrip('/')}/health" if tts.api_format == "custom" else f"{ep.rstrip('/')}/v1/models"
            checks.append((f"TTS:{tts.name}[{idx}]", probe, hdr))

    if cfg.aligner.kind == "http_aligner":
        for idx, ep in enumerate(cfg.aligner.endpoints):
            checks.append((f"Aligner[{idx}]", f"{ep.rstrip('/')}/health", {}))

    if cfg.audio_llm.enabled and cfg.audio_llm.base_url:
        hdr = (
            {"Authorization": f"Bearer {cfg.audio_llm.api_key}"}
            if cfg.audio_llm.api_key and cfg.audio_llm.api_key != "EMPTY"
            else {}
        )
        checks.append((f"AudioLLM:{cfg.audio_llm.model}", f"{cfg.audio_llm.base_url.rstrip('/')}/models", hdr))

    print(f"Checking {len(checks)} endpoint(s) from {models_path}...")
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
        results = await asyncio.gather(*[_probe_url(client, lbl, url, hdr) for lbl, url, hdr in checks])
    passed = sum(1 for r in results if r)
    print(f"Summary: {passed}/{len(results)} reachable.")


async def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "check":
        await _run_check(args.models)
        return

    models_cfg: ModelsConfig = load_yaml_config(args.models, ModelsConfig)
    task_cfg: FullDuplexConfig = load_yaml_config(args.config, FullDuplexConfig)

    llm_router, tts_router, aligner, audio_llm = build_providers(
        models_cfg,
        mock=args.mock,
        sample_rate=task_cfg.acoustic.sample_rate,
    )
    ctx = TaskContext(
        output_dir=Path(args.output_dir),
        llm_router=llm_router,
        tts_router=tts_router,
        aligner=aligner,
        audio_llm=audio_llm,
    )
    task = FullDuplexTask(task_cfg)
    resume = not args.no_resume

    try:
        target_num = 0 if getattr(args, "continuous", False) else getattr(args, "num_samples", 10)
        if args.command == "run":
            stats = await task.run_end_to_end(
                num_samples=target_num,
                ctx=ctx,
                resume=resume,
                id_prefix=args.id_prefix,
                per_pattern=args.per_pattern,
            )
        elif args.command == "scripts":
            stats = await task.run_stage1_scripts(
                num_samples=target_num,
                ctx=ctx,
                resume=resume,
                id_prefix=args.id_prefix,
                per_pattern=args.per_pattern,
            )
        elif args.command == "render":
            stats = await task.run_stage2_3_render(
                ctx=ctx,
                scripts_jsonl=Path(args.scripts_jsonl) if args.scripts_jsonl else None,
                resume=resume,
            )
        elif args.command == "qc":
            stats = await task.run_stage4_qc(
                ctx=ctx,
                rendered_jsonl=Path(args.rendered_jsonl) if args.rendered_jsonl else None,
                resume=resume,
            )
        else:  # pragma: no cover
            raise ValueError(f"Unknown command: {args.command}")

        total_saved = stats.skipped_existing + stats.succeeded
        dur_hours = stats.total_duration_ms / 3600000.0
        dur_mins = stats.total_duration_ms / 60000.0
        dur_str = f" | total_audio={dur_hours:.2f}h ({dur_mins:.1f}min)" if stats.total_duration_ms > 0 else ""
        print(
            f"[{args.command}] done in {stats.elapsed_s:.2f}s | "
            f"total_saved={total_saved} (ok={stats.succeeded} skipped={stats.skipped_existing} "
            f"filtered={stats.filtered} failed={stats.failed}){dur_str}"
        )
    finally:
        await llm_router.close_all()
        await tts_router.close_all()
        await aligner.close()
        if audio_llm is not None:
            await audio_llm.close()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    for noisy_logger in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    asyncio.run(_dispatch(args))


if __name__ == "__main__":
    main()
