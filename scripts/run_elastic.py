#!/usr/bin/env python3
"""Unified elastic production runner with live VRAM OOM guard, auto scale-up, and Ctrl+C resume.

Features:
  1. Crash & Ctrl+C safe resume: press Ctrl+C anytime; re-running the exact same command
     continues directly from completed sample_ids in dataset.jsonl / rendered.jsonl / scripts.jsonl.
  2. Live VRAM monitor (every `--poll-interval` seconds): always keeps `--reserve-gb` (default 15 GiB,
     within 15~20 GiB) untouched to prevent OOM.
  3. Elastic GPU scaling: if co-located training finishes and releases VRAM (e.g. 100 GiB freed),
     automatically spawns extra Qwen3-TTS workers across available GPUs and hot-adds them to the
     running TTS pool without interrupting in-flight samples.

Usage:
  ./envs/datagen/bin/python scripts/run_elastic.py \
      -c configs/full_duplex.yaml \
      -n 10000 \
      -o outputs/run01
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datagen.core.config import (  # noqa: E402
    AlignerConfig,
    FullDuplexConfig,
    LLMEndpointConfig,
    TTSEndpointConfig,
    _expand_env,
    load_yaml_config,
)
from datagen.core.task import TaskContext  # noqa: E402
from datagen.providers.aligner import HTTPAlignerProvider, ProportionalAligner  # noqa: E402
from datagen.providers.base import AlignerProvider, TTSProvider, WeightedRouter  # noqa: E402
from datagen.providers.llm import MockTextLLM, OpenAICompatLLM  # noqa: E402
from datagen.providers.tts import MockTTSProvider, Qwen3TTSProvider  # noqa: E402
from datagen.runtime.supervisor import ElasticServiceSupervisor, TTSBackendSpec  # noqa: E402
from datagen.runtime.vram import DEFAULT_RESERVE_GB, TTS_WORKER_VRAM_GB  # noqa: E402
from datagen.tasks.full_duplex import FullDuplexTask  # noqa: E402

import yaml  # noqa: E402

logger = logging.getLogger("run_elastic")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Elastic GPU-aware Full-Duplex data production runner.")
    p.add_argument("-c", "--config", default="configs/full_duplex.yaml", help="Path to full_duplex.yaml")
    p.add_argument("-n", "--num-samples", type=int, default=100, help="Target total samples (0 = unlimited continuous mode)")
    p.add_argument(
        "--continuous",
        action="store_true",
        help="Run indefinitely until Ctrl+C (equivalent to --num-samples 0)",
    )
    p.add_argument(
        "--per-pattern",
        type=int,
        default=None,
        help="Generate exact N samples for EACH of the 10 full-duplex patterns (overrides -n, e.g. --per-pattern 3 -> 30 samples)",
    )
    p.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p.add_argument("--id-prefix", default="fd", help="Sample ID prefix")
    p.add_argument("--stage", default="run", choices=["run", "scripts", "render", "qc"])
    p.add_argument(
        "--rendered-jsonl",
        default=None,
        help="Optional input manifest for --stage qc (e.g. offline causal cleaning of outputs/prod_v2/dataset.jsonl)",
    )
    p.add_argument("--llm-model", default="/lizhou/models/Qwen3-8B")
    p.add_argument("--tts-model", default="/lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    p.add_argument("--tts-mode", default="voice_design", choices=["voice_design", "voice_clone", "custom_voice"])
    p.add_argument(
        "--tts-backends-config",
        default=None,
        help="Optional YAML file defining multiple heterogeneous TTS backends (e.g. configs/tts_backends.example.yaml) "
        "managed jointly under elastic VRAM scheduling + optional external TTS endpoints.",
    )
    p.add_argument("--llm-gpu", type=int, default=0)
    p.add_argument(
        "--llm-max-gb",
        type=float,
        default=None,
        help="Optional VRAM cap (GiB) for vLLM (when --llm-gpu is shared with --tts-gpus, defaults automatically to ~30GiB for 8B)",
    )
    p.add_argument(
        "--llm-enforce-eager",
        action="store_true",
        help="Pass --enforce-eager to vLLM to skip CUDA graph capture (faster startup for smoke tests)",
    )
    p.add_argument("--tts-gpus", default="0,1", help="Comma-separated GPU IDs eligible for elastic TTS workers")
    p.add_argument("--llm-port", type=int, default=8000, help="Local port for vLLM server (change if 8000 is occupied)")
    p.add_argument("--tts-base-port", type=int, default=9001, help="Starting local port for Qwen3-TTS workers")
    p.add_argument(
        "--aligner-model",
        default=None,
        help="Optional local path to Qwen3-ForcedAligner-0.6B for millisecond-accurate barge-in cutoffs",
    )
    p.add_argument("--aligner-gpu", type=int, default=None, help="GPU ID for ForcedAligner (defaults to first TTS GPU)")
    p.add_argument("--aligner-port", type=int, default=9100, help="Local port for ForcedAligner HTTP server")
    p.add_argument("--aligner-python", default=None, help="Optional python binary for aligner (defaults to envs/aligner/bin/python)")
    p.add_argument("--reserve-gb", type=float, default=DEFAULT_RESERVE_GB, help="Extra GiB to keep free (default 15)")
    p.add_argument("--tts-worker-gb", type=float, default=TTS_WORKER_VRAM_GB)
    p.add_argument("--tts-batch-size", type=int, default=6, help="Micro-batch size & concurrency per TTS worker (1=no batching)")
    p.add_argument("--max-tts-per-gpu", type=int, default=6)
    p.add_argument("--max-total-tts", type=int, default=12)
    p.add_argument("--poll-interval", type=float, default=15.0, help="VRAM monitor interval in seconds")
    p.add_argument(
        "--no-fast-start",
        action="store_true",
        help="Wait for ALL initial TTS workers before starting pipeline (by default fast-start launches 1 seed worker per backend in parallel with LLM/Aligner and ramps up the rest in background)",
    )
    p.add_argument("--startup-timeout", type=float, default=600.0, help="Max seconds to wait for vLLM/TTS startup")
    p.add_argument("--vllm-bin", default=None, help="Optional path to vllm binary (defaults to envs/vllm/bin/vllm)")
    p.add_argument("--tts-python", default=None, help="Optional path to datagen/TTS python (defaults to current python)")
    p.add_argument("--tts-cache-dir", default="cache/tts")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--mock", action="store_true", help="Run offline with mock models (no GPU required)")
    p.add_argument("--log-file", default=None, help="Optional log file path (writes console + file natively without `| tee`)")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def load_tts_backends_yaml(
    path: str | Path,
    default_gpus: list[int],
    default_worker_vram_gb: float,
    default_batch_size: int,
    default_python: Optional[str],
) -> tuple[list[TTSBackendSpec], list[TTSEndpointConfig]]:
    """Load heterogeneous managed local TTS backends + optional static/external TTS providers from YAML."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    expanded = _expand_env(raw)
    items = expanded.get("tts_backends", []) if isinstance(expanded, dict) else expanded
    if not isinstance(items, list):
        raise ValueError(f"Expected `tts_backends` list in {path}")

    managed: list[TTSBackendSpec] = []
    external: list[TTSEndpointConfig] = []

    for entry in items:
        if not isinstance(entry, dict):
            continue
        weight = float(entry.get("weight", 1.0))
        if weight <= 0:
            continue
        if entry.get("endpoints"):
            external.append(TTSEndpointConfig.model_validate(entry))
            continue

        raw_gpus = entry.get("gpus")
        if isinstance(raw_gpus, str):
            gpus = [int(x.strip()) for x in raw_gpus.split(",") if x.strip()]
        elif isinstance(raw_gpus, list):
            gpus = [int(x) for x in raw_gpus]
        else:
            gpus = list(default_gpus)

        managed.append(
            TTSBackendSpec(
                name=str(entry["name"]),
                kind=entry.get("kind", "qwen3_tts"),
                model_path=str(entry.get("model_path", "")),
                mode=str(entry.get("mode", "voice_clone")),
                python_bin=entry.get("python_bin") or default_python,
                server_script=entry.get("server_script"),
                weight=weight,
                worker_vram_gb=float(entry.get("worker_vram_gb", default_worker_vram_gb)),
                batch_size=int(entry.get("batch_size", default_batch_size)),
                api_format=entry.get("api_format", "custom"),
                min_workers=int(entry.get("min_workers", 1)),
                max_workers=int(entry["max_workers"]) if entry.get("max_workers") is not None else None,
                gpus=gpus,
                supports_emotion_instruct=entry.get("supports_emotion_instruct"),
                requires_ref_audio=entry.get("requires_ref_audio"),
                extra_server_args=[str(a) for a in entry.get("extra_server_args", [])],
                extra_params=dict(entry.get("extra_params", {})),
            )
        )

    return managed, external


async def run_async(args: argparse.Namespace) -> None:
    task_cfg: FullDuplexConfig = load_yaml_config(args.config, FullDuplexConfig)
    tts_gpus = [int(x.strip()) for x in args.tts_gpus.split(",") if x.strip()]

    need_llm = args.stage in ("run", "scripts") or (
        args.stage == "qc" and task_cfg.qc.causal_qc_enabled and task_cfg.qc.causal_llm_qc_enabled
    )
    need_tts = args.stage in ("run", "render")

    stop_event = asyncio.Event()
    ctrl_c_count = 0
    active_task: asyncio.Task[Any] | None = None
    drain_watchdog: asyncio.Task[None] | None = None
    loop = asyncio.get_running_loop()

    async def _drain_timeout(timeout_s: float = 20.0) -> None:
        await asyncio.sleep(timeout_s)
        if active_task is not None and not active_task.done():
            logger.warning(
                "[停机中] 在途任务超过 %.0fs 仍未结束，自动取消并开始回收所有 GPU 进程...",
                timeout_s,
            )
            active_task.cancel()

    def _handle_stop_signal(signum: int) -> None:
        nonlocal ctrl_c_count, drain_watchdog
        ctrl_c_count += 1
        if ctrl_c_count == 1:
            logger.warning(
                "[停机中] 收到信号 %s：不再派发新任务，等待手头在跑样本写盘（最多等 20s；再按一次 Ctrl+C 立即停止并回收全部 GPU 服务）...",
                signum,
            )
            stop_event.set()
            if active_task is not None and not active_task.done() and drain_watchdog is None:
                drain_watchdog = asyncio.create_task(_drain_timeout(20.0))
        elif ctrl_c_count == 2:
            logger.warning("[强退中] 正在立即取消在途任务并回收 vLLM / Aligner / TTS 所有 GPU 进程，请稍候几秒...")
            stop_event.set()
            if active_task is not None and not active_task.done():
                active_task.cancel()
            else:
                raise KeyboardInterrupt
        else:
            logger.warning("[强退中] 正在清理 GPU 进程，请等待几秒完成后自动返回命令行...")

    for sig in (signal.SIGINT, signal.SIGTERM, *( [signal.SIGHUP] if hasattr(signal, "SIGHUP") else [] )):
        try:
            loop.add_signal_handler(sig, _handle_stop_signal, int(sig))
        except NotImplementedError:
            signal.signal(sig, lambda s, _f: _handle_stop_signal(int(s)))

    supervisor: ElasticServiceSupervisor | None = None
    llm_router = None
    tts_router = None
    aligner: AlignerProvider = ProportionalAligner()
    monitor_task: asyncio.Task[None] | None = None

    try:
        managed_tts_providers: dict[str, Qwen3TTSProvider] = {}
        managed_backend_specs: list[TTSBackendSpec] | None = None
        external_tts_cfgs: list[TTSEndpointConfig] = []
        if args.tts_backends_config:
            managed_backend_specs, external_tts_cfgs = load_tts_backends_yaml(
                path=args.tts_backends_config,
                default_gpus=tts_gpus,
                default_worker_vram_gb=args.tts_worker_gb,
                default_batch_size=args.tts_batch_size,
                default_python=args.tts_python,
            )
            if need_tts and not managed_backend_specs and not external_tts_cfgs:
                raise ValueError(f"No enabled TTS backends found in {args.tts_backends_config}")

        if args.mock:
            llm_router = WeightedRouter([(MockTextLLM(), 1.0)])
            tts_router = WeightedRouter(
                [(MockTTSProvider(sample_rate=task_cfg.acoustic.sample_rate, cache_dir=args.tts_cache_dir), 1.0)]
            )
        else:
            need_managed_tts = need_tts and (managed_backend_specs is None or len(managed_backend_specs) > 0)
            supervisor = ElasticServiceSupervisor(
                root_dir=ROOT_DIR,
                llm_model=args.llm_model,
                tts_model=args.tts_model,
                tts_mode=args.tts_mode,
                llm_gpu=args.llm_gpu,
                tts_gpus=tts_gpus,
                reserve_gb=args.reserve_gb,
                worker_vram_gb=args.tts_worker_gb,
                max_tts_per_gpu=args.max_tts_per_gpu,
                max_total_tts=args.max_total_tts,
                poll_interval_s=args.poll_interval,
                vllm_bin=args.vllm_bin,
                tts_python=args.tts_python,
                llm_port=args.llm_port,
                tts_base_port=args.tts_base_port,
                startup_timeout_s=args.startup_timeout,
                aligner_model=args.aligner_model,
                aligner_gpu=args.aligner_gpu,
                aligner_port=args.aligner_port,
                aligner_python=args.aligner_python,
                tts_batch_size=args.tts_batch_size,
                tts_backends=managed_backend_specs if managed_backend_specs else None,
                llm_max_gb=args.llm_max_gb,
                llm_enforce_eager=True if args.llm_enforce_eager else None,
                fast_start=not args.no_fast_start,
            )
            llm_plan, tts_urls = await supervisor.start_initial(need_llm=need_llm, need_tts=need_managed_tts)

            if need_tts and supervisor.aligner_url:
                aligner = HTTPAlignerProvider(
                    AlignerConfig(
                        kind="http_aligner",
                        endpoints=[supervisor.aligner_url],
                        max_concurrency_per_endpoint=4,
                        timeout_s=60.0,
                    )
                )

            if need_llm:
                assert llm_plan is not None
                llm_cfg = LLMEndpointConfig(
                    name="local-llm",
                    base_url=supervisor.llm_base_url,
                    api_key="EMPTY",
                    model=args.llm_model,
                    max_concurrency=llm_plan.max_concurrency,
                    temperature=0.8,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                llm_router = WeightedRouter([(OpenAICompatLLM(llm_cfg), 1.0)])
            else:
                llm_router = WeightedRouter([(MockTextLLM(), 1.0)])

            if need_tts:
                router_entries: list[tuple[TTSProvider, float]] = []
                if need_managed_tts:
                    for spec in supervisor.tts_backends:
                        urls = supervisor.ready_urls_by_backend.get(spec.name, [])
                        if len(supervisor.tts_backends) == 1 and not urls:
                            urls = tts_urls
                        tts_cfg = TTSEndpointConfig(
                            name=spec.name,
                            kind=spec.kind,
                            api_format=spec.api_format,
                            endpoints=urls,
                            model=Path(spec.model_path).name if spec.model_path else spec.name,
                            mode=spec.mode,
                            max_concurrency_per_endpoint=max(1, spec.batch_size),
                            timeout_s=180.0,
                            weight=spec.weight,
                            supports_emotion_instruct=spec.supports_emotion_instruct,
                            requires_ref_audio=spec.requires_ref_audio,
                            extra_params=spec.extra_params,
                        )
                        prov = Qwen3TTSProvider(
                            tts_cfg,
                            cache_dir=args.tts_cache_dir,
                            allow_empty_endpoints=(len(supervisor.tts_backends) > 1 or bool(external_tts_cfgs)),
                        )
                        managed_tts_providers[spec.name] = prov
                        router_entries.append((prov, spec.weight))

                for ext_cfg in external_tts_cfgs:
                    ext_prov = Qwen3TTSProvider(ext_cfg, cache_dir=args.tts_cache_dir)
                    router_entries.append((ext_prov, ext_cfg.weight))

                tts_router = WeightedRouter(router_entries)
                summary = ", ".join(
                    f"{p.name}(w={w}, eps={len(getattr(p, 'active_endpoints', []))}, "
                    f"emo={getattr(p, 'supports_emotion_instruct', False)})"
                    for p, w in router_entries
                )
                logger.info("Active TTS router pool: %s", summary)
            else:
                tts_router = WeightedRouter(
                    [(MockTTSProvider(sample_rate=task_cfg.acoustic.sample_rate, cache_dir=args.tts_cache_dir), 1.0)]
                )

            if need_managed_tts and managed_tts_providers:
                monitor_task = asyncio.create_task(
                    supervisor.monitor_loop(tts_providers=managed_tts_providers, stop_event=stop_event)
                )

        ctx = TaskContext(
            output_dir=Path(args.output_dir),
            llm_router=llm_router,
            tts_router=tts_router,
            aligner=aligner,
            audio_llm=None,
        )
        task = FullDuplexTask(task_cfg)
        resume = not args.no_resume
        # Feed enough concurrent tasks so elastic scale-up + micro-batching stay saturated
        pipeline_concurrency = max(task_cfg.concurrency, args.max_total_tts * max(2, args.tts_batch_size // 2))

        target_num = 0 if args.continuous else args.num_samples
        if args.stage == "run":
            coro = task.run_end_to_end(
                num_samples=target_num,
                ctx=ctx,
                resume=resume,
                id_prefix=args.id_prefix,
                stop_event=stop_event,
                concurrency=pipeline_concurrency,
                per_pattern=args.per_pattern,
            )
        elif args.stage == "scripts":
            coro = task.run_stage1_scripts(
                num_samples=target_num,
                ctx=ctx,
                resume=resume,
                id_prefix=args.id_prefix,
                stop_event=stop_event,
                concurrency=pipeline_concurrency,
                per_pattern=args.per_pattern,
            )
        elif args.stage == "render":
            coro = task.run_stage2_3_render(
                ctx=ctx,
                resume=resume,
                stop_event=stop_event,
                concurrency=pipeline_concurrency,
            )
        else:
            coro = task.run_stage4_qc(
                ctx=ctx,
                rendered_jsonl=Path(args.rendered_jsonl) if args.rendered_jsonl else None,
                resume=resume,
                stop_event=stop_event,
                concurrency=pipeline_concurrency,
            )

        active_task = asyncio.create_task(coro)
        try:
            stats = await active_task
        except asyncio.CancelledError:
            logger.warning("[停机中] 主任务已取消，正在进入 GPU 进程回收...")
            stats = None

        if stats is not None:
            status_word = "INTERRUPTED (safe to resume)" if stats.interrupted else "COMPLETED"
            total_saved = stats.skipped_existing + stats.succeeded
            dur_hours = stats.total_duration_ms / 3600000.0
            dur_mins = stats.total_duration_ms / 60000.0
            dur_str = f" | total_audio={dur_hours:.2f}h ({dur_mins:.1f}min)" if stats.total_duration_ms > 0 else ""
            print(
                f"[{args.stage}] {status_word} in {stats.elapsed_s:.2f}s | "
                f"total_saved={total_saved} (ok={stats.succeeded} skipped={stats.skipped_existing} "
                f"filtered={stats.filtered} failed={stats.failed}){dur_str}",
                flush=True,
            )
    finally:
        stop_event.set()
        if drain_watchdog is not None:
            drain_watchdog.cancel()
        if monitor_task is not None:
            monitor_task.cancel()
            try:
                await asyncio.gather(monitor_task, return_exceptions=True)
            except BaseException:
                pass
        # Always shut down child GPU processes first (masked against extra Ctrl+C) so GPU VRAM is guaranteed freed
        if supervisor is not None:
            supervisor.shutdown_all()
        for closer in (
            llm_router.close_all() if llm_router is not None else None,
            tts_router.close_all() if tts_router is not None else None,
            aligner.close(),
        ):
            if closer is not None:
                try:
                    await closer
                except BaseException:
                    pass


def main() -> None:
    args = parse_args()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if args.log_file:
        lf = Path(args.log_file)
        lf.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(lf, mode="a", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
    )
    # Suppress noisy per-request HTTP 200 INFO logs from httpx/httpcore (still show WARNING/ERROR)
    for noisy_logger in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    try:
        asyncio.run(run_async(args))
    except KeyboardInterrupt:
        logger.warning("Forced exit via Ctrl+C.")


if __name__ == "__main__":
    main()
