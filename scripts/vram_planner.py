#!/usr/bin/env python3
"""CLI wrapper around datagen.runtime.vram for static shell launch scripts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running without editable install
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datagen.runtime.vram import (  # noqa: E402
    DEFAULT_RESERVE_GB,
    TTS_WORKER_VRAM_GB,
    GPUStatus,
    LLMPlan,
    TTSPlan,
    plan_llm,
    plan_tts,
    query_gpu_statuses,
    write_runtime_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute safe VRAM allocation and emit configs/models.runtime.yaml.")
    parser.add_argument("--run-mode", default="all", choices=["all", "llm", "tts"])
    parser.add_argument("--llm-gpu", type=int, default=0)
    parser.add_argument("--tts-gpus", default="1")
    parser.add_argument("--llm-port", type=int, default=8000)
    parser.add_argument("--tts-base-port", type=int, default=9001)
    parser.add_argument("--llm-model", default="/lizhou/models/Qwen3-8B")
    parser.add_argument("--tts-model", default="/lizhou/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    parser.add_argument("--reserve-gb", type=float, default=DEFAULT_RESERVE_GB)
    parser.add_argument("--tts-worker-gb", type=float, default=TTS_WORKER_VRAM_GB)
    parser.add_argument("--max-tts-per-gpu", type=int, default=6)
    parser.add_argument("--num-tts-workers", type=int, default=None)
    parser.add_argument("--out-config", default="configs/models.runtime.yaml")
    parser.add_argument("--mock-vram-json", default=None)
    args = parser.parse_args()

    tts_gpu_ids = [int(x.strip()) for x in args.tts_gpus.split(",") if x.strip()]
    needed_gpus: list[int] = []
    if args.run_mode in ("all", "llm"):
        needed_gpus.append(args.llm_gpu)
    if args.run_mode in ("all", "tts"):
        for gid in tts_gpu_ids:
            if gid not in needed_gpus:
                needed_gpus.append(gid)

    if args.mock_vram_json:
        raw = json.loads(args.mock_vram_json)
        statuses = {
            int(k): GPUStatus(
                gpu_id=int(k),
                total_gb=float(v[0]),
                used_gb=float(v[1]),
                free_gb=round(max(0.0, float(v[0]) - float(v[1])), 2),
            )
            for k, v in raw.items()
        }
    else:
        statuses = query_gpu_statuses(needed_gpus)

    llm_p: LLMPlan | None = None
    tts_p: TTSPlan | None = None

    if args.run_mode in ("all", "llm"):
        llm_p = plan_llm(statuses[args.llm_gpu], args.llm_model, args.reserve_gb)
    if args.run_mode in ("all", "tts"):
        tts_p = plan_tts(
            [statuses[gid] for gid in tts_gpu_ids],
            reserve_gb=args.reserve_gb,
            base_port=args.tts_base_port,
            worker_vram_gb=args.tts_worker_gb,
            max_workers_per_gpu=args.max_tts_per_gpu,
            explicit_total_workers=args.num_tts_workers,
        )

    write_runtime_config(
        out_path=Path(args.out_config),
        run_mode=args.run_mode,
        llm_model=args.llm_model,
        llm_plan=llm_p,
        tts_model=args.tts_model,
        tts_plan=tts_p,
        llm_port=args.llm_port,
    )

    payload = {
        "reserve_gb": args.reserve_gb,
        "runtime_config": args.out_config,
        "llm": llm_p.__dict__ if llm_p else None,
        "tts": {
            "per_gpu": tts_p.per_gpu_summary,
            "workers": [w.__dict__ for w in tts_p.workers],
        }
        if tts_p
        else None,
    }
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
