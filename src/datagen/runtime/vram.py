from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

DEFAULT_RESERVE_GB = 15.0  # Safe buffer in the 15~20 GiB range
TTS_WORKER_VRAM_GB = 6.0   # Conservative per-worker footprint for Qwen3-TTS-12Hz-1.7B (bf16 + peak)


@dataclass
class GPUStatus:
    gpu_id: int
    total_gb: float
    used_gb: float
    free_gb: float


@dataclass
class LLMPlan:
    gpu_id: int
    total_gb: float
    used_gb: float
    free_gb: float
    reserve_gb: float
    usable_gb: float
    gpu_memory_utilization: float
    max_model_len: int
    enforce_eager: bool
    max_concurrency: int


@dataclass
class TTSWorkerSlot:
    gpu_id: int
    port: int


@dataclass
class TTSPlan:
    per_gpu_summary: list[dict[str, Any]]
    workers: list[TTSWorkerSlot]


@dataclass
class TTSScalingDelta:
    add_gpus: list[int]          # GPU IDs to spawn 1 new TTS worker each
    remove_gpu_counts: dict[int, int]  # GPU ID -> number of TTS workers to drain & stop


def query_gpu_statuses(gpu_ids: list[int]) -> dict[int, GPUStatus]:
    """Query actual (total, used, free) VRAM in GiB via nvidia-smi (fallback to torch.cuda)."""
    statuses: dict[int, GPUStatus] = {}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                continue
            idx = int(parts[0])
            if idx in gpu_ids:
                total_mib, used_mib, free_mib = float(parts[1]), float(parts[2]), float(parts[3])
                statuses[idx] = GPUStatus(
                    gpu_id=idx,
                    total_gb=round(total_mib / 1024.0, 2),
                    used_gb=round(used_mib / 1024.0, 2),
                    free_gb=round(free_mib / 1024.0, 2),
                )
    except Exception:
        pass

    missing = [gid for gid in gpu_ids if gid not in statuses]
    if missing:
        try:
            import torch

            for gid in missing:
                if torch.cuda.is_available() and gid < torch.cuda.device_count():
                    free_b, total_b = torch.cuda.mem_get_info(gid)
                    total_gb = total_b / (1024.0**3)
                    free_gb = free_b / (1024.0**3)
                    used_gb = max(0.0, total_gb - free_gb)
                    statuses[gid] = GPUStatus(
                        gpu_id=gid,
                        total_gb=round(total_gb, 2),
                        used_gb=round(used_gb, 2),
                        free_gb=round(free_gb, 2),
                    )
        except Exception:
            pass

    for gid in gpu_ids:
        if gid not in statuses:
            raise RuntimeError(
                f"Unable to query VRAM for GPU {gid}. Make sure nvidia-smi or CUDA PyTorch is available."
            )
    return statuses


def estimate_llm_min_gb(model_path: str) -> float:
    name = model_path.lower()
    if "1.7b" in name or "1_7b" in name or "0.6b" in name or "1.5b" in name:
        return 5.0
    if "3b" in name or "4b" in name:
        return 9.5
    if "14b" in name:
        return 30.0
    if "32b" in name:
        return 66.0
    if "70b" in name or "72b" in name:
        return 110.0
    return 17.0


def estimate_llm_shared_cap_gb(model_path: str) -> float:
    """Recommended VRAM cap when LLM shares a GPU with TTS workers (avoids starving TTS on empty 140GiB GPUs)."""
    name = model_path.lower()
    if "1.7b" in name or "1_7b" in name or "0.6b" in name or "1.5b" in name:
        return 10.0
    if "3b" in name or "4b" in name:
        return 16.0
    if "14b" in name:
        return 42.0
    if "32b" in name:
        return 78.0
    if "70b" in name or "72b" in name:
        return 120.0
    return 30.0


def plan_llm(
    status: GPUStatus,
    model_path: str,
    reserve_gb: float,
    max_vram_gb: Optional[float] = None,
    shared_with_tts: bool = False,
    enforce_eager: Optional[bool] = None,
) -> LLMPlan:
    raw_usable_gb = max(0.0, round(status.free_gb - reserve_gb, 2))
    min_req = estimate_llm_min_gb(model_path)
    if raw_usable_gb < min_req:
        hint = (
            f"可用显存不足！GPU {status.gpu_id}: total={status.total_gb:.1f}GiB, "
            f"used={status.used_gb:.1f}GiB, free={status.free_gb:.1f}GiB, "
            f"额外预留={reserve_gb:.1f}GiB -> 剩余可用仅 {raw_usable_gb:.1f}GiB (< {model_path} 最低需求 {min_req:.1f}GiB)。\n"
            f"建议：\n"
            f"  1) 若剩余可用 >= 5.0GiB，可改用轻量化模型：LLM_MODEL=/lizhou/models/Qwen3_1_7B\n"
            f"  2) 或释放 GPU {status.gpu_id} 上的其他占用进程，或将 RESERVE_VRAM_GB 下调至 15（当前 {reserve_gb:.1f}）"
        )
        raise RuntimeError(hint)

    cap_gb: Optional[float] = None
    if max_vram_gb is not None:
        cap_gb = max(min_req, float(max_vram_gb))
    elif shared_with_tts:
        cap_gb = estimate_llm_shared_cap_gb(model_path)

    usable_gb = round(min(raw_usable_gb, cap_gb), 2) if cap_gb is not None else raw_usable_gb
    util = min(0.88, round(usable_gb / max(status.total_gb, 1.0), 3))
    low_budget = usable_gb < 28.0
    eff_eager = low_budget if enforce_eager is None else bool(enforce_eager)
    return LLMPlan(
        gpu_id=status.gpu_id,
        total_gb=status.total_gb,
        used_gb=status.used_gb,
        free_gb=status.free_gb,
        reserve_gb=reserve_gb,
        usable_gb=usable_gb,
        gpu_memory_utilization=max(0.05, util),
        max_model_len=4096 if low_budget else 8192,
        enforce_eager=eff_eager,
        max_concurrency=16 if low_budget else 32,
    )


def plan_tts(
    statuses: list[GPUStatus],
    reserve_gb: float,
    base_port: int = 9001,
    worker_vram_gb: float = TTS_WORKER_VRAM_GB,
    max_workers_per_gpu: int = 6,
    explicit_total_workers: Optional[int] = None,
) -> TTSPlan:
    per_gpu: list[dict[str, Any]] = []
    workers: list[TTSWorkerSlot] = []
    port_cursor = base_port

    for st in statuses:
        usable_gb = max(0.0, round(st.free_gb - reserve_gb, 2))
        cap = min(max_workers_per_gpu, int(usable_gb // worker_vram_gb))
        per_gpu.append(
            {
                "gpu_id": st.gpu_id,
                "total_gb": st.total_gb,
                "used_gb": st.used_gb,
                "free_gb": st.free_gb,
                "reserve_gb": reserve_gb,
                "usable_gb": usable_gb,
                "max_workers": cap,
                "assigned_workers": 0,
            }
        )

    total_cap = sum(item["max_workers"] for item in per_gpu)
    if total_cap <= 0:
        detail = "; ".join(
            f"GPU {g['gpu_id']}: free={g['free_gb']:.1f}GiB, reserve={reserve_gb:.1f}GiB -> usable={g['usable_gb']:.1f}GiB"
            for g in per_gpu
        )
        raise RuntimeError(
            f"留出 {reserve_gb:.1f}GiB 防 OOM 缓冲后，剩余可用显存不足以启动哪怕 1 个 Qwen3-TTS worker（需 {worker_vram_gb:.1f}GiB/个）。\n"
            f"当前显存详情：{detail}\n"
            f"建议：清理卡上其他任务、多加一张卡（如 TTS_GPUS=0,1），或将 RESERVE_VRAM_GB 调整为 15。"
        )

    target_total = total_cap if explicit_total_workers is None else min(explicit_total_workers, total_cap)
    while len(workers) < target_total:
        added = False
        for item in per_gpu:
            if item["assigned_workers"] < item["max_workers"]:
                workers.append(TTSWorkerSlot(gpu_id=item["gpu_id"], port=port_cursor))
                item["assigned_workers"] += 1
                port_cursor += 1
                added = True
                if len(workers) >= target_total:
                    break
        if not added:
            break

    return TTSPlan(per_gpu_summary=per_gpu, workers=workers)


def plan_tts_delta(
    statuses: dict[int, GPUStatus],
    active_counts_by_gpu: dict[int, int],
    reserve_gb: float = DEFAULT_RESERVE_GB,
    worker_vram_gb: float = TTS_WORKER_VRAM_GB,
    max_workers_per_gpu: int = 6,
    max_total_workers: int = 12,
    hysteresis_gb: float = 1.5,
) -> TTSScalingDelta:
    """Compute incremental scale-up / scale-down actions from live GPU free VRAM.

    Note: `statuses[gid].free_gb` already reflects VRAM consumed by active workers.
    - Scale up when `free_gb >= reserve_gb + worker_vram_gb` (keeps `reserve_gb` intact after spawn).
    - Scale down when `free_gb < reserve_gb - hysteresis_gb` (external spike encroached on reserve).
    """
    add_gpus: list[int] = []
    remove_counts: dict[int, int] = {}

    total_active = sum(active_counts_by_gpu.values())

    # 1. Check scale-down first to protect OOM headroom immediately
    for gid, st in statuses.items():
        cur = active_counts_by_gpu.get(gid, 0)
        if cur > 0 and st.free_gb < (reserve_gb - hysteresis_gb):
            deficit = reserve_gb - st.free_gb
            n_rem = min(cur, max(1, math.ceil(deficit / worker_vram_gb)))
            # Keep at least 1 worker alive globally unless VRAM is critically low (< 6 GiB free)
            if total_active - n_rem <= 0 and st.free_gb >= 6.0 and cur > 0:
                n_rem = max(0, cur - 1)
            if n_rem > 0:
                remove_counts[gid] = n_rem
                total_active -= n_rem

    # 2. Check scale-up when new VRAM is freed (e.g. co-located training finished)
    if not remove_counts:
        # Sort GPUs by most free headroom first for balanced scaling
        ordered_gids = sorted(statuses.keys(), key=lambda g: statuses[g].free_gb, reverse=True)
        for gid in ordered_gids:
            st = statuses[gid]
            cur = active_counts_by_gpu.get(gid, 0)
            headroom = st.free_gb - reserve_gb
            room_for_more = min(
                max(0, max_workers_per_gpu - cur),
                max(0, int(headroom // worker_vram_gb)),
                max(0, max_total_workers - (total_active + len(add_gpus))),
            )
            for _ in range(room_for_more):
                add_gpus.append(gid)

    return TTSScalingDelta(add_gpus=add_gpus, remove_gpu_counts=remove_counts)


def write_runtime_config(
    out_path: Path,
    run_mode: str,
    llm_model: str,
    llm_plan: Optional[LLMPlan],
    tts_model: str,
    tts_plan: Optional[TTSPlan],
    llm_port: int = 8000,
) -> None:
    existing: dict[str, Any] = {}
    if out_path.exists() and run_mode in ("llm", "tts"):
        existing = yaml.safe_load(out_path.read_text(encoding="utf-8")) or {}

    data: dict[str, Any] = {
        "tts_cache_dir": existing.get("tts_cache_dir", "cache/tts"),
        "text_llms": existing.get("text_llms", []),
        "tts_providers": existing.get("tts_providers", []),
        "aligner": existing.get(
            "aligner",
            {
                "kind": "proportional",
                "endpoints": ["http://127.0.0.1:9100"],
                "max_concurrency_per_endpoint": 16,
                "timeout_s": 30,
            },
        ),
        "audio_llm": existing.get(
            "audio_llm",
            {
                "enabled": False,
                "base_url": "http://127.0.0.1:8010/v1",
                "api_key": "EMPTY",
                "model": "Qwen2.5-Omni-7B",
                "max_concurrency": 8,
                "timeout_s": 90,
            },
        ),
    }

    if llm_plan is not None:
        data["text_llms"] = [
            {
                "name": "local-llm",
                "base_url": f"http://127.0.0.1:{llm_port}/v1",
                "api_key": "EMPTY",
                "model": llm_model,
                "max_concurrency": llm_plan.max_concurrency,
                "timeout_s": 90,
                "temperature": 0.8,
                "weight": 1.0,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
        ]

    if tts_plan is not None:
        data["tts_providers"] = [
            {
                "name": "local-qwen3-tts",
                "kind": "qwen3_tts",
                "api_format": "custom",
                "endpoints": [f"http://127.0.0.1:{w.port}" for w in tts_plan.workers],
                "api_key": "EMPTY",
                "model": Path(tts_model).name,
                "max_concurrency_per_endpoint": 6,
                "timeout_s": 180,
                "weight": 1.0,
                "default_sample_rate": 24000,
            }
        ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Auto-generated by datagen.runtime.vram based on live GPU free VRAM minus safety reserve.\n"
    out_path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
