from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Optional

logger = logging.getLogger(__name__)


def load_existing_stats(jsonl_path: Path, id_field: str = "sample_id") -> tuple[set[str], int]:
    """Read already-completed sample IDs and cumulative audio duration (ms) for crash-safe resume."""
    existing: set[str] = set()
    total_duration_ms = 0
    if not jsonl_path.exists():
        return existing, 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if id_field in obj:
                    sid = str(obj[id_field])
                    if sid not in existing:
                        existing.add(sid)
                        dur = obj.get("duration_ms")
                        if isinstance(dur, (int, float)) and dur > 0:
                            total_duration_ms += int(dur)
            except json.JSONDecodeError:
                # Safely ignore any incomplete trailing line from an abrupt power-off
                continue
    return existing, total_duration_ms


def load_existing_ids(jsonl_path: Path, id_field: str = "sample_id") -> set[str]:
    """Read already-completed sample IDs from a JSONL file for crash-safe resume."""
    existing, _ = load_existing_stats(jsonl_path, id_field=id_field)
    return existing


def _fmt_duration(ms: int) -> str:
    mins = ms / 60000.0
    hours = mins / 60.0
    if hours >= 1.0:
        return f"{hours:.2f}h ({mins:.1f}min)"
    return f"{mins:.2f}min ({ms / 1000.0:.0f}s)"


@dataclass
class RunStats:
    total_requested: int = 0
    skipped_existing: int = 0
    succeeded: int = 0
    filtered: int = 0
    failed: int = 0
    interrupted: bool = False
    elapsed_s: float = 0.0
    existing_duration_ms: int = 0
    batch_duration_ms: int = 0

    @property
    def total_duration_ms(self) -> int:
        return self.existing_duration_ms + self.batch_duration_ms


class AsyncBatchRunner:
    """Queue-backed concurrent async runner with atomic JSONL append, live duration/count logging, and Ctrl+C resume."""

    def __init__(self, concurrency: int = 16, log_every: int = 10, log_interval_s: float = 15.0) -> None:
        self.concurrency = max(1, concurrency)
        self.log_every = max(1, log_every)
        self.log_interval_s = max(1.0, log_interval_s)

    async def run(
        self,
        items: Iterable[tuple[str, Any]],
        worker_fn: Callable[[str, Any], Awaitable[Optional[dict[str, Any]]]],
        output_jsonl: Path,
        resume: bool = True,
        id_field: str = "sample_id",
        stop_event: Optional[asyncio.Event] = None,
    ) -> RunStats:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        existing_ids, existing_dur_ms = (
            load_existing_stats(output_jsonl, id_field=id_field) if resume else (set(), 0)
        )

        item_list = list(items)
        stats = RunStats(total_requested=len(item_list), existing_duration_ms=existing_dur_ms)
        pending: list[tuple[str, Any]] = []
        for item_id, payload in item_list:
            if item_id in existing_ids:
                stats.skipped_existing += 1
            else:
                pending.append((item_id, payload))

        if not pending:
            logger.info(
                "All %d items already exist in %s (累计时长 %s).",
                stats.total_requested,
                output_jsonl,
                _fmt_duration(stats.total_duration_ms),
            )
            return stats

        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        for pair in pending:
            queue.put_nowait(pair)

        write_lock = asyncio.Lock()
        t0 = time.perf_counter()
        last_log_t = t0
        total_pending = len(pending)
        processed = 0

        mode = "a" if resume else "w"
        with output_jsonl.open(mode, encoding="utf-8") as fp:

            async def _worker() -> None:
                nonlocal processed, last_log_t
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return
                    try:
                        item_id, payload = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return

                    try:
                        result = await worker_fn(item_id, payload)
                    except asyncio.CancelledError:
                        stats.interrupted = True
                        raise
                    except Exception as exc:
                        stats.failed += 1
                        processed += 1
                        logger.warning("Item %s failed: %s", item_id, exc)
                    else:
                        processed += 1
                        if result is None:
                            stats.filtered += 1
                        else:
                            dur = result.get("duration_ms")
                            if isinstance(dur, (int, float)) and dur > 0:
                                stats.batch_duration_ms += int(dur)
                            line = json.dumps(result, ensure_ascii=False)
                            async with write_lock:
                                fp.write(line + "\n")
                                fp.flush()
                            stats.succeeded += 1

                        now = time.perf_counter()
                        if (
                            processed % self.log_every == 0
                            or (now - last_log_t) >= self.log_interval_s
                            or processed == total_pending
                        ):
                            last_log_t = now
                            dt = max(0.01, now - t0)
                            sample_rate = processed / dt * 60.0
                            total_saved = stats.skipped_existing + stats.succeeded
                            if stats.total_duration_ms > 0:
                                audio_min_per_min = (stats.batch_duration_ms / 60000.0) / (dt / 60.0)
                                logger.info(
                                    "[生产进度] 累计 %d 条 (本次 +%d/%d, 过滤=%d, 失败=%d) | 累计时长 %s (本次 +%s) | 速率 %.1f条/min (%.1fmin音频/min)",
                                    total_saved,
                                    stats.succeeded,
                                    total_pending,
                                    stats.filtered,
                                    stats.failed,
                                    _fmt_duration(stats.total_duration_ms),
                                    _fmt_duration(stats.batch_duration_ms),
                                    sample_rate,
                                    audio_min_per_min,
                                )
                            else:
                                logger.info(
                                    "[生产进度] 累计 %d 条 (本次 +%d/%d, 过滤=%d, 失败=%d) | 速率 %.1f条/min",
                                    total_saved,
                                    stats.succeeded,
                                    total_pending,
                                    stats.filtered,
                                    stats.failed,
                                    sample_rate,
                                )
                    finally:
                        queue.task_done()

            n_workers = min(self.concurrency, total_pending)
            tasks = [asyncio.create_task(_worker()) for _ in range(n_workers)]
            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                stats.interrupted = True
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

            if stop_event is not None and stop_event.is_set():
                stats.interrupted = True

        stats.elapsed_s = round(time.perf_counter() - t0, 3)
        total_saved = stats.skipped_existing + stats.succeeded
        dur_part = f" | 累计时长 {_fmt_duration(stats.total_duration_ms)}" if stats.total_duration_ms > 0 else ""
        logger.info(
            "Batch %s in %.2fs: 累计=%d条 (本次 ok=%d, skipped=%d, filtered=%d, failed=%d)%s -> %s",
            "interrupted" if stats.interrupted else "finished",
            stats.elapsed_s,
            total_saved,
            stats.succeeded,
            stats.skipped_existing,
            stats.filtered,
            stats.failed,
            dur_part,
            output_jsonl,
        )
        return stats

    async def run_continuous(
        self,
        id_prefix: str,
        worker_fn: Callable[[str, int], Awaitable[Optional[dict[str, Any]]]],
        output_jsonl: Path,
        resume: bool = True,
        id_field: str = "sample_id",
        stop_event: Optional[asyncio.Event] = None,
    ) -> RunStats:
        """Run indefinitely until `stop_event` is set (Ctrl+C / SIGTERM), with zero queue memory bloat."""
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        existing_ids, existing_dur_ms = (
            load_existing_stats(output_jsonl, id_field=id_field) if resume else (set(), 0)
        )

        stats = RunStats(
            total_requested=0,
            skipped_existing=len(existing_ids),
            existing_duration_ms=existing_dur_ms,
        )
        logger.info(
            "Continuous mode started -> %s (已存在 %d 条, 累计时长 %s; 按 Ctrl+C 安全停止)",
            output_jsonl,
            stats.skipped_existing,
            _fmt_duration(stats.existing_duration_ms),
        )

        write_lock = asyncio.Lock()
        t0 = time.perf_counter()
        last_log_t = t0
        processed = 0
        next_idx = 0

        def _claim_next() -> tuple[str, int]:
            nonlocal next_idx
            while True:
                idx = next_idx
                next_idx += 1
                sid = f"{id_prefix}_{idx:06d}"
                if sid not in existing_ids:
                    return sid, idx

        mode = "a" if resume else "w"
        with output_jsonl.open(mode, encoding="utf-8") as fp:

            async def _worker() -> None:
                nonlocal processed, last_log_t
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return
                    item_id, idx = _claim_next()
                    try:
                        result = await worker_fn(item_id, idx)
                    except asyncio.CancelledError:
                        stats.interrupted = True
                        raise
                    except Exception as exc:
                        stats.failed += 1
                        processed += 1
                        logger.warning("Item %s failed: %s", item_id, exc)
                    else:
                        processed += 1
                        if result is None:
                            stats.filtered += 1
                        else:
                            dur = result.get("duration_ms")
                            if isinstance(dur, (int, float)) and dur > 0:
                                stats.batch_duration_ms += int(dur)
                            line = json.dumps(result, ensure_ascii=False)
                            async with write_lock:
                                fp.write(line + "\n")
                                fp.flush()
                            stats.succeeded += 1

                        now = time.perf_counter()
                        if processed % self.log_every == 0 or (now - last_log_t) >= self.log_interval_s:
                            last_log_t = now
                            dt = max(0.01, now - t0)
                            sample_rate = processed / dt * 60.0
                            total_saved = stats.skipped_existing + stats.succeeded
                            if stats.total_duration_ms > 0:
                                audio_min_per_min = (stats.batch_duration_ms / 60000.0) / (dt / 60.0)
                                logger.info(
                                    "[生产进度] 累计 %d 条 (本次 +%d/∞, 过滤=%d, 失败=%d) | 累计时长 %s (本次 +%s) | 速率 %.1f条/min (%.1fmin音频/min)",
                                    total_saved,
                                    stats.succeeded,
                                    stats.filtered,
                                    stats.failed,
                                    _fmt_duration(stats.total_duration_ms),
                                    _fmt_duration(stats.batch_duration_ms),
                                    sample_rate,
                                    audio_min_per_min,
                                )
                            else:
                                logger.info(
                                    "[生产进度] 累计 %d 条 (本次 +%d/∞, 过滤=%d, 失败=%d) | 速率 %.1f条/min",
                                    total_saved,
                                    stats.succeeded,
                                    stats.filtered,
                                    stats.failed,
                                    sample_rate,
                                )

            tasks = [asyncio.create_task(_worker()) for _ in range(self.concurrency)]
            try:
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:
                stats.interrupted = True
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

            if stop_event is not None and stop_event.is_set():
                stats.interrupted = True

        stats.elapsed_s = round(time.perf_counter() - t0, 3)
        total_saved = stats.skipped_existing + stats.succeeded
        dur_part = f" | 累计时长 {_fmt_duration(stats.total_duration_ms)}" if stats.total_duration_ms > 0 else ""
        logger.info(
            "Continuous run stopped in %.2fs: 累计=%d条 (本次 ok=%d, skipped=%d, filtered=%d, failed=%d)%s -> %s",
            stats.elapsed_s,
            total_saved,
            stats.succeeded,
            stats.skipped_existing,
            stats.filtered,
            stats.failed,
            dur_part,
            output_jsonl,
        )
        return stats

    async def run_staged_pipeline(
        self,
        *,
        stage1_fn: Callable[[str, Any], Awaitable[Any]],
        stage2_fn: Callable[[str, Any], Awaitable[Any]],
        stage3_fn: Callable[[str, Any], Awaitable[Optional[dict[str, Any]]]],
        output_jsonl: Path,
        items: Optional[Iterable[tuple[str, Any]]] = None,
        id_prefix: str = "fd",
        resume: bool = True,
        id_field: str = "sample_id",
        stop_event: Optional[asyncio.Event] = None,
        stage1_concurrency: int = 24,
        stage2_concurrency: int = 32,
        stage3_concurrency: int = 24,
        script_buffer_size: int = 64,
        qc_buffer_size: int = 64,
    ) -> RunStats:
        """3-stage decoupled producer-consumer pipeline keeping GPU Stage 2 100% saturated.

        Stage 1 (LLM script gen) prefetches ready scripts into a bounded RAM queue (`q12`),
        completely hiding external API latency/jitter from GPU-bound Stage 2 (TTS + Aligner + Render).
        Finished renders hand off immediately into `q23` for asynchronous Stage 3 (QC + JSONL write)
        so TTS workers grab the next buffered script with zero idle gap.
        """
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        existing_ids, existing_dur_ms = (
            load_existing_stats(output_jsonl, id_field=id_field) if resume else (set(), 0)
        )

        is_continuous = items is None
        pending: list[tuple[str, Any]] = []
        if not is_continuous:
            item_list = list(items)  # type: ignore[arg-type]
            stats = RunStats(total_requested=len(item_list), existing_duration_ms=existing_dur_ms)
            for item_id, payload in item_list:
                if item_id in existing_ids:
                    stats.skipped_existing += 1
                else:
                    pending.append((item_id, payload))
            if not pending:
                logger.info(
                    "All %d items already exist in %s (累计时长 %s).",
                    stats.total_requested,
                    output_jsonl,
                    _fmt_duration(stats.total_duration_ms),
                )
                return stats
        else:
            stats = RunStats(
                total_requested=0,
                skipped_existing=len(existing_ids),
                existing_duration_ms=existing_dur_ms,
            )

        s1_n = max(1, stage1_concurrency if is_continuous else min(stage1_concurrency, len(pending)))
        s2_n = max(1, stage2_concurrency if is_continuous else min(stage2_concurrency, len(pending)))
        s3_n = max(1, stage3_concurrency if is_continuous else min(stage3_concurrency, len(pending)))
        q12_max = max(s2_n * 2, script_buffer_size)
        q23_max = max(s3_n * 2, qc_buffer_size)

        logger.info(
            "Decoupled 3-stage pipeline started -> %s (%s, 已存在 %d 条, 累计时长 %s | "
            "workers: script=%d, gpu_tts=%d, qc=%d | prefetch_buf=%d)",
            output_jsonl,
            "continuous" if is_continuous else f"target=+{len(pending)}",
            stats.skipped_existing,
            _fmt_duration(stats.existing_duration_ms),
            s1_n,
            s2_n,
            s3_n,
            q12_max,
        )

        q12: asyncio.Queue[Optional[tuple[str, Any]]] = asyncio.Queue(maxsize=q12_max)
        q23: asyncio.Queue[Optional[tuple[str, Any]]] = asyncio.Queue(maxsize=q23_max)
        write_lock = asyncio.Lock()
        t0 = time.perf_counter()
        last_log_t = t0
        processed = 0
        total_pending = len(pending)
        pending_pos = 0
        next_cont_idx = 0

        def _claim_next() -> Optional[tuple[str, Any]]:
            nonlocal pending_pos, next_cont_idx
            if not is_continuous:
                if pending_pos >= total_pending:
                    return None
                pair = pending[pending_pos]
                pending_pos += 1
                return pair
            while True:
                idx = next_cont_idx
                next_cont_idx += 1
                sid = f"{id_prefix}_{idx:06d}"
                if sid not in existing_ids:
                    return sid, (idx, None)

        async def _put_or_stop(q: asyncio.Queue[Optional[tuple[str, Any]]], item: tuple[str, Any]) -> bool:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return False
                try:
                    q.put_nowait(item)
                    return True
                except asyncio.QueueFull:
                    await asyncio.sleep(0.05)

        def _maybe_log(force: bool = False) -> None:
            nonlocal last_log_t
            now = time.perf_counter()
            if not (
                force
                or processed % self.log_every == 0
                or (now - last_log_t) >= self.log_interval_s
                or (not is_continuous and processed == total_pending)
            ):
                return
            last_log_t = now
            dt = max(0.01, now - t0)
            sample_rate = processed / dt * 60.0
            total_saved = stats.skipped_existing + stats.succeeded
            target_str = "∞" if is_continuous else str(total_pending)
            buf_str = f" | 缓冲[script={q12.qsize()}/{q12_max}, qc={q23.qsize()}]"
            if stats.total_duration_ms > 0:
                audio_min_per_min = (stats.batch_duration_ms / 60000.0) / (dt / 60.0)
                logger.info(
                    "[生产进度] 累计 %d 条 (本次 +%d/%s, 过滤=%d, 失败=%d) | 累计时长 %s (本次 +%s) | "
                    "速率 %.1f条/min (%.1fmin音频/min)%s",
                    total_saved,
                    stats.succeeded,
                    target_str,
                    stats.filtered,
                    stats.failed,
                    _fmt_duration(stats.total_duration_ms),
                    _fmt_duration(stats.batch_duration_ms),
                    sample_rate,
                    audio_min_per_min,
                    buf_str,
                )
            else:
                logger.info(
                    "[生产进度] 累计 %d 条 (本次 +%d/%s, 过滤=%d, 失败=%d) | 速率 %.1f条/min%s",
                    total_saved,
                    stats.succeeded,
                    target_str,
                    stats.filtered,
                    stats.failed,
                    sample_rate,
                    buf_str,
                )

        mode = "a" if resume else "w"
        with output_jsonl.open(mode, encoding="utf-8") as fp:

            async def _stage1_worker() -> None:
                nonlocal processed
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return
                    pair = _claim_next()
                    if pair is None:
                        return
                    item_id, payload = pair
                    try:
                        res1 = await stage1_fn(item_id, payload)
                    except asyncio.CancelledError:
                        stats.interrupted = True
                        raise
                    except Exception as exc:
                        stats.failed += 1
                        processed += 1
                        logger.warning("Item %s failed in Stage 1 (script): %s", item_id, exc)
                        _maybe_log()
                        continue

                    if not await _put_or_stop(q12, (item_id, res1)):
                        return

            async def _stage2_worker() -> None:
                nonlocal processed
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return
                    try:
                        entry = await asyncio.wait_for(q12.get(), timeout=0.2)
                    except asyncio.TimeoutError:
                        continue
                    if entry is None:
                        return
                    if stop_event is not None and stop_event.is_set():
                        return
                    item_id, res1 = entry
                    try:
                        res2 = await stage2_fn(item_id, res1)
                    except asyncio.CancelledError:
                        stats.interrupted = True
                        raise
                    except Exception as exc:
                        stats.failed += 1
                        processed += 1
                        logger.warning("Item %s failed in Stage 2/3 (TTS/render): %s", item_id, exc)
                        _maybe_log()
                        continue
                    # Always hand off already-rendered audio to Stage 3 so GPU work is never wasted
                    await q23.put((item_id, res2))

            async def _stage3_worker() -> None:
                nonlocal processed
                while True:
                    entry = await q23.get()
                    if entry is None:
                        return
                    item_id, res2 = entry
                    try:
                        result = await stage3_fn(item_id, res2)
                    except asyncio.CancelledError:
                        stats.interrupted = True
                        raise
                    except Exception as exc:
                        stats.failed += 1
                        processed += 1
                        logger.warning("Item %s failed in Stage 4 (QC): %s", item_id, exc)
                        _maybe_log()
                        continue

                    processed += 1
                    if result is None:
                        stats.filtered += 1
                    else:
                        dur = result.get("duration_ms")
                        if isinstance(dur, (int, float)) and dur > 0:
                            stats.batch_duration_ms += int(dur)
                        line = json.dumps(result, ensure_ascii=False)
                        async with write_lock:
                            fp.write(line + "\n")
                            fp.flush()
                        stats.succeeded += 1
                    _maybe_log()

            s1_tasks = [asyncio.create_task(_stage1_worker()) for _ in range(s1_n)]
            s2_tasks = [asyncio.create_task(_stage2_worker()) for _ in range(s2_n)]
            s3_tasks = [asyncio.create_task(_stage3_worker()) for _ in range(s3_n)]
            all_tasks = s1_tasks + s2_tasks + s3_tasks

            try:
                await asyncio.gather(*s1_tasks)
                for _ in range(s2_n):
                    try:
                        q12.put_nowait(None)
                    except asyncio.QueueFull:
                        # On stop_event, s2 workers exit via timeout check; in normal flow drain slot
                        if stop_event is None or not stop_event.is_set():
                            await q12.put(None)
                await asyncio.gather(*s2_tasks)
                for _ in range(s3_n):
                    await q23.put(None)
                await asyncio.gather(*s3_tasks)
            except asyncio.CancelledError:
                stats.interrupted = True
                for t in all_tasks:
                    if not t.done():
                        t.cancel()
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*all_tasks, return_exceptions=True),
                        timeout=3.0,
                    )
                except asyncio.TimeoutError:
                    pass

            if stop_event is not None and stop_event.is_set():
                stats.interrupted = True

        stats.elapsed_s = round(time.perf_counter() - t0, 3)
        total_saved = stats.skipped_existing + stats.succeeded
        dur_part = f" | 累计时长 {_fmt_duration(stats.total_duration_ms)}" if stats.total_duration_ms > 0 else ""
        logger.info(
            "Pipeline %s in %.2fs: 累计=%d条 (本次 ok=%d, skipped=%d, filtered=%d, failed=%d)%s -> %s",
            "interrupted" if stats.interrupted else "finished",
            stats.elapsed_s,
            total_saved,
            stats.succeeded,
            stats.skipped_existing,
            stats.filtered,
            stats.failed,
            dur_part,
            output_jsonl,
        )
        return stats
