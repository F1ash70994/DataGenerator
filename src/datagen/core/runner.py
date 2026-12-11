from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Optional

logger = logging.getLogger(__name__)


def load_existing_ids(jsonl_path: Path, id_field: str = "sample_id") -> set[str]:
    """Read already-completed sample IDs from a JSONL file for crash-safe resume."""
    existing: set[str] = set()
    if not jsonl_path.exists():
        return existing
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if id_field in obj:
                    existing.add(str(obj[id_field]))
            except json.JSONDecodeError:
                # Safely ignore any incomplete trailing line from an abrupt power-off
                continue
    return existing


@dataclass
class RunStats:
    total_requested: int = 0
    skipped_existing: int = 0
    succeeded: int = 0
    filtered: int = 0
    failed: int = 0
    interrupted: bool = False
    elapsed_s: float = 0.0


class AsyncBatchRunner:
    """Queue-backed concurrent async runner with atomic JSONL append, progress logging, and Ctrl+C resume."""

    def __init__(self, concurrency: int = 16, log_every: int = 20) -> None:
        self.concurrency = max(1, concurrency)
        self.log_every = max(1, log_every)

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
        existing_ids = load_existing_ids(output_jsonl, id_field=id_field) if resume else set()

        item_list = list(items)
        stats = RunStats(total_requested=len(item_list))
        pending: list[tuple[str, Any]] = []
        for item_id, payload in item_list:
            if item_id in existing_ids:
                stats.skipped_existing += 1
            else:
                pending.append((item_id, payload))

        if not pending:
            logger.info("All %d items already exist in %s.", stats.total_requested, output_jsonl)
            return stats

        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        for pair in pending:
            queue.put_nowait(pair)

        write_lock = asyncio.Lock()
        t0 = time.perf_counter()
        total_pending = len(pending)
        processed = 0

        mode = "a" if resume else "w"
        with output_jsonl.open(mode, encoding="utf-8") as fp:

            async def _worker() -> None:
                nonlocal processed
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
                            line = json.dumps(result, ensure_ascii=False)
                            async with write_lock:
                                fp.write(line + "\n")
                                fp.flush()
                            stats.succeeded += 1

                        if processed % self.log_every == 0 or processed == total_pending:
                            dt = max(0.01, time.perf_counter() - t0)
                            rate = processed / dt * 60.0
                            logger.info(
                                "Progress %d/%d (skipped=%d, ok=%d, filtered=%d, failed=%d, %.1f samples/min)",
                                processed,
                                total_pending,
                                stats.skipped_existing,
                                stats.succeeded,
                                stats.filtered,
                                stats.failed,
                                rate,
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
        logger.info(
            "Batch %s in %.2fs: ok=%d filtered=%d failed=%d skipped=%d -> %s",
            "interrupted" if stats.interrupted else "finished",
            stats.elapsed_s,
            stats.succeeded,
            stats.filtered,
            stats.failed,
            stats.skipped_existing,
            output_jsonl,
        )
        return stats
