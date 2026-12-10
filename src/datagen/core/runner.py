from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable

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
                continue
    return existing


@dataclass
class RunStats:
    total_requested: int = 0
    skipped_existing: int = 0
    succeeded: int = 0
    filtered: int = 0
    failed: int = 0
    elapsed_s: float = 0.0


class AsyncBatchRunner:
    """Lightweight concurrent async runner with append-only JSONL persistence & resume."""

    def __init__(self, concurrency: int = 16) -> None:
        self.concurrency = max(1, concurrency)

    async def run(
        self,
        items: Iterable[tuple[str, Any]],
        worker_fn: Callable[[str, Any], Awaitable[dict[str, Any] | None]],
        output_jsonl: Path,
        resume: bool = True,
        id_field: str = "sample_id",
    ) -> RunStats:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        existing_ids = load_existing_ids(output_jsonl, id_field=id_field) if resume else set()

        item_list = list(items)
        stats = RunStats(total_requested=len(item_list))
        pending = []
        for item_id, payload in item_list:
            if item_id in existing_ids:
                stats.skipped_existing += 1
            else:
                pending.append((item_id, payload))

        if not pending:
            logger.info("All %d items already exist in %s.", stats.total_requested, output_jsonl)
            return stats

        sem = asyncio.Semaphore(self.concurrency)
        write_lock = asyncio.Lock()
        t0 = time.perf_counter()

        mode = "a" if resume else "w"
        with output_jsonl.open(mode, encoding="utf-8") as fp:

            async def _run_one(item_id: str, payload: Any) -> None:
                async with sem:
                    try:
                        result = await worker_fn(item_id, payload)
                    except Exception as exc:
                        stats.failed += 1
                        logger.warning("Item %s failed: %s", item_id, exc)
                        return

                    if result is None:
                        stats.filtered += 1
                        return

                    line = json.dumps(result, ensure_ascii=False)
                    async with write_lock:
                        fp.write(line + "\n")
                        fp.flush()
                    stats.succeeded += 1

            await asyncio.gather(*[_run_one(item_id, payload) for item_id, payload in pending])

        stats.elapsed_s = round(time.perf_counter() - t0, 3)
        logger.info(
            "Batch finished in %.2fs: ok=%d filtered=%d failed=%d skipped=%d -> %s",
            stats.elapsed_s,
            stats.succeeded,
            stats.filtered,
            stats.failed,
            stats.skipped_existing,
            output_jsonl,
        )
        return stats
