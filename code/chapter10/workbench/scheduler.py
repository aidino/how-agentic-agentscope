"""Bộ lập lịch tác vụ đồng thời giới hạn số execution slot và cô lập lỗi."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable


async def run_concurrent_tasks(
    tasks: list[tuple[str, Callable[[], Awaitable[Any]]]],
    *,
    max_concurrency: int = 3,
) -> dict[str, Any]:
    """Chạy danh sách tác vụ bất đồng bộ với giới hạn `max_concurrency` và cô lập lỗi.

    Mỗi tác vụ trả về một bản ghi gồm `status` (`"ok"` | `"error"`), `result`, `error`,
    `queued_ms` (thời gian chờ slot) và `run_ms` (thời gian thực thi sau khi nhận slot).
    Lỗi ở một tác vụ không hủy các tác vụ còn lại.
    """
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency phải >= 1, nhận được {max_concurrency}.")

    seen_names: set[str] = set()
    for name, _ in tasks:
        if not name or not name.strip():
            raise ValueError("Tên tác vụ không được để trống.")
        if name in seen_names:
            raise ValueError(f"Tên tác vụ bị trùng lặp: {name!r}.")
        seen_names.add(name)

    if not tasks:
        return {}

    semaphore = asyncio.Semaphore(max_concurrency)
    batch_start = time.perf_counter()

    async def _run_one(
        name: str,
        fn: Callable[[], Awaitable[Any]],
    ) -> tuple[str, dict[str, Any]]:
        async with semaphore:
            run_start = time.perf_counter()
            queued_ms = (run_start - batch_start) * 1000.0
            try:
                result = await fn()
            except Exception as exc:
                run_ms = (time.perf_counter() - run_start) * 1000.0
                return name, {
                    "status": "error",
                    "result": None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "queued_ms": round(queued_ms, 2),
                    "run_ms": round(run_ms, 2),
                }
            run_ms = (time.perf_counter() - run_start) * 1000.0
            return name, {
                "status": "ok",
                "result": result,
                "error": None,
                "queued_ms": round(queued_ms, 2),
                "run_ms": round(run_ms, 2),
            }

    pairs = await asyncio.gather(*(_run_one(name, fn) for name, fn in tasks))
    return dict(pairs)
