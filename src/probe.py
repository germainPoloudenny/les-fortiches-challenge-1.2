from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass
class Scan:
    rows: np.ndarray
    values: np.ndarray
    extra: np.ndarray
    alerts: list[tuple[int, int]]


def inspect_gaps(
    rows: np.ndarray, values: np.ndarray, read: Callable, policy: str, limit: int = 176
) -> Scan:
    if policy == "guard":
        if len(rows) < 80:
            limit = min(limit, 79)
        policy = "extreme"
    if policy not in ("thirds", "middle", "extreme") or not 1 <= limit <= 200:
        raise ValueError("invalid probe configuration")
    if (
        rows.ndim != 1
        or len(rows) < 2
        or rows.dtype.kind not in "iu"
        or rows[0] != 0
        or rows[-1] != 199
        or np.any(rows[1:] <= rows[:-1])
    ):
        raise ValueError("invalid row indices")
    data = np.full((200, 300), np.nan)

    def store(ids, block):
        if (
            block.shape != (len(ids), 300)
            or not np.isfinite(block).all()
            or block.min() < 0
            or block.max() > 65535
            or np.isfinite(data[ids]).any()
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("invalid measurements")
        data[ids] = block

    store(rows, values)
    extra = []
    alerts = []

    def measure(ids):
        batch = np.asarray(ids, dtype=int)
        store(batch, np.asarray(read(batch), float))
        extra.extend(ids)

    low, high = float(values.min()), float(values.max())
    # Assumes full-range PNG exports. Only the measured extremes are inspected.
    if high - low < 0.999 * 65535:

        def priority(pair):
            a, b = pair
            edges = data[[a, b]]
            distance = edges.min() if low >= 65535 - high else 65535 - edges.max()
            return (distance, a - b, a) if policy == "extreme" else (a - b, distance, a)

        gaps = sorted(
            [
                (int(a), int(b))
                for a, b in zip(rows, rows[1:])
                if b - a >= (4 if policy == "extreme" else 6)
            ],
            key=priority,
        )
        plans = []
        remaining = limit - len(rows)
        for a, b in gaps[: 2 if policy == "extreme" else 3]:
            # Reserve enough budget to finish the interval if a probe fails.
            if b - a - 1 > remaining:
                continue
            remaining -= b - a - 1
            step = round((b - a) / 3)
            ids = [a + step, b - step] if policy != "middle" else [(a + b) // 2]
            plans.append((a, b, ids))
        if plans:
            measure([i for _, _, ids in plans for i in ids])
        for a, b, ids in plans:
            w = (np.array(ids) - a)[:, None] / (b - a)
            expected = data[a] + w * (data[b] - data[a])
            rms = np.sqrt(np.mean((data[ids] - expected) ** 2, axis=1))
            if rms.max() > 0.03 * 65535:
                alerts.append((a, b))
                measure([i for i in range(a + 1, b) if i not in ids])
    final = np.flatnonzero(np.isfinite(data[:, 0]))
    return Scan(final, data[final], np.asarray(extra, int), alerts)
