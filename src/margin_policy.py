from collections.abc import Callable, Iterable, Iterator
import numpy as np
from probe import inspect_gaps, Scan
from scan_rows import next_rows
from sicm import predict
from run_time import stream
from time_plan import first_frame_adjustment, TARGET

POLICIES = ("fixed", "ramp", "fixed_margin", "auto_margin", "auto")


def select(offsets: dict[int, float]) -> str:
    values = np.asarray([offsets[n] for n in (46, 56, 66)])
    if not np.isfinite(values).all():
        raise ValueError("invalid calibration")
    return "start_grid_ramp" if np.median(values) >= 2.0 else "start_grid"


def finish(
    rows: np.ndarray, values: np.ndarray, read: Callable, estimate: float, reserve: bool
) -> Scan:
    if not np.isfinite(estimate):
        raise ValueError("invalid estimate")
    scan = inspect_gaps(rows, values, read, "guard")
    if not reserve or estimate >= TARGET + 0.5:
        return scan
    ceiling = 79 if len(rows) < 80 else 176
    # Charge existing local checks against the extra allowance.
    count = min(
        ceiling - len(scan.rows), (3 if len(rows) < 80 else 5) - len(scan.extra)
    )
    if count <= 0:
        return scan
    ids = next_rows(scan.rows, scan.values, count, "adaptive")
    block = np.asarray(read(ids), float)
    if (
        block.shape != (len(ids), 300)
        or not np.isfinite(block).all()
        or block.min() < 0
        or block.max() > 65535
    ):
        raise ValueError("invalid margin measurements")
    all_rows = np.r_[scan.rows, ids]
    order = np.argsort(all_rows)
    return Scan(
        all_rows[order],
        np.vstack([scan.values, block])[order],
        np.r_[scan.extra, ids],
        scan.alerts,
    )


def acquisitions(
    first: np.ndarray, readers: Iterable[Callable], model: dict[str, float], policy: str, *, pilot: Callable | None = None
) -> Iterator[dict]:
    if policy not in POLICIES:
        raise ValueError("invalid policy")
    if policy.startswith("auto"):
        arm = select(first_frame_adjustment(first, model, 1.0))
    else:
        arm = "start_grid_ramp" if policy == "ramp" else "start_grid"
    reserve = policy.endswith("_margin") or (policy == "auto" and arm == "start_grid")

    # Baseline state stays separate from the extra reads on each frame.
    def sensors():
        nonlocal current
        for reader in readers:
            current = reader
            yield reader

    current = None
    for r in stream(first, sensors(), arm, model, pilot=pilot):
        rows = r["rows"]
        result = dict(
            arm=arm,
            status=r["status"],
            baseline=len(rows),
            rows=rows,
            requests=r["requests"],
            mean=r["mean"],
            estimate=r.get("estimate"),
            alerts=0,
        )
        if r["status"] == "partial":
            scan = finish(rows, r["mean"][rows], current, r["estimate"], reserve)
            if len(scan.extra):
                data = np.full((200, 300), np.nan)
                data[scan.rows] = scan.values
                mean, _ = predict(data, np.isnan(data), "linear")
                result.update(
                    rows=scan.rows,
                    requests=np.r_[r["requests"], scan.extra],
                    mean=mean,
                    alerts=len(scan.alerts),
                )
        yield result
