"""Sensor-driven SICM interpolation with frame-local calibration and a causal pilot."""

from collections.abc import Callable, Iterable, Iterator
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scan_rows import initial, next_rows
from sicm import predict
from margin_policy import acquisitions
from smooth_recon import reconstruct_rows


def uncertainty(rows: np.ndarray, values: np.ndarray) -> np.ndarray:
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or len(rows) < 2
        or rows[0] != 0
        or rows[-1] != 199
        or (rows[1:] <= rows[:-1]).any()
        or values.shape != (len(rows), 300)
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid measurements")
    delta = np.diff(values.astype(float), axis=0)
    local = gaussian_filter1d(delta**2, 3, axis=1)
    scale = np.sqrt(local * 0.75 + local.mean(axis=1, keepdims=True) * 0.25 + 1.0)
    result = np.zeros((200, 300))
    for j, (a, b) in enumerate(zip(rows[:-1], rows[1:])):
        k = np.arange(1, b - a)[:, None]
        result[a + 1 : b] = scale[j] * np.sqrt(k * (b - a - k)) / (b - a)
    return result


def calibrate(first: np.ndarray) -> float:
    # Fit the 90% interval using only the fully measured initial frame.
    if first.shape != (200, 300) or not np.isfinite(first).all():
        raise ValueError("invalid initial frame")
    rows = initial(200)
    ratios = []
    for n in (26, 76, 126, 176):
        if n > len(rows):
            rows = np.sort(
                np.r_[rows, next_rows(rows, first[rows], n - len(rows), "adaptive")]
            )
        missing = np.ones(first.shape, bool)
        missing[rows] = False
        mean = reconstruct_rows(rows, first[rows])
        ratios.append(
            abs(first[missing] - mean[missing])
            / uncertainty(rows, first[rows])[missing]
        )
    factor = float(np.quantile(np.concatenate(ratios), 0.90) / 1.645)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("unidentifiable interval scale")
    return factor


def choose(std: np.ndarray) -> np.ndarray:
    if std.shape != (200, 300) or not np.isfinite(std).all() or (std < 0).any():
        raise ValueError("invalid uncertainty")
    rows = initial(200)
    # Move one interior anchor by at most two rows. Keep both image edges.
    score = np.mean(std**2, axis=1)
    choices = rows[1:-1, None] + np.array([-2, -1, 1, 2])
    gain = score[choices] - score[rows[1:-1, None]]
    j, k = np.unravel_index(gain.argmax(), gain.shape)
    if gain[j, k] > 0:
        rows[j + 1] = choices[j, k]
    return rows


WATCH_THRESHOLD = 1.5 * 65535 / 100


def watch_row(row: int, std: np.ndarray, n: int) -> bool:
    return (
        row >= 0
        and n not in (79, 176, 200)
        and np.sqrt(np.mean(std[row] ** 2)) >= WATCH_THRESHOLD
    )


def sequence(
    first: np.ndarray,
    readers: Iterable[Callable],
    model: dict[str, float],
    policy: str = "guided",
) -> Iterator[dict]:
    if policy not in ("auto", "guided", "watch"):
        raise ValueError("unknown policy")
    scale = calibrate(first)
    pending = initial(200)
    candidate = -1
    current = None

    def sensors():
        nonlocal current
        for read in readers:
            current = read
            yield read

    for result in acquisitions(
        first,
        sensors(),
        model,
        "auto",
        pilot=(lambda: pending) if policy == "guided" else None,
    ):
        np.testing.assert_array_equal(result["requests"][:26], pending)
        rows = result["rows"]
        std = scale * uncertainty(rows, result["mean"][rows])
        added = watch_row(candidate, std, len(rows))
        if added:
            ids = np.array([candidate])
            value = np.asarray(current(ids), dtype=float)
            if (
                value.shape != (1, 300)
                or not np.isfinite(value).all()
                or value.min() < 0
                or value.max() > 65535
            ):
                raise ValueError("invalid extra row")
            data = np.full((200, 300), np.nan)
            data[rows] = result["mean"][rows]
            data[ids] = value
            rows = np.sort(np.r_[rows, ids])
            mean, _ = predict(data, np.isnan(data), "linear")
            result.update(rows=rows, requests=np.r_[result["requests"], ids], mean=mean)
            std = scale * uncertainty(rows, mean[rows])
        # Final map: denoised lines + PCHIP. Stopping and line choices are unchanged.
        result["mean"] = reconstruct_rows(rows, result["mean"][rows])
        rms = np.sqrt(np.mean(std**2, axis=1))
        candidate = (
            int(rms.argmax())
            if policy == "watch" and rms.max() >= WATCH_THRESHOLD
            else -1
        )
        pending = choose(std) if policy == "guided" else initial(200)
        yield dict(
            result,
            next_candidate=candidate,
            added=int(added),
            std=std,
            next_plan=pending.copy(),
            scale=scale,
        )
