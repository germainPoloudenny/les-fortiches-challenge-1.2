"""Causal progressive row acquisition for 200 x 300 SICM streams."""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scan_rows import next_rows, proxy, simulate
from sicm import predict

STEPS = tuple(range(26, 177, 10))
TARGET = 40.0
GAINS = {
    "start_grid": 0.6,
    "start_weighted": 0.6,
    "start_grid80": 0.8,
    "start_weighted80": 0.8,
    "start_grid100": 1.0,
    "start_weighted100": 1.0,
}
RAMP = ("start_grid_ramp", "start_weighted_ramp")
ARMS = ("single", "current", "temporal", "weighted", *GAINS, *RAMP)


def adjustment_gain(arm: str, budget: int) -> float:
    if budget not in STEPS:
        raise ValueError("invalid row budget")
    if arm in RAMP:
        return 0.6 if budget <= 46 else 0.8 if budget <= 66 else 1.0
    return GAINS[arm]


@dataclass(frozen=True)
class State:
    mean: np.ndarray
    uncertainty: np.ndarray
    change: np.ndarray


def rms(x):
    return np.sqrt(np.mean(np.square(x.astype(float)), axis=1))


def corr(a, b):
    x = a.astype(float) - a.mean()
    y = b.astype(float) - b.mean()
    z = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if z == 0:
        raise ValueError("constant frame or measurement")
    return float(np.sum(x * y) / z)


def risk(state: State):
    detail = np.zeros(200)
    detail[1:-1] = rms(np.diff(state.mean.astype(float), 2, axis=0)) / 2
    return gaussian_filter1d(
        np.hypot(detail, np.hypot(state.uncertainty, state.change * 0.25)), 2.0
    )


def plan(state: State | None, arm="temporal"):
    if state is None:
        return np.arange(200)
    if arm.startswith("start_grid"):
        return np.linspace(0, 199, 26).round().astype(int)
    importance = risk(state)
    if arm == "weighted" or arm.startswith("start_weighted"):
        gradient = rms(np.diff(state.mean.astype(float), axis=0))
        density = np.sqrt(1.0 + gradient + importance[1:])
        density = density / np.mean(density) + 0.35
        mass = np.r_[0, np.cumsum(density)]
        ids = np.round(
            np.interp(np.linspace(0, mass[-1], 26), mass, np.arange(200))
        ).astype(int)
        for k in range(1, 26):
            ids[k] = min(max(ids[k], ids[k - 1] + 1), 174 + k)
        return ids
    anchors = np.linspace(0, 199, 18).round().astype(int)
    # Distribute eight additional rows over previous high-risk regions.
    ids = list(anchors)
    for _ in range(8):
        distance = np.min(np.abs(np.arange(200)[:, None] - np.array(ids)), axis=1)
        priority = (importance + 1.0) * np.sqrt(distance)
        ids.append(int(np.argmax(priority)))
    return np.sort(ids)


def update(rows, mean, prev, restart):
    # Bridge variance between two measured boundaries, in original intensity units.
    uncertainty = np.zeros(200)
    left, right = rows[:-1], rows[1:]
    slopes = rms(mean[right] - mean[left]) / (right - left)
    idx = np.arange(199)
    j = np.searchsorted(right, idx, side="right")
    uncertainty[:-1] = slopes[j] * np.sqrt((idx - left[j]) * (right[j] - idx))
    change = np.zeros(200) if restart or prev is None else rms(mean - prev.mean)
    return State(mean.copy(), uncertainty, change)


def acquire(read, state, arm, corrections, details=False, adjustment=None, *, first_rows=None):
    if arm not in ARMS:
        raise ValueError("unknown acquisition arm")
    if arm == "single":
        for budget, rows, mean, estimate in simulate(
            (200, 300), read, "adaptive", corrections, TARGET
        ):
            pass
        return rows, mean, estimate, None, False, None
    if state is None:
        raise ValueError("missing initialization")
    pending = (
        plan(state, arm)
        if arm != "current"
        else np.linspace(0, 199, 26).round().astype(int)
    )
    if first_rows is not None:
        pending = np.asarray(first_rows)
        if (pending.shape != (26,) or pending.dtype.kind not in 'iu'
            or pending[0]!=0 or pending[-1]!=199 or (pending[1:]<=pending[:-1]).any()):
            raise ValueError('invalid initial plan')
        pending = pending.copy()
    data = np.full((200, 300), np.nan)
    history = []
    chosen = None
    for i, budget in enumerate(STEPS):
        block = np.asarray(read(pending), float)
        if block.shape != (len(pending), 300) or not np.isfinite(block).all():
            raise ValueError("invalid sensor block")
        data[pending] = block
        rows = np.flatnonzero(np.isfinite(data[:, 0]))
        if len(rows) != budget:
            raise ValueError("duplicate or unbilled measurement")
        if i == 0:
            similarity = corr(block, state.mean[rows]) if arm != "current" else None
            restart = arm != "current" and similarity < 0.8
        raw = proxy(rows, data[rows])
        estimate = raw + corrections[str(budget)]
        if adjustment is not None and not restart:
            estimate += adjustment[budget]
        if not np.isfinite(estimate):
            raise ValueError("invalid predicted quality")
        if details:
            history.append((rows.copy(), raw))
        if chosen is None and (
            (estimate >= TARGET and (not restart or budget >= 76))
            or budget == STEPS[-1]
        ):
            mean, _ = predict(data, np.isnan(data), "linear")
            chosen = (
                rows,
                mean,
                estimate,
                update(rows, mean, state, restart),
                restart,
                similarity,
            )
            if not details:
                return chosen
        if budget != STEPS[-1]:
            pending = next_rows(rows, data[rows], STEPS[i + 1] - budget, "adaptive")
    return chosen, history


def timestamps(archive):
    from datetime import datetime
    from sicm import inventory

    names, _ = inventory(archive)
    groups = {}
    for n in names:
        if n.endswith(".png"):
            groups.setdefault(n[7:17], []).append(n)
    for names in groups.values():
        for a, b in zip(names, names[1:]):
            frames = int(b[28:32]) - int(a[28:32])
            dt = (
                datetime.strptime(b[7:26], "%Y-%m-%d_%H-%M-%S")
                - datetime.strptime(a[7:26], "%Y-%m-%d_%H-%M-%S")
            ).total_seconds()
            if frames < 1 or abs(dt - 500 * frames) > 1:
                raise ValueError(f"inconsistent sequence {a} -> {b}")
    return groups


def first_frame_adjustment(first, corrections, gain):
    """Estimate a bounded correction on a complete frame already acquired."""
    state = State(first.astype(float), np.zeros(200), np.zeros(200))
    _, history = acquire(
        lambda ids: first[ids], state, "current", corrections, details=True
    )
    offsets = {}
    for rows, raw in history:
        missing = np.ones(first.shape, bool)
        missing[rows] = False
        mean, _ = predict(np.where(missing, np.nan, first), missing, "linear")
        mse = np.mean((first[missing] - mean[missing]) ** 2)
        if not np.isfinite(mse) or mse <= 0:
            raise ValueError("unidentifiable first frame error")
        observed = 10 * np.log10(float(np.ptp(first)) ** 2 / mse)
        delta = observed - raw - corrections[str(len(rows))]
        offsets[len(rows)] = float(gain * np.clip(delta, -2.5, 2.5))
    return offsets
