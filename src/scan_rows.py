"""Progressive row selection. No unmeasured intensity is passed to the planner."""

import argparse
from pathlib import Path

BUDGETS = (26, 51, 76, 101, 126, 151, 176)
POLICIES = ("regular", "adaptive")
TARGETS = (35, 40, 45)


def initial(height: int):
    import numpy as np

    if height <= max(BUDGETS):
        raise ValueError("image too short for row budgets")
    return np.linspace(0, height - 1, BUDGETS[0]).round().astype(int)


def gaps(rows, values):
    import numpy as np

    if (
        len(rows) != len(values)
        or values.ndim != 2
        or not np.isfinite(values).all()
        or rows[0] != 0
        or np.any(np.diff(rows) <= 0)
    ):
        raise ValueError("expected finite measurements with ordered unique rows")
    width = np.diff(rows)
    energy = np.mean(np.diff(values.astype(float), axis=0) ** 2, axis=1)
    return width, energy


def next_rows(rows, values, count: int, policy: str):
    """Split intervals without using the values of any requested rows."""
    import numpy as np
    import heapq

    if policy not in POLICIES or not 1 <= count <= rows[-1] + 1 - len(rows):
        raise ValueError("invalid policy or line budget")
    width, energy = gaps(rows, values)
    queue = []

    def add(a, b, variance):
        d = b - a
        if d > 1:
            priority = d if policy == "regular" else d * d * variance
            # Deterministic dispersed ties on the uniform grid.
            heapq.heappush(
                queue, (-priority, -d, (a * 0.61803398875) % 1, a, b, variance)
            )

    for a, b, v in zip(rows[:-1], rows[1:], energy / width):
        add(int(a), int(b), float(v))
    result = []
    for _ in range(count):
        _, _, _, a, b, v = heapq.heappop(queue)
        mid = (a + b) // 2
        result.append(mid)
        add(a, mid, v)
        add(mid, b, v)
    return np.array(sorted(result), int)


def proxy(rows, values):
    """Integrated linear interpolation variance for a random walk between observations."""
    import numpy as np

    d, energy = gaps(rows, values)
    span = float(np.ptp(values.astype(float)))
    if span <= 0 or (d - 1).sum() == 0:
        raise ValueError("unidentifiable contrast or no missing pixels")
    mse = np.sum(energy / d * (d**2 - 1) / 6) / (d - 1).sum()
    if mse <= 0:
        raise ValueError("no measurable variation across unscanned gaps")
    return float(10 * np.log10(span**2 / mse))


def simulate(shape, read, policy: str, offsets=None, target=None):
    import numpy as np
    from sicm import predict

    if policy not in POLICIES or (target is not None and offsets is None):
        raise ValueError("missing policy or calibration")
    rows = initial(shape[0])
    data = np.full(shape, np.nan)
    pending = rows
    for i, budget in enumerate(BUDGETS):
        block = np.asarray(read(pending), float)
        if block.shape != (len(pending), shape[1]) or not np.isfinite(block).all():
            raise ValueError("invalid acquired block")
        data[pending] = block
        rows = np.flatnonzero(np.isfinite(data[:, 0]))
        if len(rows) != budget:
            raise RuntimeError("incorrect cumulative row count")
        missing = np.isnan(data)
        mean, _ = predict(data, missing, "linear")
        estimate = proxy(rows, data[rows])
        if offsets is not None:
            estimate += offsets[policy][str(budget)]
        if not np.isfinite(estimate):
            raise ValueError("invalid PSNR estimate")
        yield budget, rows, mean, estimate
        if target is not None and estimate >= target:
            return
        if i + 1 < len(BUDGETS):
            pending = next_rows(rows, data[rows], BUDGETS[i + 1] - budget, policy)


def partition(archive):
    import hashlib
    from sicm import read_image, inventory
    from extend_sicm import extension

    names, pilot = inventory(archive)
    excluded = (
        set(pilot) | set(extension(archive)) | set(extension(archive, fresh=True))
    )
    for day, first in [(11, 229), (16, 21), (17, 74)]:
        excluded.update(
            n
            for n in names
            if n.startswith(f"Images/2020-06-{day}_")
            and n.endswith(".png")
            and first <= int(n.split("__")[1][:4]) < first + 4
        )

    def digest(n):
        return hashlib.sha256(read_image(archive, n)).hexdigest()

    seen = {digest(n) for n in excluded}
    selected = {n: "calibration" for n, s in pilot.items() if s == "calibration"}
    for n in names:
        if (
            n in excluded
            or not n.endswith(".png")
            or n[7:17] not in ("2020-06-11", "2020-06-16")
        ):
            continue
        key = digest(n)
        if key not in seen:
            selected[n] = "test"
            seen.add(key)
    if len(selected) <= 16:
        raise ValueError("no independent test images")
    return selected


def acquire(job):
    import numpy as np
    from sicm import read_image

    archive, out, name, split, i = job
    gt = read_image(archive, name)
    for policy in POLICIES:
        for budget, rows, mean, estimate in simulate(
            gt.shape, lambda ids: gt[ids], policy
        ):
            np.savez(
                out / f"{i}_{policy}_{budget}.npz", rows=rows, mean=mean, proxy=estimate
            )
    return dict(name=name, split=split, id=i)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd

    selected = partition(args.archive)
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [
        (args.archive, args.output, n, s, i)
        for i, (n, s) in enumerate(selected.items())
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        result = list(pool.map(acquire, jobs))
    pd.DataFrame(result).to_csv(args.output / "images.csv", index=False)


if __name__ == "__main__":
    main()
