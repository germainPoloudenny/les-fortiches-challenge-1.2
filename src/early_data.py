"""Generate unused SICM traces with the existing adaptive planner and scorer."""

import argparse
from pathlib import Path
from scan_rows import simulate, partition, BUDGETS


def additional(archive):
    import hashlib
    from sicm import inventory, read_image

    names, initial = inventory(archive)
    prior = partition(archive)
    used = set(initial) | set(prior)

    def digest(n):
        return hashlib.sha256(read_image(archive, n)).digest()

    seen = {digest(n) for n in used}
    extra = []
    for n in names:
        if (
            n in used
            or not n.endswith(".png")
            or n[7:17] not in ("2020-06-04", "2020-06-05", "2020-06-09", "2020-06-10")
        ):
            continue
        key = digest(n)
        if key not in seen:
            extra.append(n)
            seen.add(key)
    if not extra:
        raise ValueError("no new images")
    return extra


def trace(job):
    import numpy as np
    from sicm import read_image
    from evaluate import compute_metrics

    archive, out, name, i = job
    gt = read_image(archive, name)
    results = []
    for count, rows, mean, estimate in simulate(
        gt.shape, lambda ids: gt[ids], "adaptive"
    ):
        path = out / f"{i}_adaptive_{count}.npz"
        np.savez(path, rows=rows, mean=mean, proxy=estimate)
        with np.load(path) as z:
            np.testing.assert_array_equal(rows, z["rows"])
            np.testing.assert_array_equal(mean, z["mean"])
            mask = np.ones_like(gt, bool)
            mask[rows] = False
            metrics = compute_metrics(gt, z["mean"], mask)
        results.append(
            dict(
                name=name,
                split="extra",
                policy="adaptive",
                lines=count,
                measured=" ".join(map(str, rows)),
                proxy=estimate,
                **metrics,
            )
        )
    if [r["lines"] for r in results] != list(BUDGETS):
        raise ValueError("missing stages")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor

    names = additional(a.archive)
    a.output.mkdir(parents=True, exist_ok=False)
    print(len(names), flush=True)
    with ProcessPoolExecutor(4) as pool:
        groups = pool.map(
            trace, [(a.archive, a.output, n, i) for i, n in enumerate(names)]
        )
        pd.DataFrame([row for group in groups for row in group]).to_csv(
            a.output / "metrics.csv", index=False
        )
