"""Re-read each acquisition, verify the adaptive decisions and score missing pixels."""

import argparse
from pathlib import Path
from scan_rows import POLICIES, BUDGETS, partition, simulate


def measure(job):
    import numpy as np
    from sicm import read_image
    from evaluate import compute_metrics

    archive, folder, name, split, i = job
    gt = read_image(archive, name)
    results = []
    for policy in POLICIES:
        trace = simulate(gt.shape, lambda ids: gt[ids], policy)
        for budget, rows, mean, estimate in trace:
            with np.load(folder / f"{i}_{policy}_{budget}.npz") as z:
                np.testing.assert_array_equal(rows, z["rows"])
                np.testing.assert_array_equal(mean, z["mean"])
                np.testing.assert_equal(estimate, z["proxy"].item())
                mean = z["mean"]
            m = np.ones_like(gt, bool)
            m[rows] = False
            if len(rows) != len(set(rows)) or not np.array_equal(gt[rows], mean[rows]):
                raise ValueError("incorrect measurement trace")
            if budget == BUDGETS[0]:
                if policy == POLICIES[0]:
                    initial = mean
                else:
                    np.testing.assert_array_equal(mean, initial)
            metrics = compute_metrics(gt, mean, m)
            if not np.isfinite(metrics["PSNR"]):
                raise ValueError("invalid PSNR")
            results.append(
                dict(
                    name=name,
                    split=split,
                    policy=policy,
                    lines=budget,
                    measured=" ".join(map(str, rows)),
                    proxy=estimate,
                    **metrics,
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd

    selected = partition(args.archive)
    manifest = pd.read_csv(args.folder / "images.csv")
    if manifest.to_dict("records") != [
        dict(id=i, name=n, split=s) for i, (n, s) in enumerate(selected.items())
    ]:
        raise ValueError("unexpected manifest")
    jobs = [
        (args.archive, args.folder, n, s, i)
        for i, (n, s) in enumerate(selected.items())
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for group in pool.map(measure, jobs) for row in group]
    pd.DataFrame(rows).to_csv(args.output, mode="x", index=False)


if __name__ == "__main__":
    main()
