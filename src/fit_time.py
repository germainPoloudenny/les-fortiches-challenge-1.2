import argparse
from pathlib import Path
import json


def trace(job):
    from time_plan import State, STEPS, acquire
    import numpy as np
    from sicm import read_image

    archive, names, arm = job
    prev = read_image(archive, names[0]).astype(float)
    state = State(prev, np.zeros(200), np.zeros(200))
    records = []
    for name in names[1:]:
        gt = read_image(archive, name).astype(float)
        chosen, history = acquire(
            lambda ids: gt[ids], state, arm, {str(b): -1.5 for b in STEPS}, True
        )
        state = chosen[3]
        for rows, raw in history:
            missing = np.setdiff1d(np.arange(200), rows)
            j = np.searchsorted(rows, missing)
            lo, hi = rows[j - 1], rows[j]
            pred = gt[lo] + ((missing - lo) / (hi - lo))[:, None] * (gt[hi] - gt[lo])
            psnr = 10 * np.log10(np.ptp(gt) ** 2 / np.mean((pred - gt[missing]) ** 2))
            records.append(
                dict(
                    name=name,
                    arm=arm,
                    lines=len(rows),
                    proxy=raw,
                    PSNR=psnr,
                    error=psnr - raw,
                    restart=chosen[4],
                )
            )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from time_plan import timestamps

    groups = timestamps(a.archive)
    jobs = [
        (a.archive, g, arm)
        for day, g in groups.items()
        if day < "2020-06-11"
        for arm in ("current", "temporal", "weighted")
    ]
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([r for batch in pool.map(trace, jobs) for r in batch])
    a.out.mkdir(parents=True, exist_ok=False)
    df.to_csv(a.out / "training.csv", index=False)
    print(
        df.groupby(["arm", "lines"])
        .error.quantile([0.025, 0.05, 0.1, 0.5])
        .unstack()
        .round(2)
    )
    import numpy as np

    if not np.isfinite(df.error).all() or df.duplicated(["name", "lines", "arm"]).any():
        raise ValueError("invalid calibration traces")
    offsets = {
        str(b): float(v) for b, v in df.groupby("lines").error.quantile(0.05).items()
    }
    (a.out / "time.json").write_text(
        json.dumps(offsets, indent=2, allow_nan=False) + "\n"
    )
