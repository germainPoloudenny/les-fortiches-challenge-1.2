"""Independent blind replay on every test image and at every threshold."""

import argparse
from pathlib import Path
import json
from scan_rows import simulate, POLICIES, TARGETS, partition


def replay(job):
    import numpy as np
    from sicm import read_image

    archive, name, i, policy, target, model, folder = job
    gt = read_image(archive, name)
    requests = []

    def read(ids):
        requests.extend(ids)
        return gt[ids]

    for budget, rows, mean, predicted in simulate(
        gt.shape, read, policy, model, target
    ):
        with np.load(folder / f"{i}_{policy}_{budget}.npz") as z:
            np.testing.assert_array_equal(rows, z["rows"])
            np.testing.assert_array_equal(mean, z["mean"])
    if len(set(requests)) != budget or len(requests) != budget:
        raise ValueError("incorrect billed lines")
    return dict(
        name=name, policy=policy, target=target, lines=budget, predicted=predicted
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("archive", "pred", "scores", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    import pandas as pd
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor

    model = json.loads((a.scores / "stop.json").read_text())
    jobs = [
        (a.archive, n, i, arm, t, model, a.pred)
        for i, (n, s) in enumerate(partition(a.archive).items())
        if s == "test"
        for arm in POLICIES
        for t in TARGETS
    ]
    with ProcessPoolExecutor(4) as pool:
        results = pd.DataFrame(pool.map(replay, jobs))
    keys = ["name", "policy", "target"]
    ref = (
        pd.read_csv(a.scores / "stops.csv")
        .set_index(keys, verify_integrity=True)
        .sort_index()
    )
    new = results.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(ref.index, new.index)
    np.testing.assert_array_equal(ref.lines, new.lines)
    np.testing.assert_allclose(ref.predicted, new.predicted, atol=1e-10, rtol=0)
    results.to_csv(a.output, mode="x", index=False)
