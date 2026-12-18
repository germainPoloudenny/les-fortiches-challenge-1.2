"""Reproduce each blind stop from its own sensor stream and check archived predictions."""

import argparse
import json
from pathlib import Path
from scan_rows import simulate, TARGETS
from early_stop import decisions, summarize


def verify(job):
    import numpy as np
    from sicm import read_image
    from verify_rows import replay

    archive, folder, i, name, models = job
    gt = read_image(archive, name)
    actual = []
    for b, ids, mean, estimate in simulate(gt.shape, lambda rows: gt[rows], "adaptive"):
        with np.load(folder / f"{i}_adaptive_{b}.npz") as z:
            np.testing.assert_array_equal(z["rows"], ids)
            np.testing.assert_array_equal(z["mean"], mean)
            np.testing.assert_equal(z["proxy"].item(), estimate)
        mask = np.ones(len(gt), bool)
        mask[ids] = False
        mse = np.mean((gt[mask] - mean[mask]) ** 2)
        psnr = 10 * np.log10(float(np.ptp(gt)) ** 2 / mse)
        actual.append(
            dict(
                name=name,
                lines=b,
                measured=" ".join(map(str, ids)),
                proxy=estimate,
                PSNR=psnr,
            )
        )
    blind = []
    for key, model in models.items():
        for t in TARGETS:
            row = replay((archive, name, i, "adaptive", t, model, folder))
            blind.append(dict(rule=key, **row))
    return actual, blind


def pair(df):
    import numpy as np
    import pandas as pd

    results = []
    for target, g in df.groupby("target"):
        for field in ("lines", "achieved", "confirmed", "false_stop", "exhausted"):
            p = g.pivot(index="name", columns="rule", values=field).astype(float)
            if set(p) != {"reference", "reserved"} or p.isna().any().any():
                raise ValueError("unpaired arms")
            d = p.reserved - p.reference
            scale = max(1.0, p.abs().mean().max())
            np.testing.assert_allclose(
                d.mean(),
                p.reserved.mean() - p.reference.mean(),
                atol=32 * np.finfo(float).eps * scale,
                rtol=0,
            )
            results.append(
                dict(
                    target=target,
                    field=field,
                    images=len(p),
                    reference=p.reference.mean(),
                    reserved=p.reserved.mean(),
                    difference=d.mean(),
                    lower=int((d < 0).sum()),
                    equal=int((d == 0).sum()),
                    higher=int((d > 0).sum()),
                )
            )
    return pd.DataFrame(results)


def main():
    p = argparse.ArgumentParser()
    for arg in ("archive", "folder", "fit", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    import pandas as pd
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    from early_data import additional

    models = {
        k: json.loads((a.fit / (k + ".json")).read_text())
        for k in ("reference", "reserved")
    }
    names = additional(a.archive)
    scores = pd.read_csv(a.folder / "metrics.csv")
    if set(scores.name) != set(names) or set(scores.split) != {"extra"}:
        raise ValueError("unexpected test set")
    jobs = [(a.archive, a.folder, i, n, models) for i, n in enumerate(names)]
    with ProcessPoolExecutor(4) as pool:
        traces, blind = zip(*pool.map(verify, jobs))

    def index(groups, keys):
        return (
            pd.DataFrame([r for g in groups for r in g])
            .set_index(keys, verify_integrity=True)
            .sort_index()
        )

    keys = ["name", "lines"]
    actual = index(traces, keys)
    ref = scores.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(ref.index, actual.index)
    pd.testing.assert_series_equal(ref.measured, actual.measured)
    np.testing.assert_allclose(
        ref[["proxy", "PSNR"]], actual[["proxy", "PSNR"]], atol=1e-10, rtol=0
    )
    rows = decisions(scores, models)
    keys = ["name", "rule", "target"]
    replay = index(blind, keys)
    planned = rows.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(replay.index, planned.index)
    np.testing.assert_array_equal(replay.lines, planned.lines)
    np.testing.assert_allclose(replay.predicted, planned.predicted, atol=1e-10, rtol=0)
    pairs = pair(rows)
    a.output.mkdir(parents=True, exist_ok=False)
    replay.to_csv(a.output / "blind.csv")
    rows.to_csv(a.output / "decisions.csv", index=False)
    summarize(rows).to_csv(a.output / "summary.csv", index=False)
    pairs.to_csv(a.output / "paired.csv", index=False)


if __name__ == "__main__":
    main()
