"""Fit budget-specific offsets on the original calibration frames only."""

import argparse
import json
from pathlib import Path
from scan_rows import BUDGETS, TARGETS
from stop_rows import calibrate, validate

RULES = {
    "stage": (0.2, 0.0),
    "half": (0.2, 0.5),
    "reserved": (0.2, 1.0),
    "tenth": (0.1, 0.0),
    "tenth_half": (0.1, 0.5),
    "conservative": (0.2, 1.5),
}


def fit(cal):
    if set(cal.split) != {"calibration"}:
        raise ValueError("calibration data only")
    ref = calibrate(cal)
    a = cal[cal.policy == "adaptive"]
    errors = a.assign(error=a.PSNR - a.proxy).pivot(
        index="name", columns="lines", values="error"
    )
    if errors.isna().any().any() or list(errors.columns) != list(BUDGETS):
        raise ValueError("missing calibration stages")
    models = {"reference": ref}
    for key, (q, reserve) in RULES.items():
        delta = errors.quantile(q, interpolation="lower") - reserve
        corrections = {str(b): float(delta[b]) for b in BUDGETS}
        corrections[str(BUDGETS[0])] = ref["adaptive"][str(BUDGETS[0])]
        models[key] = {"regular": dict(ref["regular"]), "adaptive": corrections}
    return models


def decisions(df, models):
    import pandas as pd
    import numpy as np

    if (
        set(df.policy) != {"adaptive"}
        or not np.isfinite(df[["PSNR", "proxy"]]).all().all()
    ):
        raise ValueError("invalid adaptive traces")
    rows = []
    for name, g in df.groupby("name"):
        g = g.sort_values("lines")
        if tuple(g.lines) != BUDGETS:
            raise ValueError("missing or duplicate stages")
        for rule, model in models.items():
            estimates = g.proxy.to_numpy() + np.array(
                [model["adaptive"][str(b)] for b in BUDGETS]
            )
            if not np.isfinite(estimates).all():
                raise ValueError("nonfinite prediction")
            for t in TARGETS:
                hits = np.flatnonzero(estimates >= t)
                i = int(hits[0]) if hits.size else len(BUDGETS) - 1
                attained = bool(g.PSNR.iloc[i] >= t)
                declared = bool(hits.size)
                rows.append(
                    dict(
                        name=name,
                        rule=rule,
                        target=t,
                        lines=BUDGETS[i],
                        predicted=estimates[i],
                        PSNR=g.PSNR.iloc[i],
                        achieved=attained,
                        confirmed=declared and attained,
                        false_stop=declared and not attained,
                        exhausted=not declared,
                        reason="threshold" if declared else "budget_exhausted",
                    )
                )
    return pd.DataFrame(rows)


def summarize(rows):
    return (
        rows.groupby(["rule", "target"])
        .agg(
            images=("name", "size"),
            mean_lines=("lines", "mean"),
            achieved=("achieved", "sum"),
            confirmed=("confirmed", "sum"),
            false_stops=("false_stop", "sum"),
            exhausted=("exhausted", "sum"),
        )
        .reset_index()
    )


def develop(df, out):
    import pandas as pd

    validate(df)
    cal = df[df.split == "calibration"]
    models = fit(cal)
    dev = decisions(df[(df.split == "test") & (df.policy == "adaptive")], models)
    days = cal.name.str[7:17]
    cv = pd.concat(
        [
            decisions(
                cal[(days == d) & (cal.policy == "adaptive")], fit(cal[days != d])
            )
            for d in sorted(days.unique())
        ]
    )
    if set(cv.name) & set(dev.name):
        raise ValueError("overlap in calibration and development")
    out.mkdir(parents=True, exist_ok=False)
    for name, data in [("development", dev), ("cross_validation", cv)]:
        data.to_csv(out / (name + ".csv"), index=False)
        summarize(data).to_csv(out / (name + "_summary.csv"), index=False)
    for key in ("reference", "reserved"):
        (out / (key + ".json")).write_text(
            json.dumps(models[key], indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    import pandas as pd

    develop(pd.read_csv(a.metrics), a.output)
