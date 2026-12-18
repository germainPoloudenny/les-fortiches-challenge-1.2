"""Fit blind stopping thresholds and audit the paired acquisition curves."""

import argparse
import json
from pathlib import Path
from scan_rows import POLICIES, BUDGETS, TARGETS


def validate(df):
    import numpy as np

    if (
        set(df.split) != {"calibration", "test"}
        or df.groupby("name").split.nunique().max() != 1
    ):
        raise ValueError("invalid or overlapping splits")
    expected = {(p, b) for p in POLICIES for b in BUDGETS}
    for _, g in df.groupby("name"):
        if len(g) != len(expected) or set(zip(g.policy, g.lines)) != expected:
            raise ValueError("missing or duplicate stages")
    if not np.isfinite(df[["PSNR", "proxy", "SSIM", "full_PSNR"]]).all().all():
        raise ValueError("invalid score")


def calibrate(cal):
    if set(cal.split) != {"calibration"}:
        raise ValueError("expected calibration only")
    model = {}
    for policy in POLICIES:
        arm = cal[cal.policy == policy]
        diff = arm.pivot(index="name", columns="lines", values="PSNR") - arm.pivot(
            index="name", columns="lines", values="proxy"
        )
        center = diff.median()
        margin = (diff - center).min(axis=1).quantile(0.2, interpolation="lower")
        model[policy] = {str(b): float(center[b] + margin) for b in BUDGETS}
    return model


def stop(group, target):
    group = group.sort_values("lines")
    eligible = group[group.predicted >= target]
    row = eligible.iloc[0] if len(eligible) else group.iloc[-1]
    declared = bool(len(eligible))
    achieved = bool(row.PSNR >= target)
    feasible = group[group.PSNR >= target]
    return dict(
        lines=int(row.lines),
        declared=declared,
        achieved=achieved,
        confirmed=declared and achieved,
        false_stop=declared and not achieved,
        reason="threshold" if declared else "budget_exhausted",
        predicted=row.predicted,
        PSNR=row.PSNR,
        SSIM=row.SSIM,
        first_possible=int(feasible.lines.iloc[0]) if len(feasible) else None,
        retrospective_reason="eligible" if len(feasible) else "no_stage_met_target",
    )


def paired(data, group, fields):
    import numpy as np
    import pandas as pd

    results = []
    for level, g in data.groupby(group):
        pair = g.pivot(index="name", columns="policy", values=fields)
        if pair.isna().any().any():
            raise ValueError("unpaired measurements")
        for field in fields:
            a = pair[field]["adaptive"].astype(float)
            b = pair[field]["regular"].astype(float)
            delta = (a - b).mean()
            scale = max(abs(a).mean(), abs(b).mean(), 1.0)
            np.testing.assert_allclose(
                delta,
                a.mean() - b.mean(),
                atol=32 * np.finfo(float).eps * scale,
                rtol=0,
            )
            results.append(
                {
                    group: level,
                    "metric": field,
                    "pairs": len(a),
                    "regular": b.mean(),
                    "adaptive": a.mean(),
                    "adaptive_minus_regular": delta,
                }
            )
    return pd.DataFrame(results)


def audit(df, out):
    import pandas as pd

    validate(df)
    model = calibrate(df[df.split == "calibration"])
    test = df[df.split == "test"].copy()
    test["predicted"] = [
        r.proxy + model[r.policy][str(r.lines)] for r in test.itertuples()
    ]
    reports = []
    for (name, policy), group in test.groupby(["name", "policy"]):
        for target in TARGETS:
            reports.append(
                dict(name=name, policy=policy, target=target, **stop(group, target))
            )
    stops = pd.DataFrame(reports)
    stops["first_possible"] = stops.first_possible.astype("Int64")
    stops["saved_vs_full"] = 200 - stops.lines
    stops["exhausted"] = ~stops.declared
    rows = []
    for (target, policy), g in stops.groupby(["target", "policy"]):
        ok = g[g.confirmed]
        rows.append(
            dict(
                target=target,
                policy=policy,
                images=len(g),
                confirmed=len(ok),
                false_stops=int(g.false_stop.sum()),
                exhausted=int(g.exhausted.sum()),
                actual_hits=int(g.achieved.sum()),
                mean_lines=g.lines.mean(),
                mean_lines_confirmed=ok.lines.mean(),
                possible=int(g.first_possible.count()),
                mean_first_possible=g.first_possible.mean(),
            )
        )
    out.mkdir(parents=True, exist_ok=False)
    (out / "stop.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
    paired(test, "lines", ["PSNR", "SSIM", "full_PSNR", "MSE"]).to_csv(
        out / "budgets.csv", index=False
    )
    paired(
        stops, "target", ["lines", "confirmed", "false_stop", "exhausted", "achieved"]
    ).to_csv(out / "paired.csv", index=False)
    stops.to_csv(out / "stops.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    both = (
        stops[stops.confirmed].groupby(["target", "name"]).filter(lambda g: len(g) == 2)
    )
    if not both.empty:
        paired(both, "target", ["lines"]).to_csv(
            out / "both_confirmed.csv", index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("metrics", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    import pandas as pd

    audit(pd.read_csv(a.metrics), a.output)
