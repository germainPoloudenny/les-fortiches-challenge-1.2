import argparse
import json
from pathlib import Path


def audit(job):
    from time_plan import corr, TARGET
    from run_time import stream
    from sicm import read_image, predict
    from evaluate import compute_metrics
    import numpy as np

    folder, archive, day, names, arm, model = job
    frames = [read_image(archive, n) for n in names]

    def sensor(t):
        with np.load(folder / f"{day}_{arm}_{t}.npz") as z:
            seen = np.full((200, 300), np.nan)
            seen[z["rows"]] = frames[t][z["rows"]]
        return lambda ids: seen[ids]

    replay = stream(frames[0], (sensor(t) for t in range(1, len(frames))), arm, model)
    results = [dict(day=day, name=names[0], arm=arm, status="initial", lines=200)]
    previous = None
    for t, record in enumerate(replay, 1):
        with np.load(folder / f"{day}_{arm}_{t}.npz") as z:
            if set(z.files) != set(record):
                raise ValueError("archive field mismatch")
            for key, v in record.items():
                np.testing.assert_array_equal(z[key], v)
            rows = z["rows"]
            mean = z["mean"]
            if previous is not None:
                np.testing.assert_array_equal(previous, z["first_plan"])
            previous = z["next_plan"] if "next_plan" in z else None
            np.testing.assert_array_equal(np.sort(z["requests"]), rows)
            if np.unique(rows).size != len(rows):
                raise ValueError("duplicate acquisition")
        gt = frames[t]
        np.testing.assert_array_equal(mean[rows], gt[rows])
        row = dict(
            day=day,
            name=names[t],
            arm=arm,
            status=record["status"],
            lines=len(rows),
            indices=" ".join(map(str, rows)),
            first_plan=" ".join(map(str, record["first_plan"])),
            gap=int(names[t][28:32]) - int(names[t - 1][28:32]),
            corr=corr(gt, frames[t - 1]),
            restart=record["restart"],
            observed_corr=record.get("similarity"),
        )
        if record["status"] == "partial":
            m = np.ones_like(gt, bool)
            m[rows] = False
            ref, _ = predict(np.where(m, np.nan, gt), m, "linear")
            np.testing.assert_array_equal(ref, mean)
            score = compute_metrics(gt, mean, m)
            if not np.isfinite(score["PSNR"]):
                raise ValueError("undefined PSNR")
            row.update(
                **score,
                estimate=record["estimate"],
                hit=int(score["PSNR"] >= TARGET),
                false_stop=int(record["estimate"] >= TARGET and score["PSNR"] < TARGET),
            )
        elif len(rows) != 200:
            raise ValueError("incomplete rescan")
        results.append(row)
    return results


def report(df, out):
    import pandas as pd
    import numpy as np
    from itertools import combinations
    from time_plan import ARMS

    if (
        df.duplicated(["name", "arm"]).any()
        or set(df.arm) != set(ARMS)
        or not (df.groupby("name").arm.nunique() == len(ARMS)).all()
    ):
        raise ValueError("unpaired frames")
    if not set(df.status) <= {"partial", "initial", "repeated_rows"}:
        raise ValueError("unrecognized acquisition status")
    df = df.copy()
    df["paired_quality"] = df.status.eq("partial").groupby(df.name).transform("all")
    if not df.paired_quality.any():
        raise ValueError("no jointly scorable frames")
    rows = []
    for day, sub in [("all", df), *df.groupby("day")]:
        for arm, g in sub.groupby("arm"):
            part = g[g.paired_quality]
            rows.append(
                dict(
                    day=day,
                    arm=arm,
                    frames=len(g),
                    lines=int(g.lines.sum()),
                    fraction=g.lines.mean() / 200,
                    scored=len(part),
                    hits=int(part.hit.sum()),
                    false_stops=int(part.false_stop.sum()),
                    PSNR=part.PSNR.mean(),
                    SSIM=part.SSIM.mean(),
                    full_PSNR=part.full_PSNR.mean(),
                    joint=int(((part.lines < 80) & (part.hit == 1)).sum()),
                    repeated=int((g.status == "repeated_rows").sum()),
                )
            )
    pairs = []
    for metric in ("lines", "PSNR", "SSIM", "hit", "false_stop", "full_PSNR"):
        data = df if metric == "lines" else df[df.paired_quality]
        p = data.pivot(index="name", columns="arm", values=metric)
        if not np.isfinite(p).all().all():
            raise ValueError("missing paired measurements")
        for a, b in combinations(ARMS, 2):
            diff = (p[b] - p[a]).mean()
            scale = max(1, p[a].abs().mean(), p[b].abs().mean())
            np.testing.assert_allclose(
                diff,
                p[b].mean() - p[a].mean(),
                rtol=0,
                atol=32 * np.finfo(float).eps * scale,
            )
            pairs.append(dict(metric=metric, a=a, b=b, n=len(p), b_minus_a=diff))
    out.mkdir(parents=True, exist_ok=False)
    df.to_csv(out / "frames.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "paired.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("archive", "folder", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--model", type=Path, default=Path("time.json"))
    a = p.parse_args()
    from time_plan import timestamps, ARMS
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor

    groups = timestamps(a.archive)
    jobs = [
        (
            a.folder,
            a.archive,
            d,
            g,
            arm,
            json.loads(
                (Path("early.json") if arm == "single" else a.model).read_text()
            ),
        )
        for d, g in groups.items()
        if d >= "2020-06-11"
        for arm in ARMS
    ]
    with ProcessPoolExecutor(4) as pool:
        report(
            pd.DataFrame([r for batch in pool.map(audit, jobs) for r in batch]),
            a.output,
        )
