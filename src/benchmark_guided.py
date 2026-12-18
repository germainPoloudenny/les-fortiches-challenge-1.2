import argparse, json, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parent


def run(job):
    archive, out, day, names = job
    import numpy as np
    from guided import sequence
    from time_plan import timestamps
    from scan_rows import initial
    from sicm import read_image
    from evaluate import compute_metrics

    group = "folds" if day < "2020-06-11" else "june_test"
    if group == "folds":
        spec = json.loads((ROOT.parent / "models" / f"{day}.json").read_text())
        if set(spec["train"]) != {
            p.stem for p in (ROOT.parent / "models").glob("*.json")
        } - {day}:
            raise ValueError("fold leakage")
        model = spec["offsets"]
    else:
        model = json.loads((ROOT / "time.json").read_text())
    frames = [read_image(archive, n) for n in names]
    records = []
    for policy in ("auto", "guided", "watch"):

        def path(i):
            return out / f"{day}_{policy}_{i}.npz"

        def sensor(i):
            with np.load(path(i)) as z:
                seen = np.full((200, 300), np.nan)
                seen[z["rows"]] = frames[i][z["rows"]]
            return lambda ids: seen[ids]

        replay = sequence(
            frames[0], (lambda ids, x=x: x[ids] for x in frames[1:]), model, policy
        )
        for i, r in enumerate(replay, 1):
            np.savez(path(i), **{k: v for k, v in r.items() if v is not None})
        if i != len(frames) - 1:
            raise ValueError("truncated stream")
        records.append(
            dict(
                name=names[0],
                day=day,
                group=group,
                policy=policy,
                status="initial",
                lines=200,
            )
        )
        blinded = sequence(
            frames[0], (sensor(i) for i in range(1, len(frames))), model, policy
        )
        previous = initial(200)
        candidate = -1
        for i, (gt, r) in enumerate(zip(frames[1:], blinded, strict=True), 1):
            with np.load(path(i)) as z:
                if set(z.files) != {k for k, v in r.items() if v is not None}:
                    raise ValueError("replay schema")
                for k in z.files:
                    np.testing.assert_array_equal(z[k], r[k])
                rows, mean, std = z["rows"], z["mean"], z["std"]
                np.testing.assert_array_equal(z["requests"][:26], previous)
                np.testing.assert_array_equal(np.sort(z["requests"]), rows)
                np.testing.assert_array_equal(gt[rows], mean[rows])
                if len(np.unique(rows)) != len(rows) or std[rows].any():
                    raise ValueError("invalid observations")
                rec = dict(
                    name=names[i],
                    group=group,
                    day=day,
                    policy=policy,
                    status=r["status"],
                    lines=len(rows),
                    file=path(i).name,
                    sha256=hashlib.sha256(mean.tobytes()).hexdigest(),
                    moved=int(not np.array_equal(previous, initial(200))),
                    requests=" ".join(map(str, r["requests"])),
                )
                if r["added"] and (candidate < 0 or r["requests"][-1] != candidate):
                    raise ValueError("invalid temporal probe")
                rec.update(added=r["added"], next_candidate=r["next_candidate"])
                candidate = r["next_candidate"]
                previous = z["next_plan"]
                if len(rows) < 200:
                    m = np.ones_like(gt, bool)
                    m[rows] = False
                    if (std[m] <= 0).any() or not np.isfinite(std).all():
                        raise ValueError("invalid interval")
                    q = compute_metrics(gt, mean, m, std)
                    if not np.isfinite(q["PSNR"]):
                        raise ValueError("invalid PSNR")
                    rec.update(
                        **q,
                        hit=int(q["PSNR"] >= 40),
                        joint=int(q["PSNR"] >= 40 and len(rows) < 80),
                        width=3.29 * std[m].mean(),
                    )
                elif r["status"] != "repeated_rows":
                    raise ValueError("unexplained rescan")
                records.append(rec)
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    import pandas as pd, numpy as np
    from time_plan import timestamps

    jobs = [(a.archive, a.out, d, g) for d, g in timestamps(a.archive).items()]
    a.out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([r for part in pool.map(run, jobs) for r in part])
    ref = pd.read_csv(ROOT.parent / "auto.csv")
    ref = ref[ref.policy == "auto"].set_index("name").sort_index()
    base = df[df.policy == "auto"].set_index("name").sort_index()
    for col in ["group", "status", "lines", "requests", "sha256"]:
        pd.testing.assert_series_equal(ref[col], base[col])
    np.testing.assert_allclose(base.PSNR, ref.PSNR, rtol=0, atol=1e-10, equal_nan=True)
    if (
        df.duplicated(["name", "policy"]).any()
        or (df.groupby("name").size() != 3).any()
    ):
        raise ValueError("duplicate/incomplete")
    df["paired"] = df.status.eq("partial").groupby(df.name).transform("all")
    for col in ["hit", "joint", "moved"]:
        df[col] = df[col].astype("Int64")
    df.to_csv(a.out / "frames.csv", index=False)
    reports = []
    pairs = []
    for group, g in df.groupby("group"):
        for day, sub in [("all", g), *g.groupby("day")]:
            for policy, part in sub.groupby("policy"):
                q = part[part.paired]
                if not len(q):
                    raise ValueError("empty fold")
                reports.append(
                    dict(
                        group=group,
                        day=day,
                        policy=policy,
                        n=len(part),
                        lines=part.lines.sum(),
                        fraction=part.lines.mean() / 200,
                        scored=len(q),
                        hits=q.hit.sum(),
                        joint=q.joint.sum(),
                        moved=part.moved.sum(),
                        added=int(part.added.sum()),
                        min_psnr=q.PSNR.min(),
                        **{
                            k: q[k].mean()
                            for k in [
                                "MSE",
                                "PSNR",
                                "SSIM",
                                "Pearson",
                                "coverage_90",
                                "width",
                                "uncertainty_vs_error_Pearson",
                            ]
                        },
                    )
                )
            for k in [
                "lines",
                "PSNR",
                "MSE",
                "SSIM",
                "Pearson",
                "hit",
                "joint",
                "coverage_90",
                "width",
                "uncertainty_vs_error_Pearson",
            ]:
                x = (
                    (sub if k == "lines" else sub[sub.paired])
                    .pivot(index="name", columns="policy", values=k)
                    .astype(float)
                )
                if not np.isfinite(x).all().all():
                    raise ValueError(k)
                from itertools import combinations

                for l, h in combinations(x.columns, 2):
                    u, v = x[l], x[h]
                    diff = (v - u).mean()
                    np.testing.assert_allclose(
                        diff,
                        v.mean() - u.mean(),
                        rtol=0,
                        atol=32
                        * np.finfo(float).eps
                        * max(1, u.abs().mean(), v.abs().mean()),
                    )
                    pairs.append(
                        dict(
                            group=group,
                            day=day,
                            metric=k,
                            n=len(u),
                            a=l,
                            b=h,
                            b_minus_a=diff,
                        )
                    )
    pd.DataFrame(reports).to_csv(a.out / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(a.out / "paired.csv", index=False)


if __name__ == "__main__":
    main()
