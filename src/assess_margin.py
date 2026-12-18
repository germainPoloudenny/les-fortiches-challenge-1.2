import argparse, json, hashlib
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("archive", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
import numpy as np, pandas as pd
from margin_policy import acquisitions, POLICIES
from time_plan import timestamps
from sicm import read_image, predict
from evaluate import compute_metrics
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

root = Path(__file__).resolve().parent


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def process(job):
    day, names = job
    group = "folds" if day < "2020-06-11" else "june_test"
    if group == "folds":
        spec = json.loads((root.parent / "models" / f"{day}.json").read_text())
        if day in spec["train"] or len(set(spec["train"])) != 3:
            raise ValueError("fold leakage")
        model = spec["offsets"]
    else:
        model = json.loads((root / "time.json").read_text())
    frames = [read_image(a.archive, n) for n in names]
    records = []
    for policy in POLICIES:
        readers = (lambda ids, x=x: x[ids] for x in frames[1:])
        replay = acquisitions(frames[0], readers, model, policy)
        for i, r in enumerate(replay, 1):
            if i == 1:
                records.append(
                    dict(
                        name=names[0],
                        day=day,
                        group=group,
                        arm=r["arm"],
                        policy=policy,
                        status="initial",
                        lines=200,
                        baseline=200,
                    )
                )
            np.testing.assert_array_equal(np.sort(r["requests"]), r["rows"])
            if len(np.unique(r["rows"])) != len(r["rows"]):
                raise ValueError("duplicate read")
            np.testing.assert_array_equal(r["mean"][r["rows"]], frames[i][r["rows"]])
            records.append(
                dict(
                    name=names[i],
                    day=day,
                    group=group,
                    arm=r["arm"],
                    policy=policy,
                    status=r["status"],
                    lines=len(r["rows"]),
                    baseline=r["baseline"],
                    estimate=r["estimate"],
                    requests=" ".join(map(str, r["requests"])),
                    sha256=digest(r["mean"]),
                    alerts=r["alerts"],
                )
            )
        if i != len(frames) - 1:
            raise ValueError("truncated stream")
    file = a.out / (day + ".csv")
    pd.DataFrame(records).to_csv(file, index=False)
    df = pd.read_csv(file, float_precision="round_trip")
    cache = {}
    for i, r in enumerate(df.itertuples()):
        if r.status != "partial":
            if r.lines != 200:
                raise ValueError("partial rescan")
            continue
        key = (r.name, r.sha256)
        ids = np.sort(np.fromstring(r.requests, sep=" ", dtype=int))
        if key not in cache:
            gt = frames[names.index(r.name)]
            m = np.ones_like(gt, bool)
            m[ids] = False
            ref, _ = predict(np.where(m, np.nan, gt), m, "linear")
            if digest(ref) != r.sha256:
                raise ValueError("replay failed")
            score = compute_metrics(gt, ref, m)["PSNR"]
            if not np.isfinite(score):
                raise ValueError("invalid PSNR")
            cache[key] = (ids, score)
        original, q = cache[key]
        np.testing.assert_array_equal(ids, original)
        df.loc[i, "PSNR"] = q
    return df


if __name__ == "__main__":
    a.out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        df = pd.concat(
            pool.map(process, timestamps(a.archive).items()), ignore_index=True
        )
    ref = pd.read_csv(root.parent / "before.csv")
    ref = ref[ref.policy == "guard"].set_index(["group", "arm", "name"])
    for policy in ("fixed", "ramp"):
        z = df[df.policy == policy].set_index(["group", "arm", "name"])
        original = ref.loc[z.index]
        np.testing.assert_array_equal(z.lines, original.lines)
        np.testing.assert_allclose(
            z.PSNR, original.PSNR, rtol=0, atol=1e-10, equal_nan=True
        )
        s = z.status.eq("partial")
        np.testing.assert_array_equal(z.sha256[s], original.sha256[s])
    df["hit"] = (df.PSNR >= 40).where(df.PSNR.notna()).astype("Int64")
    df["joint"] = (
        ((df.lines < 80) & (df.PSNR >= 40)).where(df.PSNR.notna()).astype("Int64")
    )
    df.to_csv(a.out / "frames.csv", index=False)
    reports = []
    pairs = []
    for group, g in df.groupby("group"):
        for day, sub in [("all", g), *g.groupby("day")]:
            for policy, part in sub.groupby("policy"):
                q = part.dropna(subset=["PSNR"])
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
                        min_psnr=q.PSNR.min(),
                    )
                )
            for k in ["lines", "PSNR", "hit", "joint"]:
                x = sub.pivot(index="name", columns="policy", values=k)
                if (
                    set(x.columns) != set(POLICIES)
                    or (x.isna().any(axis=1) != x.isna().all(axis=1)).any()
                ):
                    raise ValueError("unpaired")
                x = x.dropna().astype(float)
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
                            a=l,
                            b=h,
                            metric=k,
                            n=len(u),
                            delta=diff,
                        )
                    )
    pd.DataFrame(reports).to_csv(a.out / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(a.out / "paired.csv", index=False)
