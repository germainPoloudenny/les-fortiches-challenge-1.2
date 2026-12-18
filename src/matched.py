import argparse, hashlib
from pathlib import Path


def compare(gt, rows, std, candidate):
    import numpy as np
    from smooth_recon import reconstruct_rows
    from evaluate import compute_metrics

    if (
        not 0 <= candidate < 200
        or candidate in rows
        or not np.isfinite(std).all()
        or std[rows].any()
        or np.max(std) <= 0
    ):
        raise ValueError("invalid probe")
    current = int(np.argmax(np.mean(std**2, axis=1)))
    common = np.ones(gt.shape, bool)
    common[rows] = False
    common[[candidate, current]] = False
    if not common.any():
        raise ValueError("empty common mask")
    record = dict(
        current=current,
        watch=candidate,
        common_pixels=int(common.sum()),
        lines=len(rows) + 1,
    )
    for policy, row in [("watch", candidate), ("current", current)]:
        m = np.ones_like(common)
        m[rows] = False
        m[row] = False
        pred = reconstruct_rows(np.flatnonzero(~m.all(axis=1)), gt[~m.all(axis=1)])
        np.testing.assert_array_equal(pred[~m], gt[~m])
        record["psnr_" + policy] = compute_metrics(gt, pred, common)["PSNR"]
        record["hash_" + policy] = hashlib.sha256(pred.tobytes()).hexdigest()
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    from sicm import inventory, read_image
    import numpy as np, pandas as pd

    inventory(a.archive)
    df = pd.read_csv(a.run / "frames.csv")
    ref = df[df.policy == "auto"].set_index("name", verify_integrity=True)
    records = []
    for day, g in df[df.policy == "watch"].groupby("day"):
        candidate = -1
        for r in g.itertuples():
            if r.status == "initial":
                continue
            base = ref.loc[r.name]
            requests = np.fromstring(r.requests, dtype=int, sep=" ")
            original = np.fromstring(base.requests, dtype=int, sep=" ")
            np.testing.assert_array_equal(original, requests[: len(original)])
            if len(requests) != len(original) + r.added:
                raise ValueError("unequal base")
            if r.added:
                if requests[-1] != candidate:
                    raise ValueError("incorrect candidate")
                with np.load(a.run / base.file) as z:
                    np.testing.assert_array_equal(original, z["requests"])
                    if hashlib.sha256(z["mean"].tobytes()).hexdigest() != base.sha256:
                        raise ValueError("invalid base")
                    item = compare(
                        read_image(a.archive, r.name), z["rows"], z["std"], candidate
                    )
                if item["hash_watch"] != r.sha256 or item["lines"] != r.lines:
                    raise ValueError("replay mismatch")
                records.append(dict(name=r.name, group=r.group, **item))
            candidate = int(r.next_candidate)
    if not records:
        raise ValueError("no eligible probes")
    pairs = pd.DataFrame(records)
    pairs["delta"] = pairs.psnr_watch - pairs.psnr_current
    for _, g in pairs.groupby("group"):
        np.testing.assert_allclose(
            g.delta.mean(),
            g.psnr_watch.mean() - g.psnr_current.mean(),
            rtol=0,
            atol=1e-12,
        )
    pairs.to_csv(a.run / "matched.csv", mode="x", index=False)


if __name__ == "__main__":
    main()
