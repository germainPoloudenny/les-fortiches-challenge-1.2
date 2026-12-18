from itertools import combinations


def paired(df):
    import pandas as pd, numpy as np

    pairs = []
    for group, g in df.groupby("group"):
        methods = {"linear", "gp"} if group == "afm" else {"linear", "gp", "validated"}
        idx = ["image", "pattern"]
        if (
            set(g.method) != methods
            or g.duplicated(idx + ["method"]).any()
            or not (g.groupby(idx).mask_sha256.nunique() == 1).all()
            or not (g.groupby(idx).size() == len(methods)).all()
        ):
            raise ValueError("incompatible paired masks")
        checks = (
            ["roughness_error", "psd_distance", "height_w1", "gradient_w1"]
            if group == "afm"
            else ["bragg_error"]
        )
        for k in ["MSE", "PSNR", "SSIM", "Pearson", *checks]:
            x = g.pivot(index=idx, columns="method", values=k)
            if not np.isfinite(x).all().all():
                raise ValueError(k)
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
                    dict(group=group, metric=k, n=len(u), a=l, b=h, b_minus_a=diff)
                )
    return pd.DataFrame(pairs)
