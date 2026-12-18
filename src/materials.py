import argparse, hashlib, json
from pathlib import Path
from urllib.request import urlopen


def texture(gt, pred, m):
    import numpy as np
    from scipy.stats import wasserstein_distance
    from fillgaps.metrics import gradient_w1, psd_log_distance

    if not m.any() or m.all() or gt.std() == 0:
        raise ValueError("invalid texture input")
    span = float(np.ptp(gt))
    return dict(
        roughness_error=abs(pred.std() / gt.std() - 1),
        height_w1=wasserstein_distance(gt[m], pred[m]) / span,
        gradient_w1=gradient_w1(gt, pred, m) / span,
        psd_distance=psd_log_distance(gt, pred),
    )


def reconstruct_case(data, m, method):
    from check_stem import predict_stem

    mod, algo = {
        "linear": ("stem", "linear"),
        "gp": ("spm", "gp"),
        "validated": ("stem_cv", "gp"),
    }[method]
    return predict_stem(data, m, mod, algo)


def load_image(path):
    import numpy as np

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            gt = z["image"]
        group = "stem_simulated"
    elif path.suffix == ".hdf5":
        import h5py

        with h5py.File(path) as f:
            gt = f["Experiments/__unnamed__/data"][:]
        group = "stem_atomap"
    elif path.suffix == ".npy":
        gt = np.load(path, allow_pickle=False)
        group = "afm"
    elif path.suffix == ".png":
        from PIL import Image

        with Image.open(path) as im:
            gt = np.asarray(im.convert("F"))
        group = "stem_al"
    else:
        raise ValueError(path)
    y, x = (np.array(gt.shape) - 256) // 2
    if min(y, x) < 0 or not np.isfinite(gt).all() or np.ptp(gt) == 0:
        raise ValueError(path)
    return gt[y : y + 256, x : x + 256].astype(float), group


def job(args):
    import numpy as np
    from evaluate import compute_metrics
    from sicm import SPECS
    from fillgaps.metrics import lattice_fidelity
    import scar, cv2

    cv2.setNumThreads(1)
    path, pattern, out = args
    gt, group = load_image(path)
    m = scar.make_mask(gt.shape, [SPECS[pattern]], seed=1712)
    if not m.any() or m.all():
        raise ValueError(pattern)
    result = []
    for method in ["linear", "gp"] if group == "afm" else ["linear", "gp", "validated"]:
        mean, std, info = reconstruct_case(np.where(m, np.nan, gt), m, method)
        np.testing.assert_array_equal(mean[~m], gt[~m])
        file = f"{path.stem}_{pattern}_{method}.npz"
        np.savez_compressed(
            out / file, mean=mean, missing=m, **({} if std is None else dict(std=std))
        )
        with np.load(out / file) as z:
            score = compute_metrics(
                gt, z["mean"], z["missing"], z["std"] if "std" in z else None
            )
            checks = (
                texture(gt, z["mean"], m)
                if group == "afm"
                else dict(bragg_error=lattice_fidelity(gt, z["mean"]))
            )
        result.append(
            dict(
                group=group,
                image=path.name,
                pattern=pattern,
                method=method,
                file=file,
                mask_sha256=hashlib.sha256(m.tobytes()).hexdigest(),
                lattice_used=bool(info.get("lattice"))
                if method == "validated"
                else None,
                **checks,
                **score,
            )
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    from sicm import SPECS
    import pandas as pd

    manifest = json.loads(Path(__file__).with_name("data.json").read_text())
    jobs = []
    if a.fetch:
        a.data.mkdir(exist_ok=True)
    for name, item in manifest.items():
        path = a.data / name
        if not path.exists() and a.fetch:
            with urlopen(item["url"], timeout=60) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError(name)
            with path.open("xb") as f:
                f.write(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(name)
        jobs.extend((path, k, a.out) for k in SPECS)
    a.out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([r for batch in pool.map(job, jobs) for r in batch])
    if len(df) != 175 or df.duplicated(["image", "pattern", "method"]).any():
        raise ValueError("incomplete panel")
    df.to_csv(a.out / "metrics.csv", index=False)
    from surface_pairs import paired

    paired(df).to_csv(a.out / "paired.csv", index=False)
    df.groupby(["group", "method"]).agg(
        n=("file", "size"),
        PSNR=("PSNR", "mean"),
        SSIM=("SSIM", "mean"),
        Pearson=("Pearson", "mean"),
        bragg=("bragg_error", "mean"),
        psd=("psd_distance", "mean"),
        roughness=("roughness_error", "mean"),
        height=("height_w1", "mean"),
        gradient=("gradient_w1", "mean"),
    ).to_csv(a.out / "summary.csv")


if __name__ == "__main__":
    main()
