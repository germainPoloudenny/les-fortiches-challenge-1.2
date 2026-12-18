import argparse
from pathlib import Path


def run_case(job):
    from sicm import SPECS, read_image, predict
    import scar
    import numpy as np
    import hashlib

    archive, out, name, pattern, seed = job
    image = read_image(archive, name)
    mask = scar.make_mask(image.shape, [SPECS[pattern]], seed=seed)
    data = scar.apply_scar(image, mask, fill="nan")
    mean, std = predict(data, mask)
    linear, _ = predict(data, mask, "linear")
    np.savez(out, missing=mask, gp=mean, std=std, linear=linear)
    return dict(
        name=name,
        pattern=pattern,
        seed=seed,
        file=out.name,
        mask_sha256=hashlib.sha256(mask).hexdigest(),
        missing=int(mask.sum()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=6)
    args = parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    from sicm import inventory, SPECS
    import pandas as pd

    names, selected = inventory(args.images)
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(
        [
            dict(
                name=n,
                split=selected.get(
                    n, "not_sampled" if n.endswith(".png") else "not_png"
                ),
            )
            for n in names
        ]
    ).to_csv(args.output / "inventory.csv", index=False)
    jobs = [
        (args.images, args.output / f"{i:02}_{k}.npz", name, k, 1200 + i)
        for i, name in enumerate(selected)
        for k in SPECS
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(run_case, jobs):
            rows.append(dict(split=selected[row["name"]], **row))
            if len(rows) % 7 == 0:
                print(len(rows), len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(args.output / "cases.csv", index=False)


if __name__ == "__main__":
    main()
