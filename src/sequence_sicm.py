import argparse
from pathlib import Path


def simulate(frames, strategy):
    import numpy as np
    from fillgaps.temporal import SequenceModel
    from sicm import predict
    from evaluate import compute_metrics

    if strategy not in ("predictive", "regular"):
        raise ValueError(strategy)
    model = SequenceModel(frames[0].shape)
    model.update(frames[0], np.zeros_like(frames[0]), np.ones_like(frames[0], bool))
    for t in range(1, len(frames)):
        h, w = model.shape
        scan = (
            model.plan(budget=0.5, max_run=2)
            if strategy == "predictive"
            else np.arange(h) % 2 == 0
        )
        if scan.sum() * 2 != h:
            raise ValueError("unequal acquisition budget")
        missing = np.broadcast_to(~scan[:, None], (h, w))
        image = frames[t]
        mean, std = predict(
            np.where(missing, np.nan, image), missing, prior=model.predict_frame()
        )
        model.update(mean, std, ~missing)
        yield t, scan, mean, std, compute_metrics(image, mean, missing, std)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import pandas as pd
    import numpy as np
    from sicm import inventory, read_image

    names, _ = inventory(args.images)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for day, first in [(11, 229), (16, 21), (17, 74)]:
        group = [
            n
            for n in names
            if n.startswith(f"Images/2020-06-{day}_")
            and n.endswith(".png")
            and first <= int(n.split("__")[1][:4]) < first + 4
        ]
        if len(group) != 4:
            raise ValueError(group)
        frames = [read_image(args.images, n) for n in group]
        for strategy in ("regular", "predictive"):
            for t, scan, mean, std, metrics in simulate(frames, strategy):
                np.savez(
                    args.output / f"{day}_{strategy}_{t}.npz",
                    scan=scan,
                    mean=mean,
                    std=std,
                )
                rows.append(
                    dict(
                        start=group[0],
                        name=group[t],
                        strategy=strategy,
                        t=t,
                        scanned=int(scan.sum()),
                        **metrics,
                    )
                )
    pd.DataFrame(rows).to_csv(args.output / "temporal.csv", index=False)


if __name__ == "__main__":
    main()
