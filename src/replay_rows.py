"""Simulate one progressive acquisition using frozen calibration offsets."""

import argparse
from pathlib import Path
import json
from scan_rows import simulate, POLICIES, TARGETS, BUDGETS


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--policy", choices=POLICIES, required=True)
    p.add_argument("--target", type=int, choices=TARGETS, required=True)
    args = p.parse_args(argv)
    import numpy as np

    image = np.load(args.image, mmap_mode="r")
    if image.shape != (200, 300) or image.dtype != np.uint16:
        p.error("expected a 200 x 300 uint16 SICM frame")
    model = json.loads(args.model.read_text())
    for arm in POLICIES:
        if (
            set(model[arm]) != set(map(str, BUDGETS))
            or not np.isfinite(list(model[arm].values())).all()
        ):
            raise ValueError("invalid calibration model")
    history = []
    for budget, rows, mean, estimate in simulate(
        image.shape, lambda ids: image[ids], args.policy, model, args.target
    ):
        history.append(dict(lines=budget, predicted=estimate))
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "rows.npy", rows)
    np.save(args.output / "mean.npy", mean)
    decision = dict(
        policy=args.policy,
        target=args.target,
        lines=budget,
        predicted=estimate,
        reason="threshold" if estimate >= args.target else "budget_exhausted",
        history=history,
    )
    (args.output / "decision.json").write_text(
        json.dumps(decision, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
