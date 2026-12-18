import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reconstruct one SICM or STEM image with a starter kit mask."
    )
    parser.add_argument("damaged", type=Path)
    parser.add_argument("mask", type=Path, help="True or white means missing")
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stem-cv", action="store_true")
    modes.add_argument("--hybrid", type=Path, help="Fitted hybrid model JSON")
    args = parser.parse_args(argv)
    import numpy as np
    from evaluate import load
    from sicm import predict

    data = load(args.damaged)
    mask = load(args.mask)
    if (
        mask.shape != data.shape
        or not np.isfinite(mask).all()
        or not (np.isin(mask, [0, 1]).all() or np.isin(mask, [0, 255]).all())
    ):
        parser.error("expected a matching binary mask (0/1 or 0/255)")
    info = None
    if args.stem_cv:
        from check_stem import predict_stem

        mean, std, info = predict_stem(data, mask.astype(bool))
    elif args.hybrid is not None:
        import json
        from hybrid import predict_hybrid

        mean, std = predict_hybrid(
            data, mask.astype(bool), json.loads(args.hybrid.read_text())
        )
    else:
        mean, std = predict(data, mask.astype(bool))
    args.output.mkdir(parents=True, exist_ok=False)
    if info is not None:
        import json

        (args.output / "lattice.json").write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )
    np.save(args.output / "mean.npy", mean)
    np.save(args.output / "std.npy", std)


if __name__ == "__main__":
    main()
