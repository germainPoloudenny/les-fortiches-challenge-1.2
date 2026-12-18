import argparse
from pathlib import Path


def extension(archive, *, fresh=False):
    import hashlib
    import numpy as np
    from sicm import inventory, read_image

    names, pilot = inventory(archive)
    seen = {hashlib.sha256(read_image(archive, n)).digest() for n in pilot}
    if fresh:
        for name in extension(archive):
            seen.add(hashlib.sha256(read_image(archive, name)).digest())
    selected = []
    for day, first in [(11, 229), (16, 21), (17, 74)]:
        if fresh and day == 17:
            continue
        candidates = []
        for n in names:
            if (
                n in pilot
                or not n.startswith(f"Images/2020-06-{day}_")
                or not n.endswith(".png")
            ):
                continue
            if first <= int(n.split("__")[1][:4]) < first + 4:
                continue
            digest = hashlib.sha256(read_image(archive, n)).digest()
            if digest not in seen:
                candidates.append(n)
                seen.add(digest)
        count = 8 if fresh else 6
        if len(candidates) < count:
            raise ValueError(f"Too few distinct images on day {day}")
        selected.extend(
            candidates[i] for i in np.linspace(0, len(candidates) - 1, count, dtype=int)
        )
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=6)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    from run_sicm import run_case
    from sicm import SPECS
    import pandas as pd

    names = extension(args.images, fresh=args.fresh)
    split, seed = ("fresh", 1800) if args.fresh else ("extension", 1500)
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [
        (args.images, args.output / f"{i:02}_{k}.npz", n, k, seed + i)
        for i, n in enumerate(names)
        for k in SPECS
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(run_case, jobs):
            rows.append(dict(split=split, **row))
            if len(rows) % 7 == 0:
                print(len(rows), len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(args.output / "cases.csv", index=False)


if __name__ == "__main__":
    main()
