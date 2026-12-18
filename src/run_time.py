"""Generate isolated acquisition traces without scoring the images."""

import argparse
import json
from pathlib import Path


class RepeatedRows(Exception):
    pass


def stream(first, readers, arm, corrections, *, pilot=None):
    import numpy as np
    from time_plan import acquire, State, ARMS, plan

    if arm not in ARMS or first.shape != (200, 300) or not np.isfinite(first).all():
        raise ValueError("expected a complete initial frame and a valid arm")
    state = State(first.astype(float), np.zeros(200), np.zeros(200))
    from time_plan import first_frame_adjustment, GAINS, RAMP, adjustment_gain

    adjustment = (
        first_frame_adjustment(first, corrections, GAINS[arm]) if arm in GAINS else None
    )
    if arm in RAMP:
        offsets = first_frame_adjustment(first, corrections, 1.0)
        adjustment = {n: adjustment_gain(arm, n) * d for n, d in offsets.items()}
    for reader in readers:
        batches = []

        def sensor(ids):
            batches.append(ids.copy())
            block = np.asarray(reader(ids), float)
            if block.shape != (len(ids), 300) or not np.isfinite(block).all():
                raise ValueError("invalid sensor block")
            if (
                len(batches) == 1
                and np.unique(block, axis=0, return_counts=True)[1].max() >= 3
            ):
                raise RepeatedRows(block)
            return block

        try:
            rows, mean, estimate, state, restart, similarity = acquire(
                sensor, state, arm, corrections, adjustment=adjustment,
                first_rows=None if pilot is None else pilot(),
            )
        except RepeatedRows as exc:
            rows = np.arange(200)
            rest = np.setdiff1d(rows, batches[0])
            mean = np.empty((200, 300))
            mean[batches[0]] = exc.args[0]
            mean[rest] = sensor(rest)
            state = State(mean.copy(), np.zeros(200), np.zeros(200))
            result = dict(
                rows=rows,
                mean=mean,
                first_plan=batches[0],
                requests=np.concatenate(batches),
                status="repeated_rows",
                restart=True,
            )
            if pilot is None and arm not in ("single", "current"):
                result["next_plan"] = plan(state, arm)
            yield result
            continue
        requests = np.concatenate(batches)
        if not np.array_equal(np.sort(requests), rows):
            raise ValueError("incorrect accounting")
        result = dict(
            status="partial",
            rows=rows,
            mean=mean,
            first_plan=batches[0],
            requests=requests,
            estimate=estimate,
            restart=restart,
        )
        if pilot is None and arm not in ("single", "current"):
            result.update(
                similarity=similarity,
                uncertainty=state.uncertainty,
                change=state.change,
                next_plan=plan(state, arm),
            )
        yield result


def generate(job):
    import numpy as np
    from sicm import read_image

    archive, out, day, names, arm, model = job
    first = read_image(archive, names[0])

    def sensor(name):
        frame = read_image(archive, name)
        return lambda ids: frame[ids]

    readers = (sensor(n) for n in names[1:])
    for t, result in enumerate(stream(first, readers, arm, model), 1):
        np.savez(out / f"{day}_{arm}_{t}.npz", **result)
    return day, arm, len(names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path("time.json"))
    a = p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    from time_plan import ARMS, timestamps

    groups = timestamps(a.archive)
    model = json.loads(a.model.read_text())
    reference = json.loads(Path("early.json").read_text())
    a.output.mkdir(parents=True, exist_ok=False)
    jobs = [
        (a.archive, a.output, d, g, arm, reference if arm == "single" else model)
        for d, g in groups.items()
        if d >= "2020-06-11"
        for arm in ARMS
    ]
    with ProcessPoolExecutor(4) as pool:
        for record in pool.map(generate, jobs):
            print(*record, flush=True)
