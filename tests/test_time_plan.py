from _paths import SRC as ROOT
import json
import numpy as np
import pytest

from time_plan import ARMS, State, plan
from run_time import stream



def run(frames, arm):
    model = json.loads(
        (ROOT / ("early.json" if arm == "single" else "time.json")).read_text()
    )
    return list(
        stream(frames[0], (lambda ids, x=x: x[ids] for x in frames[1:]), arm, model)
    )


@pytest.mark.parametrize("arm", ARMS)
def test_future_and_unmeasured(arm):
    y, x = np.indices((200, 300))
    frame = (x * 100 + y * 2).astype(np.uint16)
    frames = [frame.copy() for _ in range(3)]
    before = run(frames, arm)
    mask = np.ones(200, bool)
    mask[before[0]["rows"]] = False
    assert mask.any()
    frames[1][mask] = 65000
    frames[2] = 65535 - frames[2]
    after = run(frames, arm)
    for k in before[0]:
        np.testing.assert_array_equal(before[0][k], after[0][k])
    np.testing.assert_array_equal(before[1]["first_plan"], after[1]["first_plan"])
    if "next_plan" in before[0]:
        np.testing.assert_array_equal(before[0]["next_plan"], after[1]["first_plan"])
        assert after[1]["restart"]
        assert len(after[1]["rows"]) >= 76


@pytest.mark.parametrize("arm", ["temporal", "weighted"])
def test_risk_changes_plan(arm):
    y, x = np.indices((200, 300))
    frame = x + y
    low = State(frame, np.zeros(200), np.zeros(200))
    high = State(
        frame, np.where((y[:, 0] > 60) & (y[:, 0] < 90), 100, 0), np.zeros(200)
    )
    a, b = plan(low, arm), plan(high, arm)
    assert len(set(b)) == 26 and b[0] == 0 and b[-1] == 199
    assert np.sum((b > 60) & (b < 90)) > np.sum((a > 60) & (a < 90))


def test_state_isolation():
    y, x = np.indices((200, 300))
    frames = [(x * 90 + y * i).astype(np.uint16) for i in (3, 4, 5)]
    a = run(frames, "weighted")
    run(frames[::-1], "start_grid80")
    b = run(frames, "weighted")
    for left, right in zip(a, b, strict=True):
        for k in left:
            np.testing.assert_array_equal(left[k], right[k])


def test_common_subset(tmp_path):
    import pandas as pd
    from score_time import report

    records = []
    for arm in ARMS:
        for i in range(3):
            full = i == 0 or (i == 1 and arm == "current")
            row = dict(
                day="d",
                name=str(i),
                arm=arm,
                lines=200 if full else 76,
                status="initial" if i == 0 else "repeated_rows" if full else "partial",
            )
            if not full:
                row.update(PSNR=41, SSIM=0.9, full_PSNR=43, hit=1, false_stop=0)
            records.append(row)
    data = pd.DataFrame(records)
    report(data, tmp_path / "ok")
    summary = pd.read_csv(tmp_path / "ok" / "summary.csv")
    assert set(summary.scored) == {1}
    assert set(summary.lines) == {352, 476}
    with pytest.raises(ValueError):
        report(data[data.name == "0"], tmp_path / "empty")
    with pytest.raises(ValueError):
        report(data.iloc[1:], tmp_path / "incomplete")


@pytest.mark.parametrize("arm", ["start_grid_ramp", "start_weighted_ramp"])
def test_ramp(arm):
    from time_plan import adjustment_gain
    assert arm in ARMS
    assert [adjustment_gain(arm, n) for n in (26,46,56,66,76,176)] == [
        0.6, 0.6, 0.8, 0.8, 1.0, 1.0
    ]
    rng = np.random.default_rng(42)
    frames = [rng.integers(10, 65535, (200, 300), dtype=np.uint16) for _ in range(3)]
    before = run(frames, arm)
    changed = [a.copy() for a in frames]
    changed[1][np.setdiff1d(np.arange(200), before[0]["rows"])] = 0
    for old, new in zip(before, run(changed, arm), strict=True):
        for k in old:
            np.testing.assert_array_equal(old[k], new[k])
    changed[2][:] = 0
    after = run(changed, arm)
    for k in before[0]:
        np.testing.assert_array_equal(before[0][k], after[0][k])
    assert after[1]["status"] == "repeated_rows"
    np.testing.assert_array_equal(np.sort(after[1]["requests"]), np.arange(200))
