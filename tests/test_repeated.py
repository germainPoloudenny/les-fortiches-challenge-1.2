import _paths  # Enable direct execution as well as pytest.
import sys
import numpy as np
import pytest

from run_time import stream
from time_plan import STEPS


@pytest.mark.parametrize("kind",["repeated","constant"])
def test_rescan(kind):
    first=np.random.default_rng(42).integers(1,60000,(200,300),dtype=np.uint16)
    frame=first.copy()
    if kind=="repeated":
        frame[9:]=frame[9]
    else:
        frame[:]=1
    seen=[]
    def sensor(ids):
        seen.extend(ids)
        return frame[ids]
    try:
        result=next(stream(first,[sensor],"temporal",{str(k):0. for k in STEPS}))
    except ValueError as exc:
        pytest.fail(f"invalid full rescan: {exc}")
    assert len(seen)==len(set(seen))==200,"invalid full rescan"
    assert result["status"]=="repeated_rows"
    np.testing.assert_array_equal(result["mean"],frame)


if __name__=="__main__":
    raise SystemExit(pytest.main(["-q",f"{__file__}::test_rescan[{sys.argv[1]}]"]))
