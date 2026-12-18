import _paths  # Enable direct execution as well as pytest.
import sys
import numpy as np
import pandas as pd
import pytest

from stop_rows import paired


@pytest.mark.parametrize('kind',['mse','cancellation'])
def test_scale(kind):
    rng=np.random.default_rng(42)
    a=rng.uniform(1e6,5e6,95)
    b=a+(.123 if kind=='cancellation' else rng.uniform(1e5,1e6,95))
    frame=pd.DataFrame(dict(name=list(range(95))*2,policy=['adaptive']*95+['regular']*95,
                            lines=51,MSE=np.r_[a,b]))
    out=paired(frame,'lines',['MSE'])
    assert out.adaptive_minus_regular.item()==pytest.approx((a-b).mean(),abs=1e-10)


if __name__=='__main__':
    raise SystemExit(pytest.main(['-q',f'{__file__}::test_scale[{sys.argv[1]}]']))
