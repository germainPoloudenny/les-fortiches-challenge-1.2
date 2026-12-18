import numpy as np
import pytest

from materials import texture, reconstruct_case


def test_texture():
    x = np.random.default_rng(42).normal(size=(64, 64))
    m = np.indices(x.shape)[0] % 2 == 0
    assert max(map(abs, texture(x, x, m).values())) < 1e-10
    assert texture(x, x * 2, m)["roughness_error"] == pytest.approx(1)
    with pytest.raises(ValueError):
        texture(x, x, ~np.ones_like(m))


@pytest.mark.parametrize("method", ["linear", "gp", "validated"])
def test_blind(method):
    y, x = np.indices((64, 64))
    image = np.sin(x) + np.cos(y)
    m = y % 3 == 0
    a = reconstruct_case(np.where(m, np.nan, image), m, method)
    b = reconstruct_case(np.where(m, 99999.0, image), m, method)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[0][~m], image[~m])
    if a[1] is not None:
        np.testing.assert_array_equal(a[1], b[1])


def test_pairs():
    import pandas as pd
    from surface_pairs import paired

    df = pd.DataFrame(
        [
            dict(
                group="stem_al",
                image="al",
                pattern="runs",
                method=k,
                mask_sha256="a",
                MSE=i,
                PSNR=i,
                SSIM=i,
                Pearson=i,
                bragg_error=i,
            )
            for i, k in enumerate(["linear", "gp", "validated"])
        ]
    )
    assert len(paired(df)) == 15
    with pytest.raises(ValueError):
        paired(df.iloc[:2])
    df.loc[1, "mask_sha256"] = "b"
    with pytest.raises(ValueError):
        paired(df)
