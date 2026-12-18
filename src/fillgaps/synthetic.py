"""
Synthetic SPM/SICM and STEM images and time series with known ground truth.

Used for the self-contained demo / tests and to stress-test generalisation
(new seeds, lattice constants, rotations, textures never seen before).
Replace by the challenge datasets via fillgaps.io.load_image / load_stack.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift


def fractal_surface(shape, beta=3.0, rng=None, kmin=2.0):
    rng = np.random.default_rng(rng)
    h, w = shape
    ky = np.fft.fftfreq(h)[:, None] * h
    kx = np.fft.rfftfreq(w)[None, :] * w
    k = np.sqrt(kx ** 2 + ky ** 2)
    amp = 1.0 / np.maximum(k, kmin) ** (beta / 2)
    amp[0, 0] = 0
    ph = rng.standard_normal((h, w // 2 + 1)) + 1j * rng.standard_normal((h, w // 2 + 1))
    f = np.fft.irfft2(amp * ph, s=shape)
    return (f - f.mean()) / (f.std() + 1e-12)


class SPMScene:
    """Cells (soft super-ellipses with membrane texture) on a rough substrate."""

    def __init__(self, shape=(256, 256), n_cells=5, rng=0, sicm=False, bg_rough=0.25, speed=1.2):
        self.rng = np.random.default_rng(rng)
        self.shape = shape
        self.sicm = sicm
        pad = 64
        self.pad = pad
        big = (shape[0] + 2 * pad, shape[1] + 2 * pad)
        self.bg = bg_rough * fractal_surface(big, beta=3.2, rng=self.rng)
        self.tex = fractal_surface(big, beta=1.6, rng=self.rng, kmin=8)
        h, w = shape
        self.cells = []
        for _ in range(n_cells):
            self.cells.append(dict(
                c=np.array([self.rng.uniform(0.15, 0.85) * h, self.rng.uniform(0.15, 0.85) * w]),
                ax=np.array([self.rng.uniform(0.07, 0.16) * h, self.rng.uniform(0.07, 0.2) * w]),
                ang=self.rng.uniform(0, np.pi), hgt=self.rng.uniform(0.6, 1.4),
                v=self.rng.normal(0, speed, 2), om=self.rng.normal(0, 0.03),
                ph=self.rng.uniform(0, 2 * np.pi)))
        self.drift = self.rng.normal(0, 0.8, 2)
        self.tilt = self.rng.normal(0, 0.3, 2)

    def render(self, t=0.0, noise=0.01):
        h, w = self.shape
        off = self.drift * t
        bg = nd_shift(self.bg, off, order=1, mode="nearest")[self.pad:self.pad + h, self.pad:self.pad + w]
        tex = nd_shift(self.tex, off, order=1, mode="nearest")[self.pad:self.pad + h, self.pad:self.pad + w]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        z = bg + self.tilt[0] * yy / h + self.tilt[1] * xx / w
        cell_map = np.zeros(self.shape)
        for c in self.cells:
            cy, cx = c["c"] + c["v"] * t + off
            ang = c["ang"] + c["om"] * t
            breathe = 1 + 0.06 * np.sin(0.5 * t + c["ph"])
            dy, dx = yy - cy, xx - cx
            u = (np.cos(ang) * dx + np.sin(ang) * dy) / (c["ax"][1] * breathe)
            v = (-np.sin(ang) * dx + np.cos(ang) * dy) / (c["ax"][0] / breathe)
            r = (np.abs(u) ** 2.5 + np.abs(v) ** 2.5) ** (1 / 2.5)
            prof = c["hgt"] * np.clip(1 - r ** 2, 0, None) ** 0.6
            cell_map = np.maximum(cell_map, prof)
        z = z + cell_map + 0.06 * tex * (cell_map > 0.02)
        if self.sicm:   # SICM: larger effective probe -> smoother topography
            z = gaussian_filter(z, 1.5)
        z = z + noise * self.rng.standard_normal(z.shape) * (z.max() - z.min())
        return z


class STEMScene:
    """Atomic lattice (2-atom basis, Z-contrast) with vacancies and a thickness gradient."""

    def __init__(self, shape=(256, 256), a=11.0, angle=None, lattice="hex", rng=0, vacancy=0.02):
        self.rng = np.random.default_rng(rng)
        self.shape = shape
        ang = self.rng.uniform(0, np.pi / 3) if angle is None else angle
        if lattice == "hex":
            a1 = a * np.array([np.cos(ang), np.sin(ang)])
            a2 = a * np.array([np.cos(ang + np.pi / 3), np.sin(ang + np.pi / 3)])
            self.basis = [(np.zeros(2), 1.0), ((a1 + a2) / 3, 0.55)]
        else:
            a1 = a * np.array([np.cos(ang), np.sin(ang)])
            a2 = a * np.array([-np.sin(ang), np.cos(ang)])
            self.basis = [(np.zeros(2), 1.0), ((a1 + a2) / 2, 0.45)]
        self.A = np.stack([a1, a2], 1)           # columns = lattice vectors (x, y)
        self.Ainv = np.linalg.inv(self.A)
        self.sigma = a / 7.5
        self.vac_p = vacancy
        n = int(4 * max(shape) / a) + 8
        self.n = n
        self.occ = [self.rng.random((2 * n, 2 * n)) > vacancy for _ in self.basis]
        self.damage_rate = 0.004
        self.drift = self.rng.normal(0, 0.5, 2)
        self.bg = gaussian_filter(self.rng.standard_normal((shape[0] // 8 + 2, shape[1] // 8 + 2)), 2)

    def render(self, t=0.0, noise=0.03):
        h, w = self.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        px = np.stack([xx.ravel() - self.drift[1] * t, yy.ravel() - self.drift[0] * t])
        img = np.zeros(h * w)
        for (b, zc), occ in zip(self.basis, self.occ):
            if t > 0:   # beam damage: vacancies accumulate with time
                r = np.random.default_rng(int(1000 * t) + 7)
                occ &= r.random(occ.shape) > self.damage_rate
            f = self.Ainv @ (px - b[:, None])
            base = np.floor(f)
            for du in (0, 1):
                for dv in (0, 1):
                    s = base + np.array([[du], [dv]])
                    d = px - b[:, None] - self.A @ s
                    g = np.exp(-(d ** 2).sum(0) / (2 * self.sigma ** 2))
                    iu = (s[0].astype(int) + self.n) % (2 * self.n)
                    iv = (s[1].astype(int) + self.n) % (2 * self.n)
                    img += zc * g * occ[iu, iv]
        img = img.reshape(h, w)
        from scipy.ndimage import zoom
        thick = zoom(self.bg, (h / self.bg.shape[0], w / self.bg.shape[1]), order=1)[:h, :w]
        img = img * (1 + 0.15 * thick) + 0.05
        img = img + noise * self.rng.standard_normal(img.shape)
        return img


def to01(a):
    lo, hi = np.percentile(a, [0.1, 99.9])
    return np.clip((a - lo) / (hi - lo + 1e-12), 0, 1).astype(np.float32)


def make_series(kind="spm", n_frames=8, shape=(256, 256), seed=0, dt=1.0, **kw):
    scene = SPMScene(shape, rng=seed, sicm=(kind == "sicm"), **kw) if kind in ("spm", "sicm") \
        else STEMScene(shape, rng=seed, **kw)
    frames = np.stack([scene.render(i * dt) for i in range(n_frames)])
    lo, hi = np.percentile(frames, [0.1, 99.9])
    return np.clip((frames - lo) / (hi - lo), 0, 1).astype(np.float32)


def make_image(kind="spm", shape=(256, 256), seed=0, **kw):
    return make_series(kind, 1, shape, seed, **kw)[0]
