"""Image / stack / mask input-output (tif, png, npy, npz, dm3/dm4, gwy-free)."""
from __future__ import annotations
from pathlib import Path
import numpy as np

IMAGE_EXT = {".tif", ".tiff", ".png", ".npy", ".npz", ".dm3", ".dm4", ".jpg", ".jpeg"}


def _read_raw(path: Path):
    s = path.suffix.lower()
    if s in {".tif", ".tiff"}:
        import tifffile
        return np.asarray(tifffile.imread(path))
    if s == ".npy":
        return np.load(path)
    if s == ".npz":
        z = np.load(path)
        key = "image" if "image" in z else list(z.keys())[0]
        return z[key]
    if s in {".dm3", ".dm4"}:
        import hyperspy.api as hs  # optional dependency
        return np.asarray(hs.load(str(path), lazy=False).data)
    from imageio.v3 import imread
    a = np.asarray(imread(path))
    if a.ndim == 3 and a.shape[-1] in (3, 4):   # RGB(A) -> gray
        a = a[..., :3].mean(-1)
    return a


def normalize(a, mode="minmax", q=(0.0, 1.0)):
    """Map to [0,1]. Returns (normalized, (lo, hi)) so values can be mapped back."""
    a = np.asarray(a, dtype=np.float64)
    lo, hi = np.nanquantile(a, q[0]), np.nanquantile(a, q[1])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32), (float(lo), float(hi))


def load_image(path, norm=True):
    """Load one 2-D image (first frame if it is a stack). float32 in [0,1] if norm."""
    a = np.squeeze(_read_raw(Path(path)))
    if a.ndim == 3:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"{path}: expected 2-D image, got shape {a.shape}")
    return normalize(a)[0] if norm else a.astype(np.float32)


def load_stack(path_or_dir, norm=True):
    """Load a time series: multi-page tif / 3-D npy, or a folder of images (sorted)."""
    p = Path(path_or_dir)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        frames = [np.squeeze(_read_raw(f)).astype(np.float64) for f in files]
        a = np.stack(frames)
    else:
        a = np.squeeze(_read_raw(p)).astype(np.float64)
        if a.ndim == 2:
            a = a[None]
    if norm:   # one common scale for the whole series (keeps temporal consistency)
        a = normalize(a)[0]
    return a.astype(np.float32)


def load_mask(path, shape=None):
    m = np.squeeze(_read_raw(Path(path)))
    m = m > (0.5 * m.max() if m.max() > 1 else 0.5)
    if shape is not None and m.shape != tuple(shape):
        raise ValueError(f"mask shape {m.shape} != image shape {shape}")
    return m


def save_array(path, a):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    s = path.suffix.lower()
    if s in {".tif", ".tiff"}:
        import tifffile
        tifffile.imwrite(path, np.asarray(a, dtype=np.float32))
    elif s == ".npy":
        np.save(path, a)
    elif s == ".png":
        from imageio.v3 import imwrite
        a = np.asarray(a)
        if a.dtype == bool:
            imwrite(path, (a * 255).astype(np.uint8))
        else:
            imwrite(path, (np.clip(a, 0, 1) * 65535).astype(np.uint16))
    else:
        raise ValueError(f"unsupported output extension {s}")
