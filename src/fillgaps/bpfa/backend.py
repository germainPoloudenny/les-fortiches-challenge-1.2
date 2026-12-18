from __future__ import annotations
import numpy as np

class Backend:
    """Small NumPy/CuPy compatibility layer."""

    def __init__(self, name: str = "numpy", dtype: str = "float32"):
        self.name = name.lower()
        self.dtype_name = dtype

        if self.name == "cupy":
            try:
                import cupy as cp
            except ImportError as exc:
                raise ImportError(
                    "backend='cupy' requested but CuPy is not installed. "
                    "Install the CUDA-matched CuPy wheel or switch to backend='numpy'."
                ) from exc
            self.xp = cp
        elif self.name == "numpy":
            self.xp = np
        else:
            raise ValueError(f"Unknown backend: {name}")

        self.dtype = getattr(self.xp, dtype)

    def asarray(self, x, dtype=None):
        return self.xp.asarray(x, dtype=dtype or self.dtype)

    def to_numpy(self, x):
        if self.name == "cupy":
            return self.xp.asnumpy(x)
        return np.asarray(x)

    def seed(self, seed: int):
        self.xp.random.seed(seed)

    def synchronize(self):
        if self.name == "cupy":
            self.xp.cuda.Stream.null.synchronize()
