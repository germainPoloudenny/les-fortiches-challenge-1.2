from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np

@dataclass
class BPFAState:
    dictionary: np.ndarray          # shape [P, K]
    atom_probability: np.ndarray    # shape [K]
    noise_precision: float
    alpha_s: float
    alpha_d: float
    patch_size: int
    k_max: int

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            dictionary=self.dictionary.astype(np.float32),
            atom_probability=self.atom_probability.astype(np.float32),
            noise_precision=np.float32(self.noise_precision),
            alpha_s=np.float32(self.alpha_s),
            alpha_d=np.float32(self.alpha_d),
            patch_size=np.int32(self.patch_size),
            k_max=np.int32(self.k_max),
        )

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(
            dictionary=z["dictionary"].astype(np.float32),
            atom_probability=z["atom_probability"].astype(np.float32),
            noise_precision=float(z["noise_precision"]),
            alpha_s=float(z["alpha_s"]),
            alpha_d=float(z["alpha_d"]),
            patch_size=int(z["patch_size"]),
            k_max=int(z["k_max"]),
        )
