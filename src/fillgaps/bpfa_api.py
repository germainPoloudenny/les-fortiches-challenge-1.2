"""
Thin adapter around the original BPFA-TEM code (fillgaps/bpfa/*, unchanged maths):
a learned Beta-Process dictionary prior, kept as an alternative to the
training-free GP. Useful when a large set of clean images of the SAME kind of
sample is available (e.g. one STEM material system).
"""
from __future__ import annotations
import numpy as np
from .bpfa.model import BPFAState
from .bpfa.sampler import BPFASampler
from .bpfa.reconstruction import reconstruct_image_posterior
from .bpfa.patches import extract_patches, patch_positions, stride_from_overlap


def train_bpfa(images, patch_size=8, k_max=128, iterations=150, batch_size=512,
               per_image=400, overlap=0.75, seed=42, backend="numpy", verbose=True):
    rng = np.random.default_rng(seed)
    stride = stride_from_overlap(patch_size, overlap)
    pool = []
    for img in images:
        pos = patch_positions(img.shape, patch_size, stride)
        sel = [pos[i] for i in rng.choice(len(pos), size=min(per_image, len(pos)), replace=False)]
        p, _, _, _ = extract_patches(img, patch_size, stride, mask=None, positions=sel)
        pool.append(p)
    patches = np.concatenate(pool)
    sampler = BPFASampler(k_max=k_max, beta_a=8.0, backend=backend, seed=seed)
    cb = (lambda r: print(f"[bpfa {r['iteration']:4d}] active={r['active_atoms']} rmse={r['batch_rmse']:.4f}")) \
        if verbose else None
    state, hist = sampler.fit_global(patches, iterations=iterations, batch_size=batch_size,
                                     progress_callback=cb)
    return state


def bpfa_reconstruct(y, mask, state, n_samples=16, seed=0, overlap=0.75, iterations=60,
                     burn_in=30, backend="numpy"):
    if state is None:
        raise ValueError("method='bpfa' needs a trained state (fillgaps train-bpfa ...)")
    if isinstance(state, str):
        state = BPFAState.load(state)
    sampler = BPFASampler(k_max=state.k_max, backend=backend, seed=seed)
    sampler.set_state(state)
    out = reconstruct_image_posterior(
        y, mask, sampler, patch_size=state.patch_size, overlap=overlap, batch_size=1024,
        iterations=iterations, burn_in=burn_in, thin=max(1, (iterations - burn_in) // n_samples),
        posterior_samples=n_samples, max_active_atoms=min(128, state.k_max))
    return dict(mean=out["mean"], std=out["std"], samples=out["samples"],
                info=dict(patch_size=state.patch_size))
