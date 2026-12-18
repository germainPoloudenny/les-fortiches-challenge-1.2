from __future__ import annotations
import numpy as np

def stride_from_overlap(patch_size: int, overlap: float) -> int:
    return max(1, int(round(patch_size * (1.0 - overlap))))

def patch_positions(shape, patch_size, stride):
    h, w = shape
    ys = list(range(0, h - patch_size + 1, stride))
    xs = list(range(0, w - patch_size + 1, stride))
    if ys[-1] != h - patch_size:
        ys.append(h - patch_size)
    if xs[-1] != w - patch_size:
        xs.append(w - patch_size)
    return [(y, x) for y in ys for x in xs]

def extract_patches(image, patch_size, stride, mask=None, positions=None):
    if positions is None:
        positions = patch_positions(image.shape, patch_size, stride)

    patches = np.stack([
        image[y:y+patch_size, x:x+patch_size].reshape(-1)
        for y, x in positions
    ]).astype(np.float32)

    if mask is None:
        patch_masks = np.ones_like(patches, dtype=bool)
    else:
        patch_masks = np.stack([
            mask[y:y+patch_size, x:x+patch_size].reshape(-1)
            for y, x in positions
        ]).astype(bool)

    # Remove a patch-wise DC component using observed values only.
    denom = np.maximum(patch_masks.sum(axis=1, keepdims=True), 1)
    means = (patches * patch_masks).sum(axis=1, keepdims=True) / denom
    centered = patches - means
    return centered, patch_masks, means.astype(np.float32), positions

def aggregate_patches(patches, image_shape, patch_size, positions):
    acc = np.zeros(image_shape, dtype=np.float64)
    weight = np.zeros(image_shape, dtype=np.float64)

    for patch, (y, x) in zip(patches, positions):
        p = patch.reshape(patch_size, patch_size)
        acc[y:y+patch_size, x:x+patch_size] += p
        weight[y:y+patch_size, x:x+patch_size] += 1.0

    return (acc / np.maximum(weight, 1.0)).astype(np.float32)
