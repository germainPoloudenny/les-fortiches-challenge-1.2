from __future__ import annotations
import numpy as np
from .patches import extract_patches, aggregate_patches, stride_from_overlap

def reconstruct_image_posterior(
    image,
    observed_mask,
    sampler,
    patch_size=16,
    overlap=0.75,
    batch_size=256,
    iterations=120,
    burn_in=60,
    thin=5,
    posterior_samples=32,
    adapt_dictionary=False,
    adaptation_iterations=0,
    max_active_atoms=128,
    pi_threshold=1e-3,
):
    """
    Reconstruct a masked 2D image and propagate BPFA posterior samples through
    overlap-add aggregation.

    The final posterior mean is hard-constrained to retain measured pixels.
    """
    stride = stride_from_overlap(patch_size, overlap)

    # Critical anti-leakage rule: masked ground-truth values are physically
    # removed BEFORE patch extraction. Only observed pixels enter inference.
    observed_image = np.where(observed_mask, image, 0.0).astype(np.float32)

    centered, patch_masks, means, positions = extract_patches(
        observed_image, patch_size, stride, mask=observed_mask
    )
    n_patches = len(positions)

    # Determine actual number of samples from the first batch, then create
    # full-image accumulators for each posterior draw.
    sample_images = None
    weight = np.zeros_like(image, dtype=np.float32)

    for start in range(0, n_patches, batch_size):
        stop = min(start + batch_size, n_patches)
        batch_samples = sampler.infer_patches(
            centered[start:stop],
            patch_masks[start:stop],
            iterations=iterations,
            burn_in=burn_in,
            thin=thin,
            max_samples=posterior_samples,
            adapt_dictionary=adapt_dictionary,
            adaptation_iterations=adaptation_iterations,
            max_active_atoms=max_active_atoms,
            pi_threshold=pi_threshold,
        )
        # Restore each patch's observed DC level.
        batch_samples = batch_samples + means[start:stop][None, :, :]

        if sample_images is None:
            sample_images = np.zeros(
                (batch_samples.shape[0], *image.shape), dtype=np.float32
            )

        for local_i, global_i in enumerate(range(start, stop)):
            y, x = positions[global_i]
            for s in range(batch_samples.shape[0]):
                sample_images[s, y:y+patch_size, x:x+patch_size] += (
                    batch_samples[s, local_i].reshape(patch_size, patch_size)
                )
            weight[y:y+patch_size, x:x+patch_size] += 1.0

    sample_images /= np.maximum(weight[None, :, :], 1.0)
    sample_images = np.clip(sample_images, 0.0, 1.0)

    # Exact preservation of experimental data in EVERY posterior sample.
    sample_images[:, observed_mask] = image[observed_mask][None, :]

    mean = sample_images.mean(axis=0).astype(np.float32)
    std = sample_images.std(
        axis=0, ddof=1 if sample_images.shape[0] > 1 else 0
    ).astype(np.float32)

    # Re-apply the hard measurement constraint after floating-point reduction.
    # This guarantees bitwise identity with the measured experimental pixels.
    mean[observed_mask] = image[observed_mask]
    std[observed_mask] = 0.0

    return {
        "mean": mean,
        "std": std,
        "samples": sample_images,
        "mask": observed_mask.astype(bool),
        "patch_size": patch_size,
        "stride": stride,
    }
