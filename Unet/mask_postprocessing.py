"""
MED-HOLO 3D — post-processing utilities
=========================================
Two independent quality improvements, usable whether the mask came from
Otsu or the trained U-Net:

  clean_mask()        - removes speckle noise and small false-positive
                         islands from a 2D binary mask before it goes
                         into volume construction. Classical morphology,
                         same idea used in train_unet.py's pseudo-label
                         cleanup, applied here at inference time too.

  smooth_mesh()        - Laplacian smoothing directly on the marching-
                         cubes output (vertices + faces), which reduces
                         the residual voxel-stairstepping that the
                         existing Gaussian-blur-the-volume approach in
                         main.py doesn't fully remove. Pure numpy, no
                         extra dependency (no trimesh required).

  interpolate_slices() - inserts spline-interpolated intermediate slices
                         between real slices before stacking a multi-
                         slice volume, so the z-axis isn't limited to
                         the resolution of however many slices the user
                         happened to upload. This measurably reduces the
                         "layered" look of the current multi-slice mesh
                         when slices are sparse.
"""

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, label as cc_label
from scipy.interpolate import interp1d


def clean_mask(mask: np.ndarray, min_component_size: int = 40) -> np.ndarray:
    """
    Removes speckle noise (binary_opening), fills small internal holes
    (binary_closing), and drops any connected component smaller than
    min_component_size — typically stray misclassified pixels rather
    than real anatomy. Returns a 0/255 uint8 mask, same shape as input.
    """
    binary = mask > 127

    binary = binary_opening(binary, iterations=1)
    binary = binary_closing(binary, iterations=2)

    labeled, n = cc_label(binary)
    if n > 0:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        keep = sizes >= min_component_size
        binary = keep[labeled]

    return (binary.astype(np.uint8)) * 255


def smooth_mesh(verts: np.ndarray, faces: np.ndarray, iterations: int = 3, lam: float = 0.5):
    """
    Simple uniform Laplacian smoothing: each vertex moves toward the
    average position of its face-connected neighbors, blended by `lam`.
    Repeated for `iterations` passes. This is a standard, well-known mesh
    smoothing technique (not shape-altering in a hallucinatory sense —
    it only ever averages existing neighboring geometry).

    Keep iterations modest (2-4) and lam <= 0.5 — too much smoothing will
    shrink and over-round the mesh, losing real anatomical detail.
    """
    n_verts = verts.shape[0]
    # build adjacency once
    neighbors = [set() for _ in range(n_verts)]
    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))
    neighbor_lists = [np.array(sorted(s), dtype=np.int64) if s else np.empty(0, dtype=np.int64)
                       for s in neighbors]

    smoothed = verts.copy()
    for _ in range(iterations):
        new_verts = smoothed.copy()
        for i, nbrs in enumerate(neighbor_lists):
            if nbrs.size == 0:
                continue
            avg = smoothed[nbrs].mean(axis=0)
            new_verts[i] = (1 - lam) * smoothed[i] + lam * avg
        smoothed = new_verts

    return smoothed


def interpolate_slices(masks: list, factor: int = 2) -> list:
    """
    Given an ordered list of real 2D binary masks (each 0/255, same
    shape), inserts `factor - 1` spline-interpolated intermediate masks
    between every consecutive real pair, thresholded back to binary.
    Returns the expanded list (still ordered).

    factor=2 doubles the effective z-resolution; factor=1 is a no-op.
    Requires at least 2 input masks (spline needs >=2 points along z).
    """
    if factor <= 1 or len(masks) < 2:
        return masks

    stack = np.stack([m.astype(np.float32) for m in masks], axis=0)  # (Z, H, W)
    z_real = np.arange(stack.shape[0])
    z_new = np.linspace(0, stack.shape[0] - 1, (stack.shape[0] - 1) * factor + 1)

    # linear interpolation along z per-pixel is fast and numerically stable;
    # a full cubic spline is unnecessary here since intensities are already
    # near-binary and cubic can ring/overshoot near hard edges
    interpolator = interp1d(z_real, stack, axis=0, kind="linear")
    interpolated = interpolator(z_new)

    return [(np.clip(layer, 0, 255) > 127).astype(np.uint8) * 255 for layer in interpolated]
