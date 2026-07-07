"""utils/cam_norm.py — Camera-feature normalisation variants for Re-ID.

Removes systematic camera-domain bias from L2-normalised features by
subtracting per-camera (or per-camera-per-class) centroid vectors and
re-normalising.  Four modes are supported:

  joint   — centroid computed from query + gallery combined per camera.
             Standard approach; validated on Kaggle (0.17190 → 0.17323).

  split   — centroid computed from each set independently: c004 centroid
             from query features only, c001-c003 centroids from gallery only.
             Avoids any cross-set information leakage into the centroid
             estimate.  Theoretically cleaner; worth comparing to joint.

  iter    — apply joint normalisation n_iter times (default 2).  Each pass
             refines the centroid estimate on already-normalised features,
             converging to a more stable camera-invariant space.

  class   — compute one centroid per (camera × class) combination instead
             of one per camera globally.  Prevents the global centroid from
             conflating camera effects with class-specific appearance
             (e.g. traffic signs look very different from containers, so
             their camera means should be removed independently).

Usage:

    from utils.cam_norm import camera_normalize

    # joint (default, Kaggle-validated)
    qf, gf = camera_normalize(qf, gf, q_cams, g_cams)

    # split
    qf, gf = camera_normalize(qf, gf, q_cams, g_cams, mode='split')

    # iterative (2 passes)
    qf, gf = camera_normalize(qf, gf, q_cams, g_cams, mode='iter', n_iter=2)

    # class-specific (requires class labels)
    qf, gf = camera_normalize(qf, gf, q_cams, g_cams, mode='class',
                               q_cls=query_classes, g_cls=gallery_classes)
"""

import numpy as np


def _renorm(f):
    """In-place L2 re-normalisation (row-wise)."""
    norms = np.linalg.norm(f, axis=1, keepdims=True).clip(min=1e-8)
    f /= norms
    return f


def camera_normalize(qf, gf, q_cams, g_cams,
                     mode='joint', n_iter=2,
                     q_cls=None, g_cls=None):
    """Remove per-camera (or per-camera-per-class) centroid from features.

    Args:
        qf, gf:         (N_q, D) / (N_g, D) float32 L2-normalised features.
        q_cams, g_cams: camera ID arrays, length N_q / N_g.
        mode:           'joint' | 'split' | 'iter' | 'class'
        n_iter:         number of passes (only used for mode='iter', default 2).
        q_cls, g_cls:   class label lists, required for mode='class'.

    Returns:
        (qf_out, gf_out) — float32, L2-normalised, same shapes as input.
    """
    mode = mode.lower().strip()
    if mode not in ('joint', 'split', 'iter', 'class'):
        raise ValueError(f"cam_norm mode must be joint|split|iter|class, got '{mode}'")

    if mode == 'joint':
        return _joint(qf, gf, q_cams, g_cams)

    if mode == 'split':
        return _split(qf, gf, q_cams, g_cams)

    if mode == 'iter':
        return _iterative(qf, gf, q_cams, g_cams, n_iter=n_iter)

    if mode == 'class':
        if q_cls is None or g_cls is None:
            raise ValueError("mode='class' requires q_cls and g_cls arguments.")
        return _class_specific(qf, gf, q_cams, g_cams, q_cls, g_cls)


# ─── mode implementations ────────────────────────────────────────────────────

def _joint(qf, gf, q_cams, g_cams):
    """Centroid computed from query + gallery combined per camera."""
    all_f    = np.vstack([qf, gf]).copy().astype(np.float32)
    all_cams = np.concatenate([np.asarray(q_cams), np.asarray(g_cams)])
    for cam in np.unique(all_cams):
        mask = all_cams == cam
        all_f[mask] -= all_f[mask].mean(0)
    _renorm(all_f)
    n_q = len(qf)
    print(f"    [cam_norm joint] {len(np.unique(all_cams))} cameras processed.")
    return all_f[:n_q].copy(), all_f[n_q:].copy()


def _split(qf, gf, q_cams, g_cams):
    """Centroid computed independently from each set (no cross-set info)."""
    qf_out = qf.copy().astype(np.float32)
    gf_out = gf.copy().astype(np.float32)
    q_cams_a = np.asarray(q_cams)
    g_cams_a = np.asarray(g_cams)

    for cam in np.unique(q_cams_a):
        mask = q_cams_a == cam
        qf_out[mask] -= qf_out[mask].mean(0)

    for cam in np.unique(g_cams_a):
        mask = g_cams_a == cam
        gf_out[mask] -= gf_out[mask].mean(0)

    _renorm(qf_out)
    _renorm(gf_out)
    n_q_cams = len(np.unique(q_cams_a))
    n_g_cams = len(np.unique(g_cams_a))
    print(f"    [cam_norm split] query: {n_q_cams} cameras, "
          f"gallery: {n_g_cams} cameras.")
    return qf_out, gf_out


def _iterative(qf, gf, q_cams, g_cams, n_iter=2):
    """Apply joint normalisation n_iter times."""
    for i in range(n_iter):
        qf, gf = _joint(qf, gf, q_cams, g_cams)
        # suppress per-iteration print after first pass
        if i == 0:
            print(f"    [cam_norm iter] pass 1/{n_iter} done.")
        else:
            print(f"    [cam_norm iter] pass {i+1}/{n_iter} done.")
    return qf, gf


def _class_specific(qf, gf, q_cams, g_cams, q_cls, g_cls):
    """Centroid per (camera × class) combination."""
    all_f    = np.vstack([qf, gf]).copy().astype(np.float32)
    all_cams = np.concatenate([np.asarray(q_cams), np.asarray(g_cams)])
    all_cls  = np.array(list(q_cls) + list(g_cls))

    n_applied = 0
    for cam in np.unique(all_cams):
        for cls in np.unique(all_cls):
            mask = (all_cams == cam) & (all_cls == cls)
            if mask.sum() > 1:   # need at least 2 samples for a meaningful centroid
                all_f[mask] -= all_f[mask].mean(0)
                n_applied += 1

    _renorm(all_f)
    n_q = len(qf)
    print(f"    [cam_norm class] {n_applied} (camera, class) groups normalised.")
    return all_f[:n_q].copy(), all_f[n_q:].copy()
