"""utils/class_dist_norm.py — Per-class distance-matrix z-score normalisation.

Traffic signs (and other manufactured objects) are hard for Re-ID because all
instances look nearly identical by design.  The result is a very narrow,
compressed range of within-class distances: tiny absolute differences separate
the correct match from the nearest impostor, making re-ranking nearly random.

Z-score normalising each per-class distance sub-matrix spreads those distances
and gives the re-ranker a cleaner signal.  Cross-class entries are already set
to 1e9 by the hard class filter, so normalisation is only applied to the
within-class block.

Must be called AFTER the hard class filter so sentinel values are in place.
"""

import numpy as np


def apply_class_dist_norm(dist_mat, query_classes, gallery_classes):
    """Z-score normalise the distance sub-matrix for each class independently.

    For every class C:
      1. Extract the rows where query ∈ C and cols where gallery ∈ C.
      2. Compute mean and std of finite (non-sentinel) values.
      3. Replace those values with (v - mean) / std.
      4. Sentinel values (≥ 1e8) are not touched.

    The result preserves the relative ordering within each class while
    equating the dynamic range across classes.

    Args:
        dist_mat:        (N_q, N_g) distance matrix (post hard-class-filter).
        query_classes:   list[str] of length N_q.
        gallery_classes: list[str] of length N_g.

    Returns:
        (N_q, N_g) float32 copy with per-class z-scored distances.
        Cross-class sentinel values are preserved unchanged.
    """
    dist = dist_mat.copy().astype(np.float32)
    q_cls = np.array(query_classes)
    g_cls = np.array(gallery_classes)
    SENTINEL = 1e8   # values >= this are cross-class sentinels

    n_normalised = 0
    for cls in np.unique(q_cls):
        q_mask = np.where(q_cls == cls)[0]
        g_mask = np.where(g_cls == cls)[0]
        if len(q_mask) == 0 or len(g_mask) == 0:
            continue

        sub = dist[np.ix_(q_mask, g_mask)]
        finite = sub < SENTINEL
        n_finite = int(finite.sum())
        if n_finite < 4:       # need enough samples for meaningful statistics
            continue

        mu  = float(sub[finite].mean())
        std = float(sub[finite].std())
        if std < 1e-8:
            continue

        sub[finite] = (sub[finite] - mu) / std
        dist[np.ix_(q_mask, g_mask)] = sub
        n_normalised += 1

    unique_q_cls = sorted(set(query_classes))
    print(f"[ClassDistNorm] Normalised {n_normalised}/{len(unique_q_cls)} "
          f"class sub-matrices.")
    return dist
