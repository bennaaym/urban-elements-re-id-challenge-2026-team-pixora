"""utils/diffusion.py — Post-processing utilities for Re-ID ranking.

Two complementary techniques that can be used independently or combined:

  1. pre_class_filter_sims  — zero out cross-class entries in the raw
     similarity matrices (q_g, q_q, g_g) *before* reranking, so that
     k-NN neighbourhoods inside the reranker are class-pure.

  2. graph_diffusion        — smooth query-to-gallery similarity scores
     by propagating them through the gallery k-NN manifold (Iscen et al.,
     "Efficient Diffusion on Region Manifolds", CVPR 2017).  Applied to
     q_g *before* CAJ / k-reciprocal reranking.

Both functions operate on SIMILARITY matrices (higher = more similar,
range roughly [-1, 1] for L2-normalised features).  The existing
reranking and class-filter steps remain downstream of both.

Usage in update.py / local_val.py::

    q_g, q_q, g_g = ... (cosine dot-products, already computed)

    # optional: clean k-NN neighbourhoods
    if args.pre_class_filter:
        q_g, q_q, g_g = pre_class_filter_sims(q_g, q_q, g_g, q_cls, g_cls)

    # optional: gallery-manifold diffusion
    if args.diffusion:
        q_g = graph_diffusion(qf, gf, g_g,
                              k=args.diff_k,
                              alpha=args.diff_alpha,
                              n_iter=args.diff_iter)

    # then pass q_g / q_q / g_g to CAJ / standard reranking as usual
"""

import numpy as np


# ─── 1. Pre-class-filter ────────────────────────────────────────────────────

def pre_class_filter_sims(q_g_sim, q_q_sim, g_g_sim, query_classes, gallery_classes):
    """Set cross-class similarities to -1 BEFORE reranking.

    This ensures the k-NN neighbourhoods used inside CAJ / k-reciprocal
    reranking are class-pure: a traffic sign will never count a pole as a
    reciprocal neighbour, eliminating cross-class contamination of the
    Jaccard-similarity computation.

    Args:
        q_g_sim: (N_q, N_g) float — query-gallery cosine similarities.
        q_q_sim: (N_q, N_q) float — query-query cosine similarities.
        g_g_sim: (N_g, N_g) float — gallery-gallery cosine similarities.
        query_classes:   list[str] of length N_q.
        gallery_classes: list[str] of length N_g.

    Returns:
        Tuple (q_g_out, q_q_out, g_g_out) — filtered copies.
        Cross-class entries are set to -1.0.
    """
    q_cls = np.array(query_classes)
    g_cls = np.array(gallery_classes)

    # query–gallery
    qg_mask = q_cls[:, None] != g_cls[None, :]
    q_g_out = q_g_sim.copy()
    q_g_out[qg_mask] = -1.0

    # gallery–gallery
    gg_mask = g_cls[:, None] != g_cls[None, :]
    g_g_out = g_g_sim.copy()
    g_g_out[gg_mask] = -1.0

    # query–query (only matters when queries span multiple classes)
    qq_mask = q_cls[:, None] != q_cls[None, :]
    q_q_out = q_q_sim.copy()
    q_q_out[qq_mask] = -1.0

    n_qg = int(qg_mask.sum())
    n_gg = int(gg_mask.sum())
    print(f"[Pre-class-filter] q_g: {n_qg}/{qg_mask.size} "
          f"({100.0 * n_qg / qg_mask.size:.1f}%) masked; "
          f"g_g: {n_gg}/{gg_mask.size} "
          f"({100.0 * n_gg / gg_mask.size:.1f}%) masked.")
    return q_g_out, q_q_out, g_g_out


# ─── 2. Graph diffusion ──────────────────────────────────────────────────────

def graph_diffusion(qf, gf, g_g_sim, k=15, alpha=0.9, n_iter=10):
    """Smooth query-gallery similarities over the gallery k-NN manifold.

    Algorithm (Iscen et al., CVPR 2017 — gallery-only diffusion variant):
      1. Build a sparse k-NN affinity graph W on the gallery (from g_g_sim).
      2. Symmetrise and row-normalise W.
      3. Iterate:  S ← alpha * W * S  +  (1-alpha) * S0
         where S is the (N_g × N_q) transposed query-gallery similarity and
         S0 is the initial cosine similarity.
      4. Return S^T  (N_q × N_g) as the diffused similarity matrix.

    scipy.sparse is used when available for O(N_g × k × N_q) per iteration
    instead of the O(N_g² × N_q) dense fallback.

    Args:
        qf:       (N_q, D) L2-normalised query features.
        gf:       (N_g, D) L2-normalised gallery features.
        g_g_sim:  (N_g, N_g) gallery cosine similarities (= gf @ gf.T).
                  Passed in so it is computed only once across the pipeline.
        k:        k-NN neighbourhood size for the gallery graph (default 15).
                  Sweep {10, 15, 20}.
        alpha:    Diffusion coefficient (default 0.9).
                  0 → no diffusion (identity).  1 → fully diffused.
                  Sweep {0.5, 0.7, 0.9}.
        n_iter:   Power iterations (default 10).  Usually converges by 10-20.

    Returns:
        (N_q, N_g) float32 diffused similarity matrix.
        Higher values = more similar (same polarity as cosine similarity).
    """
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse import diags as sp_diags
        _scipy = True
    except ImportError:
        _scipy = False

    n_g = len(gf)
    effective_k = min(k, n_g - 1)

    # ── build sparse gallery k-NN affinity ──────────────────────────────────
    A = g_g_sim.copy().astype(np.float32)
    np.fill_diagonal(A, 0.0)
    A = np.clip(A, 0.0, None)          # only positive affinities

    # Sparsify: keep top-k per row; zero the rest
    topk_cols = np.argpartition(A, -effective_k, axis=1)[:, -effective_k:]
    rows_rep  = np.repeat(np.arange(n_g), effective_k)
    cols_flat = topk_cols.ravel()
    vals_flat = A[rows_rep, cols_flat]

    if _scipy:
        W = csr_matrix((vals_flat, (rows_rep, cols_flat)),
                       shape=(n_g, n_g), dtype=np.float32)
        W = (W + W.T) / 2.0                            # symmetrise
        d     = np.asarray(W.sum(axis=1)).ravel()
        d_inv = np.where(d > 0.0, 1.0 / d, 0.0).astype(np.float32)
        W_norm = sp_diags(d_inv) @ W                   # row-normalised sparse
    else:
        # Dense fallback — correct but slow for large galleries
        W = np.zeros((n_g, n_g), dtype=np.float32)
        W[rows_rep, cols_flat] = vals_flat
        W = (W + W.T) / 2.0
        d = W.sum(axis=1, keepdims=True)
        d = np.where(d == 0.0, 1.0, d)
        W_norm = (W / d).astype(np.float32)

    # ── diffusion ────────────────────────────────────────────────────────────
    # S shape: (N_g, N_q) — gallery-major for efficient sparse × dense multiply
    S  = (qf @ gf.T).T.astype(np.float32)   # (N_g, N_q)
    S0 = S.copy()

    for _ in range(n_iter):
        if _scipy:
            S = alpha * W_norm.dot(S) + (1.0 - alpha) * S0
        else:
            S = alpha * (W_norm @ S) + (1.0 - alpha) * S0

    return S.T   # (N_q, N_g)
