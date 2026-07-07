"""
Camera-Aware Jaccard (CAJ) Re-ranking.

Based on: k-reciprocal re-ranking (Zhong et al., CVPR 2017) extended with
camera-aware k1 values.  Uses a smaller k1 for intra-camera pairs (same camera
records the same object → over-counting in the Jaccard neighbourhood distorts
the metric) and a larger k1 for inter-camera pairs.

Parameters proven in the 2025 Urban Elements ReID challenge (2nd-place team):
    k1_intra = 3   (tight neighbourhood for same-camera gallery pairs)
    k1_inter = 30  (broader neighbourhood for cross-camera pairs)
    k2       = 5   (query expansion neighbours)
    lambda   = 0.1 (weight of original cosine distance)

Note: in this dataset all queries are from c004 and all gallery images are from
c001–c003, so every query–gallery pair is always inter-camera and uses k1_inter.
The intra-camera k1 only affects gallery–gallery self-similarity computation.
"""

import numpy as np


def caj_re_ranking_per_class(q_g_dist, q_q_dist, g_g_dist,
                              q_cams, g_cams,
                              query_classes, gallery_classes,
                              k1_intra=3, k1_inter=30, k2=5, lambda_value=0.1):
    """Per-class Camera-Aware Jaccard re-ranking.

    Runs CAJ independently within each class so that k-NN neighbourhoods are
    structurally class-pure — no cross-class contamination of the Jaccard
    similarity computation.  Cross-class pairs remain at 1e9 (the downstream
    class filter sets them to 1e9 anyway).

    Args:
        q_g_dist:        np.ndarray (N_q, N_g) — cosine similarity (higher = closer)
        q_q_dist:        np.ndarray (N_q, N_q)
        g_g_dist:        np.ndarray (N_g, N_g)
        q_cams:          array-like (N_q,) — integer camera IDs for queries
        g_cams:          array-like (N_g,) — integer camera IDs for gallery
        query_classes:   list of str, length N_q
        gallery_classes: list of str, length N_g
        k1_intra, k1_inter, k2, lambda_value: CAJ hyperparameters

    Returns:
        final_dist: np.ndarray (N_q, N_g) — per-class re-ranked distance matrix.
                    Cross-class pairs are left at 1e9.
    """
    q_cls = np.array(query_classes)
    g_cls = np.array(gallery_classes)
    q_cams = np.asarray(q_cams)
    g_cams = np.asarray(g_cams)

    # Initialise with 1e9; cross-class pairs stay at 1e9
    result = np.full((len(q_cls), len(g_cls)), 1e9, dtype=np.float32)

    for cls in np.unique(q_cls):
        qi = np.where(q_cls == cls)[0]
        gi = np.where(g_cls == cls)[0]
        if len(qi) == 0 or len(gi) == 0:
            print(f"[Per-class CAJ] Skipping class '{cls}' "
                  f"(qi={len(qi)}, gi={len(gi)})")
            continue

        result[np.ix_(qi, gi)] = caj_re_ranking(
            q_g_dist[np.ix_(qi, gi)],
            q_q_dist[np.ix_(qi, qi)],
            g_g_dist[np.ix_(gi, gi)],
            query_cam_ids=q_cams[qi],
            gallery_cam_ids=g_cams[gi],
            k1_intra=k1_intra, k1_inter=k1_inter,
            k2=k2, lambda_value=lambda_value)

        print(f"[Per-class CAJ] '{cls}': {len(qi)} queries × {len(gi)} gallery")

    return result


def _caj_k_reciprocal_neigh(initial_rank, i, all_cams, k1_intra, k1_inter):
    """Return camera-aware k-reciprocal neighbours of item i.

    Forward pass  : take the top k1_inter nearest neighbours of i.
    Backward check: neighbour j is kept only if i falls within j's top
                    k1_intra (when same camera) or k1_inter (cross-camera)
                    nearest neighbours.
    """
    cam_i = all_cams[i]
    forward = initial_rank[i, :k1_inter + 1]   # top k1_inter NNs of i

    # Build a set for O(1) membership tests on backward arrays
    backward_sets = {}  # cache: j -> set of j's top-k1 neighbours
    ri = []
    for j in forward:
        cam_j = all_cams[j]
        k1_back = k1_intra if cam_j == cam_i else k1_inter
        if j not in backward_sets:
            backward_sets[j] = set(initial_rank[j, :k1_back + 1].tolist())
        if i in backward_sets[j]:
            ri.append(j)

    return np.array(ri, dtype=np.int32)


def caj_re_ranking(q_g_dist, q_q_dist, g_g_dist,
                   query_cam_ids, gallery_cam_ids,
                   k1_intra=3, k1_inter=30, k2=5, lambda_value=0.1):
    """Camera-Aware Jaccard re-ranking.

    Args:
        q_g_dist:         np.ndarray (N_q, N_g)  cosine similarity (higher = closer)
        q_q_dist:         np.ndarray (N_q, N_q)
        g_g_dist:         np.ndarray (N_g, N_g)
        query_cam_ids:    array-like (N_q,)  integer camera IDs for queries
        gallery_cam_ids:  array-like (N_g,)  integer camera IDs for gallery
        k1_intra:         k1 for same-camera pairs (default 3)
        k1_inter:         k1 for cross-camera pairs (default 30)
        k2:               query-expansion neighbourhood (default 5)
        lambda_value:     weight of original cosine distance (default 0.1)

    Returns:
        final_dist: np.ndarray (N_q, N_g) — re-ranked distance (lower = closer)
    """
    query_num = q_g_dist.shape[0]
    gallery_num = q_g_dist.shape[1]
    all_num = query_num + gallery_num

    # ------------------------------------------------------------------ #
    # 1. Build the combined (query+gallery) × (query+gallery) distance    #
    # ------------------------------------------------------------------ #
    original_dist = np.concatenate(
        [np.concatenate([q_q_dist, q_g_dist], axis=1),
         np.concatenate([q_g_dist.T, g_g_dist], axis=1)],
        axis=0)
    # Convert cosine similarity to squared Euclidean-like distance
    original_dist = 2. - 2. * original_dist
    original_dist = np.power(original_dist, 2).astype(np.float32)
    original_dist = np.transpose(
        1. * original_dist / (np.max(original_dist, axis=0) + 1e-9))

    # ------------------------------------------------------------------ #
    # 2. Camera IDs for the combined pool                                  #
    # ------------------------------------------------------------------ #
    all_cams = np.array(list(query_cam_ids) + list(gallery_cam_ids), dtype=np.int32)

    # ------------------------------------------------------------------ #
    # 3. Sorted neighbour indices (need k1_inter + 1 columns)             #
    # ------------------------------------------------------------------ #
    initial_rank = np.argpartition(
        original_dist, range(1, k1_inter + 1)).astype(np.int32)

    # ------------------------------------------------------------------ #
    # 4. Camera-aware k-reciprocal encoding                               #
    # ------------------------------------------------------------------ #
    V = np.zeros((all_num, all_num), dtype=np.float32)

    for i in range(all_num):
        # Camera-aware k-reciprocal neighbours
        k_reciprocal_index = _caj_k_reciprocal_neigh(
            initial_rank, i, all_cams, k1_intra, k1_inter)
        k_reciprocal_expansion_index = k_reciprocal_index

        # Half-neighbourhood expansion (same 2/3 overlap condition as standard)
        for j in k_reciprocal_index:
            half_k1_intra = max(1, int(np.around(k1_intra / 2)))
            half_k1_inter = max(1, int(np.around(k1_inter / 2)))
            candidate_k_recip = _caj_k_reciprocal_neigh(
                initial_rank, j, all_cams, half_k1_intra, half_k1_inter)
            overlap = np.intersect1d(candidate_k_recip, k_reciprocal_index)
            if len(overlap) > 2.0 / 3.0 * len(candidate_k_recip):
                k_reciprocal_expansion_index = np.append(
                    k_reciprocal_expansion_index, candidate_k_recip)

        k_reciprocal_expansion_index = np.unique(k_reciprocal_expansion_index)
        weight = np.exp(-original_dist[i, k_reciprocal_expansion_index])
        total = np.sum(weight)
        V[i, k_reciprocal_expansion_index] = weight / (total + 1e-9)

    # ------------------------------------------------------------------ #
    # 5. Query expansion (k2 nearest neighbours)                          #
    # ------------------------------------------------------------------ #
    original_dist = original_dist[:query_num, :]   # keep only query rows
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe
        del V_qe

    del initial_rank

    # ------------------------------------------------------------------ #
    # 6. Jaccard distance via inverted index                              #
    # ------------------------------------------------------------------ #
    invIndex = [np.where(V[:, i] != 0)[0] for i in range(all_num)]

    jaccard_dist = np.zeros((query_num, all_num), dtype=np.float32)
    for i in range(query_num):
        temp_min = np.zeros(all_num, dtype=np.float32)
        indNonZero = np.where(V[i, :] != 0)[0]
        for j in range(len(indNonZero)):
            feat_idx = indNonZero[j]
            rows = invIndex[feat_idx]
            temp_min[rows] += np.minimum(V[i, feat_idx], V[rows, feat_idx])
        jaccard_dist[i] = 1.0 - temp_min / (2.0 - temp_min + 1e-9)

    # ------------------------------------------------------------------ #
    # 7. Final distance = Jaccard + lambda * original cosine distance     #
    # ------------------------------------------------------------------ #
    final_dist = (jaccard_dist * (1.0 - lambda_value)
                  + original_dist * lambda_value)
    final_dist = final_dist[:query_num, query_num:]   # (N_q, N_g)
    return final_dist
