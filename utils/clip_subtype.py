"""utils/clip_subtype.py — CLIP-based traffic-sign sub-type hard filter.

After the main class filter ensures cross-class pairs are blocked,
this filter refines WITHIN the 'trafficsignal' class: a circular no-entry
sign and a triangular warning sign can never be the same Re-ID identity,
so pairs with mismatched CLIP sub-types are set to +infinity.

A confidence threshold (default 0.4) prevents over-filtering when CLIP
is uncertain about the sign category (e.g. partially-occluded or blurry).

Workflow:
    1. Run scripts/build_clip_subtypes.py once to create the JSON cache.
    2. Pass --clip_subtype_filter <path_to_json> to local_val.py / update.py.
    3. The filter runs AFTER the main class filter and reranking.
"""

import json

import numpy as np


def load_subtypes(json_path):
    """Load the CLIP subtype cache.

    Returns:
        dict[imageName -> {"subtype_id": int, "label": str, "conf": float}]
        Non-trafficsignal images are simply absent from this dict.
    """
    with open(json_path) as f:
        return json.load(f)


def apply_clip_subtype_filter(dist_mat,
                               query_classes,
                               gallery_classes,
                               query_names,
                               gallery_names,
                               subtype_map,
                               conf_threshold=0.4):
    """Hard-filter sign-vs-sign pairs with mismatched CLIP sub-types.

    Only acts on pairs where BOTH the query and gallery image are
    'trafficsignal' AND both have CLIP confidence >= conf_threshold.
    Everything else is left unchanged.

    Args:
        dist_mat:        (N_q, N_g) distance matrix (post-reranking).
        query_classes:   list[str] of length N_q — class label per query.
        gallery_classes: list[str] of length N_g — class label per gallery.
        query_names:     list[str] of length N_q — imageName per query.
        gallery_names:   list[str] of length N_g — imageName per gallery.
        subtype_map:     dict from load_subtypes().
        conf_threshold:  float — minimum CLIP confidence to apply filter.
                         Pairs where either image is below this are skipped.

    Returns:
        (N_q, N_g) dist_mat copy with mismatched sub-type sign pairs → 1e9.
    """
    q_cls = np.array(query_classes)
    g_cls = np.array(gallery_classes)

    # Only trafficsignal-vs-trafficsignal pairs are in scope
    sign_q = q_cls == "trafficsignal"
    sign_g = g_cls == "trafficsignal"
    both_sign = sign_q[:, None] & sign_g[None, :]   # (N_q, N_g)

    if not both_sign.any():
        print("[CLIP-subtype] No sign-sign pairs found — filter skipped.")
        return dist_mat

    # Per-image: subtype_id and confidence (-1 = not in cache or non-sign)
    def _get(names, idx):
        entry = subtype_map.get(names[idx])
        if entry is None:
            return -1, 0.0
        return entry["subtype_id"], entry["conf"]

    q_sids  = np.array([subtype_map.get(n, {}).get("subtype_id", -1) for n in query_names],
                       dtype=np.int32)
    q_confs = np.array([subtype_map.get(n, {}).get("conf", 0.0) for n in query_names],
                       dtype=np.float32)
    g_sids  = np.array([subtype_map.get(n, {}).get("subtype_id", -1) for n in gallery_names],
                       dtype=np.int32)
    g_confs = np.array([subtype_map.get(n, {}).get("conf", 0.0) for n in gallery_names],
                       dtype=np.float32)

    # Confidence masks: both sides must be above threshold
    q_conf_ok = q_confs >= conf_threshold        # (N_q,)
    g_conf_ok = g_confs >= conf_threshold        # (N_g,)
    both_confident = q_conf_ok[:, None] & g_conf_ok[None, :]  # (N_q, N_g)

    # Sub-type mismatch (valid labels only — -1 means unknown, skip)
    q_valid = q_sids >= 0
    g_valid = g_sids >= 0
    both_valid = q_valid[:, None] & g_valid[None, :]

    subtype_mismatch = q_sids[:, None] != g_sids[None, :]

    # Final filter mask: sign pair + both confident + both valid + mismatch
    mask = both_sign & both_confident & both_valid & subtype_mismatch

    dist_mat = dist_mat.copy()
    dist_mat[mask] = 1e9

    n_sign_sign  = int(both_sign.sum())
    n_filtered   = int(mask.sum())
    n_low_conf   = int((both_sign & ~both_confident).sum())
    print(f"[CLIP-subtype hard] sign-sign pairs: {n_sign_sign}, "
          f"filtered: {n_filtered} ({100.0*n_filtered/max(n_sign_sign,1):.1f}%), "
          f"skipped (low-conf): {n_low_conf}")
    return dist_mat


def apply_clip_soft_reweight(dist_mat,
                              query_classes,
                              gallery_classes,
                              query_names,
                              gallery_names,
                              subtype_map,
                              alpha=0.5,
                              conf_threshold=0.3):
    """Soft CLIP sub-type re-weighting: multiply distance by (1 + α × mismatch_conf).

    Instead of hard-blocking mismatched sign sub-types (which caused false
    negatives when CLIP mis-classified an image), this applies a *soft*
    multiplicative penalty.  The penalty is proportional to the confidence
    that the pair truly are different sub-types, so uncertain cases are
    penalised gently while high-confidence mismatches receive a larger push.

    Penalty formula for a sign pair (q, g):
        mismatch_conf = min(conf_q, conf_g)  if subtypes differ else 0
        new_dist      = old_dist × (1 + alpha × mismatch_conf)

    Only sign-vs-sign pairs are touched; everything else is left unchanged.

    Args:
        dist_mat:        (N_q, N_g) distance matrix (post-reranking).
        query_classes:   list[str] of length N_q.
        gallery_classes: list[str] of length N_g.
        query_names:     list[str] of length N_q.
        gallery_names:   list[str] of length N_g.
        subtype_map:     dict from load_subtypes().
        alpha:           penalty strength (default 0.5).
                         0 = no effect; 1 = doubles distance at full confidence.
        conf_threshold:  float — minimum per-image CLIP confidence to apply any
                         penalty (default 0.3; lower than hard-filter default to
                         catch more borderline cases with a soft touch).

    Returns:
        (N_q, N_g) dist_mat copy with soft-penalised sign-sign distances.
    """
    q_cls = np.array(query_classes)
    g_cls = np.array(gallery_classes)

    sign_q = q_cls == "trafficsignal"
    sign_g = g_cls == "trafficsignal"
    both_sign = sign_q[:, None] & sign_g[None, :]

    if not both_sign.any():
        print("[CLIP-subtype soft] No sign-sign pairs found — skipped.")
        return dist_mat

    q_sids  = np.array([subtype_map.get(n, {}).get("subtype_id", -1) for n in query_names],
                       dtype=np.int32)
    q_confs = np.array([subtype_map.get(n, {}).get("conf", 0.0) for n in query_names],
                       dtype=np.float32)
    g_sids  = np.array([subtype_map.get(n, {}).get("subtype_id", -1) for n in gallery_names],
                       dtype=np.int32)
    g_confs = np.array([subtype_map.get(n, {}).get("conf", 0.0) for n in gallery_names],
                       dtype=np.float32)

    # Mismatch penalty: min(conf_q, conf_g) when subtypes differ, else 0
    mismatch = (q_sids[:, None] != g_sids[None, :]) & \
               (q_sids[:, None] >= 0) & (g_sids[None, :] >= 0)
    conf_floor = np.maximum(q_confs[:, None], 0) * 0   # zero array, broadcast shape
    min_conf = np.minimum(q_confs[:, None], g_confs[None, :])   # (N_q, N_g)

    # Apply threshold: if either side is below conf_threshold, skip the pair
    both_above = (q_confs[:, None] >= conf_threshold) & (g_confs[None, :] >= conf_threshold)

    penalty_conf = np.where(mismatch & both_sign & both_above, min_conf, 0.0)

    dist_mat = dist_mat.copy()
    dist_mat *= (1.0 + alpha * penalty_conf)

    n_sign_sign = int(both_sign.sum())
    n_penalised = int((penalty_conf > 0).sum())
    print(f"[CLIP-subtype soft] sign-sign pairs: {n_sign_sign}, "
          f"penalised: {n_penalised} ({100.0*n_penalised/max(n_sign_sign,1):.1f}%), "
          f"alpha={alpha}")
    return dist_mat
