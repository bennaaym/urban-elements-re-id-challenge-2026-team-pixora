"""utils/ocr_speedlimit.py — OCR-based speed-limit number filter for Re-ID.

Speed-limit signs are unique among traffic signs: each physical instance
carries a visually distinct number (30, 50, 70, 80, 100, 120 …).  Two
speed-limit signs showing different numbers CANNOT be the same Re-ID
identity, so we can hard-filter such pairs with near-zero risk of removing
a true match.

Workflow:
  1. Run scripts/build_ocr_cache.py once on the server to create a JSON cache.
  2. Pass --ocr_speed_filter <path_to_json> to local_val.py / update.py.
  3. The filter runs AFTER the hard class filter and reranking.

Requires easyocr on the server (cache-building only):
    pip install easyocr

Cache JSON format:
    { "imageName": {"speed": 80, "conf": 0.92}, ... }
    Only 'speed_limit' images that were successfully decoded are present.
"""

import json
import numpy as np


# Valid speed-limit values (km/h) found on European roads
VALID_SPEEDS = {20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130}


def load_ocr_cache(json_path):
    """Load the OCR speed-limit cache.

    Returns:
        dict[imageName -> {"speed": int, "conf": float}]
    """
    with open(json_path) as f:
        return json.load(f)


def apply_ocr_speed_filter(dist_mat,
                            query_classes,
                            gallery_classes,
                            query_names,
                            gallery_names,
                            ocr_map,
                            conf_threshold=0.5):
    """Hard-filter speed_limit pairs with mismatched recognised speed numbers.

    Only acts on pairs where BOTH images are 'speed_limit', BOTH appear in the
    OCR cache with confidence >= conf_threshold, AND the recognised speed
    numbers differ.  All other pairs are left unchanged.

    Args:
        dist_mat:        (N_q, N_g) distance matrix (post-class-filter).
        query_classes:   list[str] of length N_q.
        gallery_classes: list[str] of length N_g.
        query_names:     list[str] of length N_q.
        gallery_names:   list[str] of length N_g.
        ocr_map:         dict from load_ocr_cache().
        conf_threshold:  float — minimum OCR confidence to apply filter
                         (default 0.5; higher than CLIP threshold because
                         OCR results are more precise when confident).

    Returns:
        (N_q, N_g) dist_mat copy with mismatched-speed pairs → 1e9.
    """
    q_cls = np.array(query_classes)
    g_cls = np.array(gallery_classes)

    speed_q = q_cls == "trafficsignal"
    speed_g = g_cls == "trafficsignal"
    both_speed = speed_q[:, None] & speed_g[None, :]

    if not both_speed.any():
        print("[OCR-speed] No trafficsignal-trafficsignal pairs — filter skipped.")
        return dist_mat

    q_speeds = np.array([ocr_map.get(n, {}).get("speed", -1) for n in query_names],
                        dtype=np.int32)
    q_confs  = np.array([ocr_map.get(n, {}).get("conf",  0.0) for n in query_names],
                        dtype=np.float32)
    g_speeds = np.array([ocr_map.get(n, {}).get("speed", -1) for n in gallery_names],
                        dtype=np.int32)
    g_confs  = np.array([ocr_map.get(n, {}).get("conf",  0.0) for n in gallery_names],
                        dtype=np.float32)

    q_conf_ok = q_confs >= conf_threshold
    g_conf_ok = g_confs >= conf_threshold
    both_confident = q_conf_ok[:, None] & g_conf_ok[None, :]

    q_valid = q_speeds >= 0
    g_valid = g_speeds >= 0
    both_valid = q_valid[:, None] & g_valid[None, :]

    speed_mismatch = q_speeds[:, None] != g_speeds[None, :]

    mask = both_speed & both_confident & both_valid & speed_mismatch

    dist_mat = dist_mat.copy()
    dist_mat[mask] = 1e9

    n_speed_speed = int(both_speed.sum())
    n_filtered    = int(mask.sum())
    n_low_conf    = int((both_speed & ~both_confident).sum())
    n_no_ocr      = int((both_speed & ~both_valid).sum())
    print(f"[OCR-speed] speed_limit pairs: {n_speed_speed}, "
          f"filtered: {n_filtered} ({100.0*n_filtered/max(n_speed_speed,1):.1f}%), "
          f"low-conf: {n_low_conf}, no-OCR: {n_no_ocr}")
    return dist_mat
