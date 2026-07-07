import os
import csv
import torch
import torch.nn.functional as F
import argparse

import numpy as np
from config import cfg
from model import make_model
from utils.logger import setup_logger
from utils.re_ranking import re_ranking
from utils.caj_reranking import caj_re_ranking, caj_re_ranking_per_class
from utils.diffusion import graph_diffusion, pre_class_filter_sims
from utils.clip_subtype import (load_subtypes, apply_clip_subtype_filter,
                                 apply_clip_soft_reweight)
from utils.cam_norm import camera_normalize
from utils.class_dist_norm import apply_class_dist_norm
from utils.ocr_speedlimit import load_ocr_cache, apply_ocr_speed_filter
from data.build_DG_dataloader import build_reid_test_loader
from processor.part_attention_vit_processor import do_inference as do_inf_pat

#from torch.backends import cudnn

def _maybe_flip_c004(x: torch.Tensor, camids, c004_flip: bool) -> torch.Tensor:
    """Mirror-flip images whose camid == 4 along the width axis.

    1st-place trick (top-repo/ReID_ICIP/Data_Augmentation.ipynb): the c004
    vehicle drives the same route in reverse, so a horizontal flip approximately
    re-maps c004 visual scenes back into the c001-c003 spatial convention
    (left/right-mounted poles, sign-on-driver-side vs passenger-side).

    Per-camid masking is essential: this is NOT symmetric flip TTA (which
    regresses on this dataset). Only the reverse-direction images are flipped.
    """
    if not c004_flip or camids is None:
        return x
    if not torch.is_tensor(camids):
        camids_t = torch.as_tensor(camids)
    else:
        camids_t = camids
    mask = (camids_t.to(x.device) == 4)
    if not mask.any():
        return x
    out = x.clone()
    out[mask] = out[mask].flip(-1)
    return out


def _build_fused_feature(layerwise_tokens, n_layers: int, use_part_tokens: bool) -> torch.Tensor:
    """Concatenate the last `n_layers` CLS tokens, optionally with PAT part tokens.

    Args:
        layerwise_tokens: list of (B, N_tokens, C) — output of model.base()
        n_layers: trailing transformer blocks whose CLS token to fuse (>=1)
        use_part_tokens: if True, also append the 3 PAT part tokens from the
                         last block (indices 1:4), trained by the Pedal patch-
                         memory loss but discarded by default at inference.
                         Adds 3*C dims.
    """
    cls_tokens = [t[:, 0].float() for t in layerwise_tokens[-n_layers:]]
    pieces = [torch.cat(cls_tokens, dim=1)]   # (B, n_layers*C)

    if use_part_tokens:
        last = layerwise_tokens[-1]
        if last.shape[1] >= 4:
            part_tokens = last[:, 1:4].float()                    # (B, 3, C)
            pieces.append(part_tokens.reshape(part_tokens.shape[0], -1))

    return torch.cat(pieces, dim=1)


def extract_feature(model, dataloaders, num_query, c004_flip: bool = False):
    """Standard single-layer feature extraction (Phase 8 baseline).

    Args:
        c004_flip: if True, horizontally mirror every image with camid==4
                   before feeding it to the model (1st-place direction-alignment
                   trick). Gallery images (c001-c003) are untouched.
    """
    features = []
    cam_ids = []

    for data in dataloaders:
        img, a, b = data['images'], data['targets'], data['camid']
        n, c, h, w = img.size()
        cam_ids.append(b)
        ff = None
        for i in range(2):
            input_img = img.cuda()
            input_img = _maybe_flip_c004(input_img, b, c004_flip)
            outputs = model(input_img)
            f = outputs.float()
            if ff is None:
                ff = torch.zeros_like(f)
            ff = ff + f
        fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)
        ff = ff.div(fnorm.expand_as(ff))
        features.append(ff)

    features = torch.cat(features, 0)
    cam_ids = torch.cat(cam_ids, 0).numpy() if torch.is_tensor(cam_ids[0]) \
        else np.concatenate([np.array(c) for c in cam_ids])

    qf = features[:num_query]
    gf = features[num_query:]
    q_cams = cam_ids[:num_query]
    g_cams = cam_ids[num_query:]
    return qf, gf, q_cams, g_cams


def extract_feature_cls_fusion(model, dataloaders, num_query, n_layers=6,
                                c004_flip: bool = False,
                                use_part_tokens: bool = False):
    """Phase 9: Intermediate CLS token fusion for ViT-Large.

    Calls model.base() directly to obtain all 24 layerwise token tensors,
    extracts the CLS token (index 0) from each of the last n_layers blocks,
    concatenates them into a (B, n_layers * embed_dim) vector, and L2-normalises.

    No TTA is applied. Horizontal flip TTA is confirmed to hurt on this dataset
    (urban objects are asymmetric) and has been removed.

    Args:
        n_layers: number of trailing transformer blocks whose CLS tokens to fuse.
                  Sweep over {4, 6, 8, 12} per Phase 9 plan.
        c004_flip: 1st-place trick — horizontally flip every camid==4 image
                   before feature extraction so the c004 reverse-direction view
                   is re-mapped into the c001-c003 spatial convention.
        use_part_tokens: append the 3 PAT part tokens from the last layer
                         (trained by the Pedal patch-memory loss). Adds
                         3 * embed_dim dims to the descriptor.
    """
    features = []
    cam_ids = []

    model.eval()
    with torch.no_grad():
        for data in dataloaders:
            img, a, b = data['images'], data['targets'], data['camid']
            cam_ids.append(b)
            x = img.cuda()
            x = _maybe_flip_c004(x, b, c004_flip)
            # model.base returns list of (B, N_tokens, C), one per block
            layerwise_tokens = model.base(x)
            ff = _build_fused_feature(layerwise_tokens, n_layers, use_part_tokens)

            ff = F.normalize(ff, p=2, dim=1)
            features.append(ff.cpu())

    features = torch.cat(features, 0)
    cam_ids = torch.cat(cam_ids, 0).numpy() if torch.is_tensor(cam_ids[0]) \
        else np.concatenate([np.array(c) for c in cam_ids])

    qf = features[:num_query]
    gf = features[num_query:]
    q_cams = cam_ids[:num_query]
    g_cams = cam_ids[num_query:]
    return qf, gf, q_cams, g_cams


def extract_feature_tencrop(model, dataloaders, num_query, c004_flip: bool = False):
    """TenCrop TTA: upscale each image by 12.5%, extract 10 crops (4 corners
    + centre + their horizontal flips), run each through the model, and return
    the L2-normalised mean.  Corresponds to the 2nd-place team's inference
    strategy; typical gain +0.005–0.015 mAP over single-crop.

    Args:
        c004_flip: apply _maybe_flip_c004 to the full image BEFORE cropping.
    """
    features = []
    cam_ids = []

    model.eval()
    with torch.no_grad():
        for data in dataloaders:
            img, a, b = data['images'], data['targets'], data['camid']
            cam_ids.append(b)
            img = img.cuda()
            img = _maybe_flip_c004(img, b, c004_flip)

            B, C, H, W = img.shape
            H_up = int(H * 1.125)
            W_up = int(W * 1.125)
            img_up = F.interpolate(img, size=(H_up, W_up),
                                   mode='bilinear', align_corners=False)

            crops = []
            for y, x in [(0, 0),
                         (0, W_up - W),
                         (H_up - H, 0),
                         (H_up - H, W_up - W),
                         ((H_up - H) // 2, (W_up - W) // 2)]:
                crop = img_up[:, :, y:y + H, x:x + W]
                crops.append(crop)
                crops.append(crop.flip(-1))

            # (10, B, C, H, W) -> (B*10, C, H, W)
            crops = torch.stack(crops, dim=0).permute(1, 0, 2, 3, 4)
            crops = crops.reshape(B * 10, C, H, W)

            out = model(crops).float()          # (B*10, D)
            out = out.view(B, 10, -1).mean(1)   # (B, D)
            out = F.normalize(out, p=2, dim=1)
            features.append(out.cpu())

    features = torch.cat(features, 0)
    cam_ids = torch.cat(cam_ids, 0).numpy() if torch.is_tensor(cam_ids[0]) \
        else np.concatenate([np.array(c) for c in cam_ids])

    qf = features[:num_query]
    gf = features[num_query:]
    q_cams = cam_ids[:num_query]
    g_cams = cam_ids[num_query:]
    return qf, gf, q_cams, g_cams


def extract_feature_tencrop_cls_fusion(model, dataloaders, num_query, n_layers=2,
                                        c004_flip: bool = False,
                                        use_part_tokens: bool = False):
    """TenCrop TTA with CLS-fusion descriptor (Phase 9 + TenCrop).

    Same 10-crop strategy as extract_feature_tencrop but calls model.base()
    to obtain all layerwise tokens and fuses them via _build_fused_feature.
    """
    features = []
    cam_ids = []

    model.eval()
    with torch.no_grad():
        for data in dataloaders:
            img, a, b = data['images'], data['targets'], data['camid']
            cam_ids.append(b)
            img = img.cuda()
            img = _maybe_flip_c004(img, b, c004_flip)

            B, C, H, W = img.shape
            H_up = int(H * 1.125)
            W_up = int(W * 1.125)
            img_up = F.interpolate(img, size=(H_up, W_up),
                                   mode='bilinear', align_corners=False)

            crops = []
            for y, x in [(0, 0),
                         (0, W_up - W),
                         (H_up - H, 0),
                         (H_up - H, W_up - W),
                         ((H_up - H) // 2, (W_up - W) // 2)]:
                crop = img_up[:, :, y:y + H, x:x + W]
                crops.append(crop)
                crops.append(crop.flip(-1))

            # (10, B, C, H, W) -> (B*10, C, H, W)
            crops = torch.stack(crops, dim=0).permute(1, 0, 2, 3, 4)
            crops = crops.reshape(B * 10, C, H, W)

            layerwise_tokens = model.base(crops)              # list of (B*10, N, C)
            ff = _build_fused_feature(layerwise_tokens, n_layers, use_part_tokens)
            ff = ff.view(B, 10, -1).mean(1)                   # (B, D)
            ff = F.normalize(ff, p=2, dim=1)
            features.append(ff.cpu())

    features = torch.cat(features, 0)
    cam_ids = torch.cat(cam_ids, 0).numpy() if torch.is_tensor(cam_ids[0]) \
        else np.concatenate([np.array(c) for c in cam_ids])

    return features[:num_query], features[num_query:], cam_ids[:num_query], cam_ids[num_query:]


def load_class_labels(csv_path):
    """Read class labels from a *_classes.csv file in CSV row order.
    Expects columns: cameraID, imageName, Class  (header on row 0).
    Returns a list of class strings aligned to dataloader order.
    """
    classes = []
    with open(csv_path, newline='') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            classes.append(row[-1].strip())
    return classes


def load_image_names(csv_path):
    """Read imageName column from a *_classes.csv in row order.
    Used to key subtype label lookups by filename.
    """
    names = []
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            names.append(row['imageName'])
    return names


def load_subtype_labels(subtype_csv_path, ordered_image_names):
    """Load sub-type cluster IDs from a *_subtypes.csv, aligned to dataloader order.

    Args:
        subtype_csv_path:    path to query_subtypes.csv or test_subtypes.csv
                             (columns: imageName, subtype_id)
        ordered_image_names: list of imageNames in the same order as the dataloader,
                             obtained from load_image_names() on the matching classes CSV.

    Returns:
        list of int subtype_ids aligned to ordered_image_names.
        -1 for non-sign images (as written by build_sign_subtypes.py).
    """
    subtype_map = {}
    with open(subtype_csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            subtype_map[row['imageName']] = int(row['subtype_id'])
    return [subtype_map.get(name, -1) for name in ordered_image_names]


def apply_subtype_filter(dist_mat, query_classes, gallery_classes,
                         query_subtypes, gallery_subtypes):
    """Within sign-to-sign pairs, set distance to +inf for mismatched sub-types.

    Only trafficsignal<->trafficsignal pairs are touched.
    Non-sign pairs and pairs where subtype_id == -1 are untouched.

    Args:
        dist_mat:          np.ndarray (N_q, N_g)
        query_classes:     list of str, length N_q
        gallery_classes:   list of str, length N_g
        query_subtypes:    list of int, length N_q  (-1 = non-sign)
        gallery_subtypes:  list of int, length N_g  (-1 = non-sign)

    Returns:
        dist_mat with mismatched-subtype sign pairs set to 1e9
    """
    q_cls = np.array(query_classes)
    g_cls = np.array(gallery_classes)
    q_sub = np.array(query_subtypes, dtype=np.int32)
    g_sub = np.array(gallery_subtypes, dtype=np.int32)

    # Boolean masks: both query and gallery are trafficsignal
    sign_q = (q_cls == 'trafficsignal')
    sign_g = (g_cls == 'trafficsignal')
    both_sign = sign_q[:, None] & sign_g[None, :]        # (N_q, N_g)

    # Valid sub-type labels (not -1) on both sides
    valid_q = (q_sub >= 0)
    valid_g = (g_sub >= 0)
    both_valid = valid_q[:, None] & valid_g[None, :]     # (N_q, N_g)

    # Sub-type mismatch
    subtype_mismatch = q_sub[:, None] != g_sub[None, :]  # (N_q, N_g)

    mask = both_sign & both_valid & subtype_mismatch
    dist_mat = dist_mat.copy()
    dist_mat[mask] = 1e9

    n_filtered   = int(mask.sum())
    n_sign_pairs = int(both_sign.sum())
    print(f"[Subtype filter] Masked {n_filtered} / {n_sign_pairs} sign-sign pairs "
          f"({100.0 * n_filtered / max(n_sign_pairs, 1):.1f}%)")
    return dist_mat


def alpha_qe(qf: np.ndarray, gf: np.ndarray, k: int = 5, alpha: float = 3.0) -> np.ndarray:
    """Alpha Query Expansion (α-QE).

    Replaces each query feature with a weighted average of itself and its
    top-k gallery neighbors, weighted by cosine_sim^alpha, then re-normalises.

    Args:
        qf:    (N_q, D) L2-normalised query features
        gf:    (N_g, D) L2-normalised gallery features
        k:     number of top gallery neighbors (default 5; sweep {3, 5, 10})
        alpha: exponent on similarity weights (default 3.0; sweep {1, 2, 3, 5})

    Returns:
        qf_exp: (N_q, D) L2-normalised expanded query features
    """
    sim     = qf.numpy() @ gf.numpy().T              # (N_q, N_g)
    topk    = np.argsort(-sim, axis=1)[:, :k]        # (N_q, k)
    gf_np   = gf.numpy()
    qf_np   = qf.numpy().copy()

    for i in range(len(qf_np)):
        idx      = topk[i]
        weights  = sim[i, idx].clip(min=0) ** alpha  # (k,)
        qf_np[i] = qf_np[i] + (weights[:, None] * gf_np[idx]).sum(0)

    norms = np.linalg.norm(qf_np, axis=1, keepdims=True).clip(min=1e-8)
    return torch.from_numpy(qf_np / norms)


def apply_class_filter(dist_mat, query_classes, gallery_classes):
    """Set distance to +inf for query-gallery pairs with different class labels.
    This hard-filters cross-class candidates before ranking.

    Args:
        dist_mat:        np.ndarray (N_q, N_g) — re-ranked distance matrix
        query_classes:   list of str, length N_q
        gallery_classes: list of str, length N_g

    Returns:
        dist_mat with cross-class entries set to 1e9
    """
    q_cls = np.array(query_classes)    # (N_q,)
    g_cls = np.array(gallery_classes)  # (N_g,)
    mismatch = q_cls[:, None] != g_cls[None, :]  # (N_q, N_g) bool
    dist_mat = dist_mat.copy()
    dist_mat[mismatch] = 1e9
    n_filtered = int(mismatch.sum())
    print(f"[Class filter] Masked {n_filtered} / {mismatch.size} pairs "
          f"({100.0 * n_filtered / mismatch.size:.1f}%)")
    return dist_mat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReID Training")
    parser.add_argument(
        "--config_file",
        default="config/UrbanElementsReID_test.yml",
        help="path to config file",
        type=str,
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument(
        "--track",
        default="./models/submission.txt",
        help="output submission .txt path (Kaggle); matching _submission.csv is also written",
        type=str,
    )
    parser.add_argument(
        "--n_layers", default=0, type=int,
        help="Phase 9: number of trailing ViT blocks whose CLS tokens to fuse. "
             "0 = standard single-layer extraction (Phase 8). "
             "Sweep over {4, 6, 8, 12} per Phase 9 plan."
    )
    parser.add_argument(
        "--c004_flip", default=0, type=int,
        help="1st-place trick: horizontally mirror every camid==4 image before "
             "feature extraction so the c004 reverse-direction view is re-mapped "
             "into the c001-c003 spatial convention. Per-camid masking — only "
             "c004 is flipped. 1=enabled, 0=disabled (default)."
    )
    parser.add_argument(
        "--use_part_tokens", default=0, type=int,
        help="Append the 3 PAT part tokens from the last layer to the CLS-fusion "
             "descriptor (Pedal patch-memory loss; trained but discarded by "
             "default at inference). Adds 3*embed_dim dims. Only effective when "
             "--n_layers > 0. 1=enabled, 0=disabled (default)."
    )
    parser.add_argument(
        "--ten_crop", default=0, type=int,
        help="TenCrop TTA: upscale each image by 12.5%% then average features "
             "over 10 crops (4 corners + centre + their H-flips). "
             "1=enabled, 0=disabled (default). "
             "Works with n_layers>0 (CLS fusion) and n_layers==0 (standard). "
             "2nd-place team inference strategy."
    )
    parser.add_argument(
        "--use_subtype_filter", default=0, type=int,
        help="DEPRECATED — DINOv2-K-means subtype filter never moved Kaggle mAP "
             "in prior runs (closed dead-end, see PLAN.md §6). Kept only for "
             "back-compat reproduction; do not enable in new experiments."
    )
    parser.add_argument(
        "--reranking", default="standard", choices=["caj", "standard"],
        help="Re-ranking method: 'standard' = k-reciprocal (Zhong et al. 2017, default), "
             "'caj' = camera-aware Jaccard (Specker et al.)."
    )
    parser.add_argument(
        "--per_class_reranking", default=0, type=int,
        help="Per-class re-ranking: 1=run CAJ separately within each class so that "
             "k-NN neighbourhoods are structurally class-pure (no cross-class "
             "contamination of the Jaccard similarity computation). "
             "Only effective when --reranking caj is also set. "
             "0=disabled (default)."
    )
    parser.add_argument(
        "--caj_k1_intra", default=3, type=int,
        help="CAJ: k1 for same-camera reciprocal neighbours (default: 3)."
    )
    parser.add_argument(
        "--caj_k1_inter", default=30, type=int,
        help="CAJ: k1 for cross-camera reciprocal neighbours (default: 30). "
             "2nd-place team used ~60; larger values sample a richer Jaccard graph."
    )
    parser.add_argument(
        "--caj_k2", default=5, type=int,
        help="CAJ: second-pass neighbourhood size (default: 5)."
    )
    parser.add_argument(
        "--caj_lambda", default=0.1, type=float,
        help="CAJ: blend weight between Jaccard and cosine distance (default: 0.1). "
             "0=pure Jaccard, 1=pure cosine."
    )
    # P0.3: feature caching. Lets us iterate on reranking / class-filter / subtype
    # hyperparameters without paying the ~minutes cost of ViT-L extraction each
    # time. The cache stores qf, gf, q_cams, g_cams together; both flags can be
    # combined (load -> re-rank -> overwrite).
    parser.add_argument(
        "--save_features_path", default="", type=str,
        help="If set, save extracted query+gallery features to this path (.npz). "
             "Skipped if --load_features_path is set and the load succeeds."
    )
    parser.add_argument(
        "--load_features_path", default="", type=str,
        help="If set and the file exists, load qf/gf/q_cams/g_cams from this "
             "path (.npz) and skip feature extraction entirely. Useful for "
             "fast iteration on re-ranking or class-filter hyperparameters."
    )
    parser.add_argument(
        "--aqe", default=0, type=int,
        help="Alpha Query Expansion: 1=enabled, 0=disabled (default). "
             "Expands each query feature with a weighted average of its top-k "
             "gallery neighbors before re-ranking. Typical gain: +0.005-0.015."
    )
    parser.add_argument(
        "--aqe_k", default=5, type=int,
        help="AQE: number of top gallery neighbors to use (default: 5)."
    )
    parser.add_argument(
        "--aqe_alpha", default=3.0, type=float,
        help="AQE: similarity weighting exponent (default: 3.0). "
             "Higher = trust top-1 neighbor more, ignore weaker matches."
    )
    parser.add_argument(
        "--cam_norm_mode", default="off",
        choices=["off", "joint", "split", "iter", "class"],
        help="Camera-feature normalisation mode. "
             "off=disabled (default). "
             "joint=centroid from q+g combined (Kaggle-validated +0.00133). "
             "split=q-centroid from queries only, g-centroid from gallery only. "
             "iter=apply joint n_iter times (see --cam_norm_iters). "
             "class=per-(camera×class) centroid."
    )
    parser.add_argument(
        "--cam_norm_iters", default=2, type=int,
        help="Number of passes for cam_norm_mode=iter (default 2)."
    )
    parser.add_argument(
        "--pre_class_filter", default=0, type=int,
        help="Pre-class-filter: set cross-class similarities to -1 BEFORE "
             "reranking so that k-NN neighbourhoods are class-pure. "
             "1=enabled, 0=disabled (default). "
             "The post-reranking class filter still runs regardless."
    )
    parser.add_argument(
        "--diffusion", default=0, type=int,
        help="Gallery-manifold diffusion: smooth query-gallery similarities "
             "over the gallery k-NN graph BEFORE reranking. "
             "1=enabled, 0=disabled (default)."
    )
    parser.add_argument(
        "--diff_k", default=15, type=int,
        help="Diffusion: gallery k-NN neighbourhood size (default 15). "
             "Sweep {10, 15, 20}."
    )
    parser.add_argument(
        "--diff_alpha", default=0.9, type=float,
        help="Diffusion: propagation coefficient (default 0.9). "
             "0=no diffusion, 1=fully diffused. Sweep {0.5, 0.7, 0.9}."
    )
    parser.add_argument(
        "--diff_iter", default=10, type=int,
        help="Diffusion: number of power iterations (default 10)."
    )
    parser.add_argument(
        "--clip_subtype_filter", default="", type=str,
        help="Path to sign_subtypes.json built by scripts/build_clip_subtypes.py. "
             "When set, hard-filters trafficsignal pairs with mismatched CLIP "
             "sub-types AFTER the main class filter. "
             "Default: '' (disabled). "
             "Example: Urban2026/sign_subtypes.json"
    )
    parser.add_argument(
        "--clip_conf_threshold", default=0.4, type=float,
        help="Minimum CLIP confidence for hard sub-type filtering (default 0.4)."
    )
    # ── Soft CLIP re-weighting ────────────────────────────────────────────────
    parser.add_argument(
        "--clip_soft_alpha", default=0.0, type=float,
        help="Soft CLIP sub-type penalty alpha (default 0 = disabled). "
             "Multiplies sign-sign distance by (1 + alpha × mismatch_conf). "
             "Requires --clip_subtype_filter to provide the subtype cache. "
             "Recommended range: 0.3–1.0."
    )
    parser.add_argument(
        "--clip_soft_conf_threshold", default=0.3, type=float,
        help="Min CLIP confidence for soft re-weighting (default 0.3)."
    )
    # ── Per-class distance normalisation ─────────────────────────────────────
    parser.add_argument(
        "--class_dist_norm", default=0, type=int,
        help="Z-score normalise within-class distance sub-matrices after class filter. "
             "1=enabled, 0=disabled (default)."
    )
    # ── OCR speed-limit filter ────────────────────────────────────────────────
    parser.add_argument(
        "--ocr_speed_filter", default="", type=str,
        help="Path to speed_ocr.json from scripts/build_ocr_cache.py. "
             "Hard-filters speed_limit pairs with mismatched speed numbers. "
             "Default: '' (disabled)."
    )
    parser.add_argument(
        "--ocr_conf_threshold", default=0.5, type=float,
        help="Min OCR confidence for speed-limit filtering (default 0.5)."
    )
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    output_dir = os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("PAT", output_dir, if_train=False)
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            logger.info(config_str)
    logger.info("Running with config:\n{}".format(cfg))

    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    # P0.3: short-circuit if a feature cache is provided AND exists. Loader and
    # model are still needed for class-filter image-name lookup later, so we
    # build the loader regardless but skip the model when loading from cache.
    cache_hit = bool(args.load_features_path) and os.path.exists(args.load_features_path)

    if not cache_hit:
        model = make_model(cfg, cfg.MODEL.NAME, 0, 0, 0)
        model.load_param(cfg.TEST.WEIGHT)

    for testname in cfg.DATASETS.TEST:
        val_loader, num_query = build_reid_test_loader(cfg, testname)
        if not cache_hit:
            do_inf_pat(cfg, model, val_loader, num_query)

    if cache_hit:
        print(f"[P0.3] Loading cached features from {args.load_features_path}")
        z = np.load(args.load_features_path)
        qf, gf = z["qf"], z["gf"]
        q_cams, g_cams = z["q_cams"], z["g_cams"]
        if qf.shape[0] != num_query:
            raise RuntimeError(
                f"Cached qf has {qf.shape[0]} queries but loader expects "
                f"{num_query}. Probably a different dataset — discard cache.")
    else:
        with torch.no_grad():
            c004_flip = bool(args.c004_flip)
            use_part_tokens = bool(args.use_part_tokens)
            if c004_flip:
                print("[c004 flip] Mirroring camid==4 images horizontally at test time.")
            if args.ten_crop:
                if args.n_layers > 0:
                    fused_dim = args.n_layers * 1024 + (3 * 1024 if use_part_tokens else 0)
                    extra = " + 3 part tokens" if use_part_tokens else ""
                    print(f"[TenCrop+CLS] 10-crop TTA with last {args.n_layers} blocks{extra} "
                          f"(feature dim = {fused_dim})")
                    qf, gf, q_cams, g_cams = extract_feature_tencrop_cls_fusion(
                        model, val_loader, num_query,
                        n_layers=args.n_layers,
                        c004_flip=c004_flip,
                        use_part_tokens=use_part_tokens)
                else:
                    print("[TenCrop TTA] Upscale 12.5% + 10-crop feature averaging ...")
                    qf, gf, q_cams, g_cams = extract_feature_tencrop(
                        model, val_loader, num_query, c004_flip=c004_flip)
            elif args.n_layers > 0:
                fused_dim = args.n_layers * 1024 + (3 * 1024 if use_part_tokens else 0)
                extra = " + 3 part tokens" if use_part_tokens else ""
                print(f"[Phase 9] CLS fusion with last {args.n_layers} blocks{extra} "
                      f"(feature dim = {fused_dim})")
                qf, gf, q_cams, g_cams = extract_feature_cls_fusion(
                    model, val_loader, num_query,
                    n_layers=args.n_layers,
                    c004_flip=c004_flip,
                    use_part_tokens=use_part_tokens)
            else:
                if use_part_tokens:
                    print("[warn] --use_part_tokens has no effect when --n_layers==0; "
                          "ignoring (single-layer pooled feature is used).")
                qf, gf, q_cams, g_cams = extract_feature(
                    model, val_loader, num_query, c004_flip=c004_flip)
        qf = qf.cpu().numpy()
        gf = gf.cpu().numpy()

    # legacy artefacts kept for backwards compatibility with any downstream
    # scripts that read ./qf.npy / ./gf.npy directly.
    np.save("./qf.npy", qf)
    np.save("./gf.npy", gf)

    if args.save_features_path and not cache_hit:
        os.makedirs(os.path.dirname(args.save_features_path) or ".", exist_ok=True)
        np.savez(args.save_features_path,
                 qf=qf, gf=gf,
                 q_cams=np.asarray(q_cams), g_cams=np.asarray(g_cams))
        print(f"[P0.3] Saved features to {args.save_features_path}")

    # ── Alpha Query Expansion (optional) ─────────────────────────────────────
    if args.aqe:
        print(f"[AQE] Expanding query features: k={args.aqe_k}, alpha={args.aqe_alpha} ...")
        qf_t = torch.from_numpy(qf) if isinstance(qf, np.ndarray) else qf
        gf_t = torch.from_numpy(gf) if isinstance(gf, np.ndarray) else gf
        qf_t = alpha_qe(qf_t, gf_t, k=args.aqe_k, alpha=args.aqe_alpha)
        qf = qf_t.numpy()
        print(f"[AQE] Done. Query features expanded and re-normalised.")

    # ── Camera-feature normalisation (optional) ───────────────────────────────
    if args.cam_norm_mode != "off":
        print(f"[CamNorm] mode={args.cam_norm_mode} ...")
        cn_kwargs = dict(mode=args.cam_norm_mode, n_iter=args.cam_norm_iters)
        if args.cam_norm_mode == "class":
            # class labels already loaded below — load them early here
            _qcp = os.path.join(cfg.DATASETS.ROOT_DIR, 'query_classes.csv')
            _gcp = os.path.join(cfg.DATASETS.ROOT_DIR, 'test_classes.csv')
            _q_cls_early = load_class_labels(_qcp)
            _g_cls_early = load_class_labels(_gcp)
            cn_kwargs['q_cls'] = _q_cls_early
            cn_kwargs['g_cls'] = _g_cls_early
        qf, gf = camera_normalize(qf, gf, q_cams, g_cams, **cn_kwargs)
        print("[CamNorm] Done.")

    q_g_dist = np.dot(qf, np.transpose(gf))
    q_q_dist = np.dot(qf, np.transpose(qf))
    g_g_dist = np.dot(gf, np.transpose(gf))

    # ── Load class labels (needed for pre_class_filter and/or post filter) ───
    query_classes_path   = os.path.join(cfg.DATASETS.ROOT_DIR, 'query_classes.csv')
    gallery_classes_path = os.path.join(cfg.DATASETS.ROOT_DIR, 'test_classes.csv')
    query_image_names   = load_image_names(query_classes_path)
    gallery_image_names = load_image_names(gallery_classes_path)
    query_classes   = load_class_labels(query_classes_path)
    gallery_classes = load_class_labels(gallery_classes_path)

    # ── Pre-class-filter (optional) ─────────────────────────────────────────
    # Set cross-class similarities to -1 so k-NN neighbourhoods inside the
    # reranker are class-pure.  The post-reranking filter still runs.
    if args.pre_class_filter:
        print("[Pre-class-filter] Filtering similarity matrices before reranking ...")
        q_g_dist, q_q_dist, g_g_dist = pre_class_filter_sims(
            q_g_dist, q_q_dist, g_g_dist, query_classes, gallery_classes)

    # ── Gallery-manifold diffusion (optional) ───────────────────────────────
    # Smooth query-gallery similarities over the gallery k-NN graph before
    # passing to the reranker.  Replaces q_g_dist with the diffused version.
    if args.diffusion:
        print(f"[Diffusion] Gallery manifold diffusion "
              f"(k={args.diff_k}, alpha={args.diff_alpha}, "
              f"n_iter={args.diff_iter}) ...")
        q_g_dist = graph_diffusion(qf, gf, g_g_dist,
                                   k=args.diff_k,
                                   alpha=args.diff_alpha,
                                   n_iter=args.diff_iter)
        print("[Diffusion] Done.")

    # Re-ranking: switch between standard k-reciprocal and CAJ via --reranking flag.
    # Per-class CAJ runs the reranker independently within each class so that
    # k-NN neighbourhoods are structurally class-pure.
    if args.reranking == "caj" and args.per_class_reranking:
        print(f"[Per-class CAJ] Running per-class camera-aware Jaccard re-ranking "
              f"(k1_intra={args.caj_k1_intra}, k1_inter={args.caj_k1_inter}, "
              f"k2={args.caj_k2}, lambda={args.caj_lambda}) ...")
        re_rank_dist = caj_re_ranking_per_class(
            q_g_dist, q_q_dist, g_g_dist,
            q_cams=q_cams, g_cams=g_cams,
            query_classes=query_classes, gallery_classes=gallery_classes,
            k1_intra=args.caj_k1_intra, k1_inter=args.caj_k1_inter,
            k2=args.caj_k2, lambda_value=args.caj_lambda)
    elif args.reranking == "caj":
        print(f"[CAJ] Running camera-aware Jaccard re-ranking "
              f"(k1_intra={args.caj_k1_intra}, k1_inter={args.caj_k1_inter}, "
              f"k2={args.caj_k2}, lambda={args.caj_lambda}) ...")
        re_rank_dist = caj_re_ranking(
            q_g_dist, q_q_dist, g_g_dist,
            query_cam_ids=q_cams, gallery_cam_ids=g_cams,
            k1_intra=args.caj_k1_intra, k1_inter=args.caj_k1_inter,
            k2=args.caj_k2, lambda_value=args.caj_lambda)
    else:
        print("[Standard] Running k-reciprocal re-ranking (k1=20, k2=6, lambda=0.3) ...")
        re_rank_dist = re_ranking(
            q_g_dist, q_q_dist, g_g_dist,
            k1=20, k2=6, lambda_value=0.3)

    # Task 1.1 — Hard class filtering (post-reranking, always on)
    re_rank_dist = apply_class_filter(re_rank_dist, query_classes, gallery_classes)

    # ── Per-class distance normalisation (optional) ───────────────────────────
    if args.class_dist_norm:
        print("[ClassDistNorm] Z-score normalising per-class sub-matrices ...")
        re_rank_dist = apply_class_dist_norm(re_rank_dist, query_classes, gallery_classes)

    # ── CLIP sign sub-type hard filter (optional) ─────────────────────────────
    if args.clip_subtype_filter:
        print(f"[CLIP-subtype hard] Loading cache from {args.clip_subtype_filter} ...")
        subtype_map = load_subtypes(args.clip_subtype_filter)
        re_rank_dist = apply_clip_subtype_filter(
            re_rank_dist,
            query_classes, gallery_classes,
            query_image_names, gallery_image_names,
            subtype_map,
            conf_threshold=args.clip_conf_threshold)

    # ── CLIP sign sub-type soft re-weighting (optional) ───────────────────────
    if args.clip_soft_alpha > 0:
        if args.clip_subtype_filter:
            print(f"[CLIP-subtype soft] alpha={args.clip_soft_alpha} ...")
            subtype_map = load_subtypes(args.clip_subtype_filter)
            re_rank_dist = apply_clip_soft_reweight(
                re_rank_dist,
                query_classes, gallery_classes,
                query_image_names, gallery_image_names,
                subtype_map,
                alpha=args.clip_soft_alpha,
                conf_threshold=args.clip_soft_conf_threshold)
        else:
            print("[CLIP-subtype soft] --clip_subtype_filter path required — skipped.")

    # ── OCR speed-limit hard filter (optional) ────────────────────────────────
    if args.ocr_speed_filter:
        if not os.path.exists(args.ocr_speed_filter):
            print(f"[OCR-speed] Cache not found at {args.ocr_speed_filter} — "
                  f"run scripts/build_ocr_cache.py first. Skipping.")
        else:
            print(f"[OCR-speed] Loading cache from {args.ocr_speed_filter} ...")
            ocr_map = load_ocr_cache(args.ocr_speed_filter)
            re_rank_dist = apply_ocr_speed_filter(
                re_rank_dist,
                query_classes, gallery_classes,
                query_image_names, gallery_image_names,
                ocr_map, conf_threshold=args.ocr_conf_threshold)

    # P0.2.g: subtype filter is closed dead-end (see PLAN.md §6). Kept behind the
    # opt-in flag for reproduction of legacy runs only — emits a loud warning so
    # nobody accidentally re-enables it in new experiments.
    if args.use_subtype_filter:
        print("[WARN] --use_subtype_filter=1 is DEPRECATED (closed dead-end, "
              "PLAN.md §6). Proceeding only because it was explicitly requested.")
        query_subtypes_path   = os.path.join(cfg.DATASETS.ROOT_DIR, 'query_subtypes.csv')
        gallery_subtypes_path = os.path.join(cfg.DATASETS.ROOT_DIR, 'test_subtypes.csv')
        if os.path.exists(query_subtypes_path) and os.path.exists(gallery_subtypes_path):
            query_subtypes   = load_subtype_labels(query_subtypes_path,   query_image_names)
            gallery_subtypes = load_subtype_labels(gallery_subtypes_path, gallery_image_names)
            re_rank_dist = apply_subtype_filter(re_rank_dist,
                                                query_classes, gallery_classes,
                                                query_subtypes, gallery_subtypes)
        else:
            print("[WARN] --use_subtype_filter=1 but subtype CSVs not found. "
                  "Run build_sign_subtypes.py first. Skipping subtype filter.")

    indices = np.argsort(re_rank_dist, axis=1)[:, :100]

    m, n = indices.shape
    # # print('m: {}  n: {}'.format(m, n))
    with open(args.track, 'wb') as f_w:
        for i in range(m):
            write_line = indices[i] + 1
            write_line = ' '.join(map(str, write_line.tolist())) + '\n'
            f_w.write(write_line.encode())


    lista_nombres = ["{:06d}.jpg".format(i) for i in range(1, len(indices) + 1)]
    output_path = args.track.split(".txt")[0] + "_submission.csv"

    with open(output_path, 'w', newline='') as archivo_csv:
        csv_writter = csv.writer(archivo_csv)
        csv_writter.writerow(['imageName', 'Corresponding Indexes'])
        for numero, track in zip(lista_nombres, indices):
            track_str = ' '.join(map(str, track + 1))
            csv_writter.writerow([numero, track_str])
