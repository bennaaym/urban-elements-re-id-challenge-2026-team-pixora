import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import cfg
from model import make_model
from utils.metrics import eval_func
from utils.caj_reranking import caj_re_ranking, caj_re_ranking_per_class
from utils.re_ranking import re_ranking
from utils.diffusion import graph_diffusion, pre_class_filter_sims
from utils.clip_subtype import (load_subtypes, apply_clip_subtype_filter,
                                 apply_clip_soft_reweight)
from utils.cam_norm import camera_normalize as _camera_normalize_fn
from utils.class_dist_norm import apply_class_dist_norm
from utils.ocr_speedlimit import load_ocr_cache, apply_ocr_speed_filter


# ─── Super-resolution helper ────────────────────────────────────────────────

def _build_sr_fn(scale: int):
    """Return a PIL Image → PIL Image SR function for the given scale (2 or 4).

    Priority:
      1. Real-ESRGAN (best quality) — requires: pip install realesrgan basicsr
         Weights are auto-downloaded to CWD on first use.
      2. PIL LANCZOS (zero-install fallback) — still benefits from the
         upscale → resize-back pipeline (anti-aliased sharpening effect).

    Strategy A is used: upscale to scale×H × scale×W, then the existing
    torchvision Resize in the DataLoader brings it back to infer_shape.
    The model input size is therefore unchanged.
    """
    model_name  = f'RealESRGAN_x{scale}plus'
    weights_url = (
        'https://github.com/xinntao/Real-ESRGAN/releases/download/'
        + ('v0.1.0/' if scale == 4 else 'v0.2.1/')
        + f'{model_name}.pth'
    )
    weights_path = f'{model_name}.pth'

    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        import urllib.request

        if not os.path.exists(weights_path):
            print(f'[SR] Downloading {model_name} weights ...')
            urllib.request.urlretrieve(weights_url, weights_path)
            print(f'[SR] Weights saved → {weights_path}')

        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=scale)
        use_half = torch.cuda.is_available()
        upsampler = RealESRGANer(
            scale=scale, model_path=weights_path, model=model,
            tile=0, tile_pad=10, pre_pad=0, half=use_half,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        )
        print(f'[SR] Real-ESRGAN x{scale} ready  (fp16={use_half})')

        def _fn_esrgan(img: Image.Image) -> Image.Image:
            import numpy as np
            arr = np.array(img.convert('RGB'))
            out, _ = upsampler.enhance(arr, outscale=scale)
            return Image.fromarray(out)

        return _fn_esrgan

    except ImportError:
        print(f'[SR] realesrgan not installed — using PIL LANCZOS x{scale} fallback')
    except Exception as exc:
        print(f'[SR] Real-ESRGAN failed ({exc}) — using PIL LANCZOS x{scale} fallback')

    def _fn_pil(img: Image.Image) -> Image.Image:
        w, h = img.size
        return img.resize((w * scale, h * scale), Image.LANCZOS)

    return _fn_pil


# ─── Alpha Query Expansion (AQE) ────────────────────────────────────────────

def _alpha_qe(qf: np.ndarray, gf: np.ndarray, k: int = 5, alpha: float = 3.0) -> np.ndarray:
    """Alpha Query Expansion (α-QE).

    For each query q, finds its top-k gallery neighbors, weights their features
    by sim(q, g_i)^alpha, and averages with the query feature:

        q_exp = L2_norm( q + Σ_i  sim(q, g_i)^alpha * g_i )

    The expanded query is then used for all downstream retrieval.

    References:
        Radenović et al., "Fine-tuning CNN Image Retrieval with No Human Annotation" TPAMI 2019.
        Chum et al., "Total Recall II: Query Expansion Revisited" CVPR 2011.

    Args:
        qf:    (N_q, D) L2-normalised query features
        gf:    (N_g, D) L2-normalised gallery features
        k:     number of top gallery neighbors to include in expansion
        alpha: similarity weighting exponent (higher = trust top neighbors more)
               alpha=3 is a standard default; sweep {1, 2, 3, 5} locally.

    Returns:
        qf_exp: (N_q, D) L2-normalised expanded query features
    """
    # cosine similarity: (N_q, N_g)
    sim = qf @ gf.T

    # top-k gallery indices per query (descending similarity)
    topk_idx = np.argsort(-sim, axis=1)[:, :k]   # (N_q, k)

    qf_exp = qf.copy()
    for i in range(len(qf)):
        idx   = topk_idx[i]                       # (k,)
        sims  = sim[i, idx].clip(min=0)           # (k,)  — clamp negatives
        weights = sims ** alpha                    # (k,)
        expansion = (weights[:, None] * gf[idx]).sum(0)   # (D,)
        qf_exp[i] = qf[i] + expansion

    # re-L2-normalise
    norms = np.linalg.norm(qf_exp, axis=1, keepdims=True).clip(min=1e-8)
    return qf_exp / norms


# ─── Kaggle calibration ─────────────────────────────────────────────────────

def _predict_kaggle(raw_mAP_pct: float, calib_str: str):
    """Fit a linear model (raw_mAP% → Kaggle score) from calibration pairs.

    calib_str format: "raw_mAP1:kaggle1,raw_mAP2:kaggle2,..."
    Returns (predicted_score, slope, intercept) or None if not enough points.
    """
    if not calib_str.strip():
        return None
    pairs = []
    for item in calib_str.strip().split(','):
        item = item.strip()
        if not item:
            continue
        x_str, y_str = item.split(':')
        pairs.append((float(x_str), float(y_str)))
    if len(pairs) < 2:
        return None
    xs = np.array([p[0] for p in pairs], dtype=float)
    ys = np.array([p[1] for p in pairs], dtype=float)
    A  = np.column_stack([xs, np.ones_like(xs)])
    coeffs, *_ = np.linalg.lstsq(A, ys, rcond=None)
    a, b = coeffs
    pred = a * raw_mAP_pct + b
    return pred, a, b, pairs


# ─── Dataset ────────────────────────────────────────────────────────────────

class _ImageList(Dataset):
    """Minimal dataset: list of (image_name, pid, camid) + a transform."""

    def __init__(self, records, img_dir, transform, sr_fn=None):
        self.records   = records      # [(name, pid, camid), ...]
        self.img_dir   = img_dir
        self.transform = transform
        self.sr_fn     = sr_fn        # optional PIL→PIL super-resolution function

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        name, pid, camid = self.records[idx]
        img = Image.open(os.path.join(self.img_dir, name)).convert('RGB')
        if self.sr_fn is not None:
            img = self.sr_fn(img)   # upscale; torchvision Resize below brings it back
        return self.transform(img), pid, camid


# ─── CSV helpers ────────────────────────────────────────────────────────────

def _parse_train_csv(train_csv_path, include_uam_gallery=True):
    """Return query_records, gallery_records, name_to_class dict.

    Always uses:
      uamq_* → query            (517 images, camera c004)
      uamt_* → gallery          (1791 images, cameras c001-c003)

    When include_uam_gallery=True (default):
      uam_*  → also added to gallery as distractors (+6387 images).
      This brings the gallery to ~8178 images, making retrieval harder and
      closer to the real test (928 query / 2844 gallery) in two ways:
        1. Gallery cameras c001-c003 match the real gallery cameras exactly.
        2. Larger, harder gallery → mAP values correlate better with Kaggle.

    Real test distribution for reference:
      Query  : 928  images  — c004 only
      Gallery: 2844 images  — c001(943) + c002(945) + c003(956)
    Current local distribution:
      Query  : 517  images  — c004 only               (same camera ✓)
      Gallery: 1791 images  — c001+c002+c003 balanced (same cameras ✓)
      + uam_ : 6387 images  — c001+c002+c003           (when enabled)
    """
    query, gallery, name2cls = [], [], {}
    with open(train_csv_path, newline='') as f:
        for row in csv.DictReader(f):
            name  = row['imageName'].strip()
            pid   = int(row['Corresponding Indexes'].strip())
            camid = int(row['cameraID'].strip()[1:])   # 'c001' -> 1
            cls   = row['Class'].strip()
            name2cls[name] = cls
            if name.startswith('uamq_'):
                query.append((name, pid, camid))
            elif name.startswith('uamt_'):
                gallery.append((name, pid, camid))
            elif include_uam_gallery and name.startswith('uam_'):
                gallery.append((name, pid, camid))
    return query, gallery, name2cls


# ─── Feature extraction ─────────────────────────────────────────────────────

def _maybe_flip_c004(x: torch.Tensor, camids, c004_flip: bool) -> torch.Tensor:
    """Mirror-flip images whose camid == 4 along the width axis.

    Mirrors the same trick implemented in update.py — the c004 vehicle drives
    the route in reverse, so flipping its frames re-aligns the spatial
    convention with c001-c003. Per-camid masking; no other camera is touched.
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


def _extract(model, loader, n_layers, c004_flip: bool = False,
             use_part_tokens: bool = False):
    """Return (feats: np.ndarray [N,D], pids: np.ndarray, camids: np.ndarray).

    Args:
        n_layers: trailing CLS tokens to fuse (0 = standard single-layer pool)
        c004_flip: horizontally flip images with camid==4 before extraction
                   (1st-place direction-alignment trick).
        use_part_tokens: append the 3 PAT part tokens from the last layer
                         to the fused descriptor. Only effective when
                         n_layers > 0.
    """
    model.eval()
    all_feats, all_pids, all_cams = [], [], []
    with torch.no_grad():
        for imgs, pids, camids in loader:
            imgs = imgs.cuda()
            imgs = _maybe_flip_c004(imgs, camids, c004_flip)
            if n_layers > 0:
                layerwise = model.base(imgs)
                cls = [t[:, 0].float() for t in layerwise[-n_layers:]]
                pieces = [torch.cat(cls, dim=1)]
                if use_part_tokens and layerwise[-1].shape[1] >= 4:
                    parts = layerwise[-1][:, 1:4].float()
                    pieces.append(parts.reshape(parts.shape[0], -1))
                feat = F.normalize(torch.cat(pieces, dim=1), p=2, dim=1)
            else:
                feat = F.normalize(model(imgs).float(), p=2, dim=1)
            all_feats.append(feat.cpu())
            all_pids.extend(pids.tolist() if torch.is_tensor(pids) else list(pids))
            all_cams.extend(camids.tolist() if torch.is_tensor(camids) else list(camids))
    return (torch.cat(all_feats, 0).numpy(),
            np.array(all_pids, dtype=np.int64),
            np.array(all_cams, dtype=np.int64))


# ─── Class filter ────────────────────────────────────────────────────────────

def _class_filter(dist, q_cls, g_cls):
    q = np.array(q_cls)
    g = np.array(g_cls)
    mask = q[:, None] != g[None, :]
    dist = dist.copy()
    dist[mask] = 1e9
    pct = 100.0 * mask.sum() / mask.size
    print(f"  [class-filter] masked {mask.sum()} / {mask.size} pairs ({pct:.1f}%)")
    return dist


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Local mAP@100 evaluation on UAM query/gallery split")
    parser.add_argument('--checkpoint',  required=True,
                        help='Path to .pth checkpoint')
    parser.add_argument('--n_layers',    type=int, default=2,
                        help='CLS fusion layers (default: 2, same as best submission)')
    parser.add_argument('--c004_flip', action='store_true',
                        help='1st-place trick: horizontally mirror every camid==4 '
                             'image before feature extraction so the c004 reverse-'
                             'direction view is re-mapped into the c001-c003 spatial '
                             'convention. Per-camid masking — only c004 is flipped.')
    parser.add_argument('--use_part_tokens', action='store_true',
                        help='Append the 3 PAT part tokens from the last layer to '
                             'the CLS-fusion descriptor (Pedal patch-memory loss; '
                             'trained but discarded by default at inference). Only '
                             'effective when --n_layers > 0.')
    parser.add_argument('--reranking',   default='caj',
                        choices=['caj', 'standard'],
                        help='Re-ranking method (default: caj)')
    parser.add_argument('--per_class_reranking', action='store_true',
                        help='Run CAJ independently within each class so that '
                             'k-NN neighbourhoods are structurally class-pure '
                             '(no cross-class contamination). Only effective '
                             'when --reranking caj is also set.')
    # ── CAJ-specific parameters (ignored when --reranking standard) ───────────
    parser.add_argument('--caj_k1_intra', type=int,   default=3,
                        help='k1 for same-camera pairs in CAJ (default: 3)')
    parser.add_argument('--caj_k1_inter', type=int,   default=30,
                        help='k1 for cross-camera pairs in CAJ (default: 30)')
    parser.add_argument('--caj_k2',       type=int,   default=5,
                        help='k2 (second reranking pass) in CAJ (default: 5)')
    parser.add_argument('--caj_lambda',   type=float, default=0.1,
                        help='lambda blending weight in CAJ (default: 0.1)')
    parser.add_argument('--infer_shape', default='320,192',
                        help='H,W for inference (default: 320,192)')
    parser.add_argument('--load_shape',  default='',
                        help='H,W the checkpoint was trained at; triggers '
                             'pos_embed interpolation. Default = infer_shape.')
    parser.add_argument('--batch_size',  type=int, default=32)
    parser.add_argument('--data_root',   default='./Urban2026')
    parser.add_argument('--config_file', default='config/UrbanElementsReID_test.yml')
    parser.add_argument('--no_uam_gallery', action='store_true',
                        help='Exclude uam_ training images from gallery. '
                             'Default (off): include them as distractors to '
                             'create a harder, more realistic gallery.')
    parser.add_argument('--sr', action='store_true',
                        help='Apply super-resolution before feature extraction. '
                             'Uses Real-ESRGAN if installed, PIL LANCZOS otherwise. '
                             'Images are upscaled then resized back to infer_shape.')
    parser.add_argument('--sr_scale', type=int, default=2, choices=[2, 4],
                        help='SR upscaling factor: 2 (default) or 4')
    parser.add_argument('--calibration', default='',
                        help='Comma-separated "rawmAP%%:kaggle" pairs for a '
                             'linear Kaggle-score predictor.  Each pair uses '
                             'the raw_mAP@100 percent value and the actual '
                             'Kaggle score for that checkpoint.  '
                             'Example: --calibration "73.01:0.17190,31.65:0.13550"')
    # ── Alpha Query Expansion (AQE) ──────────────────────────────────────────
    parser.add_argument('--aqe', action='store_true',
                        help='Apply Alpha Query Expansion before re-ranking. '
                             'Replaces each query feature with a weighted average '
                             'of itself + top-k gallery neighbors (sim^alpha). '
                             'Typical gain: +0.5-1.5pp on raw mAP. '
                             'Test locally before burning a Kaggle slot.')
    parser.add_argument('--aqe_k', type=int, default=5,
                        help='AQE: number of top gallery neighbors to include '
                             '(default: 5; sweep {3, 5, 10})')
    parser.add_argument('--aqe_alpha', type=float, default=3.0,
                        help='AQE: similarity weighting exponent '
                             '(default: 3.0; sweep {1, 2, 3, 5})')
    parser.add_argument('--pre_class_filter', action='store_true',
                        help='Set cross-class similarities to -1 BEFORE reranking '
                             'so k-NN neighbourhoods inside the reranker are '
                             'class-pure.  Post-reranking class filter still runs.')
    parser.add_argument('--diffusion', action='store_true',
                        help='Apply gallery-manifold diffusion to query-gallery '
                             'similarities BEFORE reranking (Iscen et al., CVPR 2017).')
    parser.add_argument('--diff_k', type=int, default=15,
                        help='Diffusion: gallery k-NN size (default 15). '
                             'Sweep {10, 15, 20}.')
    parser.add_argument('--diff_alpha', type=float, default=0.9,
                        help='Diffusion: propagation coefficient (default 0.9). '
                             'Sweep {0.5, 0.7, 0.9}.')
    parser.add_argument('--diff_iter', type=int, default=10,
                        help='Diffusion: power iterations (default 10).')
    parser.add_argument('--cam_norm_mode', default='off',
                        choices=['off', 'joint', 'split', 'iter', 'class'],
                        help='Camera normalisation mode. '
                             'off=disabled (default). '
                             'joint=centroid from q+g combined (Kaggle-validated). '
                             'split=q-centroid from queries only, g from gallery only. '
                             'iter=apply joint n_iter times (see --cam_norm_iters). '
                             'class=per-(camera×class) centroid.')
    parser.add_argument('--cam_norm_iters', type=int, default=2,
                        help='Passes for cam_norm_mode=iter (default 2).')
    parser.add_argument('--clip_subtype_filter', default='', type=str,
                        help='Path to sign_subtypes.json built by '
                             'scripts/build_clip_subtypes.py. When set, '
                             'hard-filters trafficsignal pairs with mismatched '
                             'CLIP sub-types AFTER the main class filter. '
                             'Default: empty (disabled). '
                             'Example: Urban2026/sign_subtypes.json')
    parser.add_argument('--clip_conf_threshold', type=float, default=0.4,
                        help='Min CLIP confidence for hard sub-type filtering (default 0.4).')
    # ── Soft CLIP re-weighting ────────────────────────────────────────────────
    parser.add_argument('--clip_soft_alpha', type=float, default=0.0,
                        help='Soft CLIP sub-type penalty alpha (default 0 = disabled). '
                             'Multiplies sign-sign distance by (1 + alpha × mismatch_conf). '
                             'Safer alternative to hard filter. Recommended range: 0.3–1.0.')
    parser.add_argument('--clip_soft_conf_threshold', type=float, default=0.3,
                        help='Min CLIP confidence for soft re-weighting (default 0.3).')
    # ── Per-class distance normalisation ─────────────────────────────────────
    parser.add_argument('--class_dist_norm', action='store_true',
                        help='Z-score normalise within-class distance sub-matrices '
                             'AFTER the hard class filter. Helps classes with '
                             'compressed distances (e.g. trafficsignal).')
    # ── OCR speed-limit filter ────────────────────────────────────────────────
    parser.add_argument('--ocr_speed_filter', default='', type=str,
                        help='Path to speed_ocr.json built by scripts/build_ocr_cache.py. '
                             'Hard-filters speed_limit pairs with mismatched speed numbers. '
                             'Default: empty (disabled).')
    parser.add_argument('--ocr_conf_threshold', type=float, default=0.5,
                        help='Min OCR confidence for speed-limit filtering (default 0.5).')
    args = parser.parse_args()

    # ── Config ──────────────────────────────────────────────────────────────
    cfg.merge_from_file(args.config_file)
    ih, iw = map(int, args.infer_shape.split(','))
    lh, lw = map(int, (args.load_shape or args.infer_shape).split(','))
    cfg.merge_from_list([
        'INPUT.SIZE_TRAIN',      f'[{ih}, {iw}]',
        'INPUT.SIZE_TEST',       f'[{ih}, {iw}]',
        'MODEL.LOAD_SIZE_TRAIN', f'[{lh}, {lw}]',
        'TEST.WEIGHT',           args.checkpoint,
    ])
    cfg.freeze()
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.MODEL.DEVICE_ID

    # ── Data ────────────────────────────────────────────────────────────────
    train_csv = os.path.join(args.data_root, 'train_classes.csv')
    img_dir   = os.path.join(args.data_root, 'image_train')
    include_uam = not args.no_uam_gallery
    q_recs, g_recs, name2cls = _parse_train_csv(train_csv,
                                                 include_uam_gallery=include_uam)
    g_src = "uamt_ + uam_ distractors" if include_uam else "uamt_ only"
    print(f"Query  : {len(q_recs):5d} images  (uamq_, camera c004)")
    print(f"Gallery: {len(g_recs):5d} images  ({g_src}, cameras c001-c003)")
    print(f"  [real test: query=928 / gallery=2844 for reference]")

    tfm = transforms.Compose([
        transforms.Resize((ih, iw), interpolation=3),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    # Build SR function once; shared between query and gallery loaders.
    # When --sr is set, each image is upscaled (Real-ESRGAN or LANCZOS) before
    # the Resize above brings it back to infer_shape — model input is unchanged.
    sr_fn = _build_sr_fn(args.sr_scale) if args.sr else None
    if sr_fn is not None:
        # SR is CPU-bound per image; keep num_workers=0 to avoid pickling the
        # ESRGAN model across worker processes (causes CUDA re-init errors).
        sr_workers = 0
    else:
        sr_workers = 4

    q_loader = DataLoader(_ImageList(q_recs, img_dir, tfm, sr_fn=sr_fn),
                          batch_size=args.batch_size, shuffle=False,
                          num_workers=sr_workers, pin_memory=True)
    g_loader = DataLoader(_ImageList(g_recs, img_dir, tfm, sr_fn=sr_fn),
                          batch_size=args.batch_size, shuffle=False,
                          num_workers=sr_workers, pin_memory=True)

    # ── Model ───────────────────────────────────────────────────────────────
    model = make_model(cfg, cfg.MODEL.NAME, 0, 0, 0)
    model.load_param(args.checkpoint)
    model = model.cuda().eval()

    # ── Features ────────────────────────────────────────────────────────────
    if args.c004_flip:
        print("[c004 flip] Mirroring camid==4 images horizontally at test time.")
    if args.use_part_tokens and args.n_layers <= 0:
        print("[warn] --use_part_tokens has no effect when --n_layers=0; ignoring.")
    use_part_tokens = bool(args.use_part_tokens) and args.n_layers > 0

    fused_dim_msg = ""
    if args.n_layers > 0:
        fused_dim = args.n_layers * 1024 + (3 * 1024 if use_part_tokens else 0)
        extra = " + 3 part tokens" if use_part_tokens else ""
        fused_dim_msg = f", dim={fused_dim}{extra}"
    print(f"Extracting query features   (n_layers={args.n_layers}{fused_dim_msg}) ...")
    qf, q_pids, q_cams = _extract(model, q_loader, args.n_layers,
                                   c004_flip=args.c004_flip,
                                   use_part_tokens=use_part_tokens)
    print(f"Extracting gallery features ...")
    gf, g_pids, g_cams = _extract(model, g_loader, args.n_layers,
                                   c004_flip=args.c004_flip,
                                   use_part_tokens=use_part_tokens)

    # ── Alpha Query Expansion (optional) ────────────────────────────────────
    if args.aqe:
        print(f"  [AQE] k={args.aqe_k}, alpha={args.aqe_alpha} ...")
        qf = _alpha_qe(qf, gf, k=args.aqe_k, alpha=args.aqe_alpha)
        print(f"  [AQE] Query features expanded and re-normalised.")

    # ── Camera-feature normalisation (optional) ──────────────────────────────
    if args.cam_norm_mode != 'off':
        print(f"  [CamNorm] mode={args.cam_norm_mode} ...")
        cn_kwargs = dict(mode=args.cam_norm_mode, n_iter=args.cam_norm_iters)
        if args.cam_norm_mode == 'class':
            # q_cls / g_cls computed just below — pre-compute here
            _q_cls_early = [name2cls[r[0]] for r in q_recs]
            _g_cls_early = [name2cls[r[0]] for r in g_recs]
            cn_kwargs['q_cls'] = _q_cls_early
            cn_kwargs['g_cls'] = _g_cls_early
        qf, gf = _camera_normalize_fn(qf, gf, q_cams, g_cams, **cn_kwargs)
        print("  [CamNorm] Done.")

    # ── Reranking ───────────────────────────────────────────────────────────
    q_g = np.dot(qf, gf.T)
    q_q = np.dot(qf, qf.T)
    g_g = np.dot(gf, gf.T)

    # Class labels needed for optional pre-filter and always-on post-filter
    q_cls = [name2cls[r[0]] for r in q_recs]
    g_cls = [name2cls[r[0]] for r in g_recs]

    # ── Pre-class-filter (optional) ─────────────────────────────────────────
    if args.pre_class_filter:
        print("  [Pre-class-filter] Cleaning similarity matrices before reranking ...")
        q_g, q_q, g_g = pre_class_filter_sims(q_g, q_q, g_g, q_cls, g_cls)

    # ── Gallery-manifold diffusion (optional) ───────────────────────────────
    if args.diffusion:
        print(f"  [Diffusion] k={args.diff_k}, alpha={args.diff_alpha}, "
              f"n_iter={args.diff_iter} ...")
        q_g = graph_diffusion(qf, gf, g_g,
                              k=args.diff_k,
                              alpha=args.diff_alpha,
                              n_iter=args.diff_iter)
        print("  [Diffusion] Done.")

    caj_kwargs = dict(k1_intra=args.caj_k1_intra, k1_inter=args.caj_k1_inter,
                      k2=args.caj_k2, lambda_value=args.caj_lambda)
    if args.reranking == 'caj' and args.per_class_reranking:
        print(f"  [Per-class CAJ] k1_intra={args.caj_k1_intra}, "
              f"k1_inter={args.caj_k1_inter}, k2={args.caj_k2}, "
              f"lambda={args.caj_lambda} ...")
        dist = caj_re_ranking_per_class(
            q_g, q_q, g_g,
            q_cams=q_cams, g_cams=g_cams,
            query_classes=q_cls, gallery_classes=g_cls,
            **caj_kwargs)
    elif args.reranking == 'caj':
        print(f"  [CAJ] k1_intra={args.caj_k1_intra}, k1_inter={args.caj_k1_inter}, "
              f"k2={args.caj_k2}, lambda={args.caj_lambda} ...")
        dist = caj_re_ranking(q_g, q_q, g_g,
                              query_cam_ids=q_cams, gallery_cam_ids=g_cams,
                              **caj_kwargs)
    else:
        print("  [standard] k1=20, k2=6, lambda=0.3 ...")
        dist = re_ranking(q_g, q_q, g_g, k1=20, k2=6, lambda_value=0.3)

    # ── Class filter (post-reranking, always on) ─────────────────────────────
    dist = _class_filter(dist, q_cls, g_cls)

    # ── Per-class distance normalisation (optional) ───────────────────────────
    if args.class_dist_norm:
        print("  [ClassDistNorm] Z-score normalising per-class sub-matrices ...")
        dist = apply_class_dist_norm(dist, q_cls, g_cls)

    # Helper: image names (used by CLIP/OCR filters)
    q_names = [r[0] for r in q_recs]
    g_names = [r[0] for r in g_recs]

    # ── CLIP sign sub-type hard filter (optional) ─────────────────────────────
    if args.clip_subtype_filter:
        print(f"  [CLIP-subtype hard] Loading cache from {args.clip_subtype_filter} ...")
        subtype_map = load_subtypes(args.clip_subtype_filter)
        dist = apply_clip_subtype_filter(
            dist, q_cls, g_cls, q_names, g_names,
            subtype_map, conf_threshold=args.clip_conf_threshold)

    # ── CLIP sign sub-type soft re-weighting (optional) ───────────────────────
    if args.clip_soft_alpha > 0:
        clip_path = args.clip_subtype_filter or ''
        if clip_path:
            print(f"  [CLIP-subtype soft] alpha={args.clip_soft_alpha} ...")
            subtype_map = load_subtypes(clip_path)
            dist = apply_clip_soft_reweight(
                dist, q_cls, g_cls, q_names, g_names,
                subtype_map,
                alpha=args.clip_soft_alpha,
                conf_threshold=args.clip_soft_conf_threshold)
        else:
            print("  [CLIP-subtype soft] --clip_subtype_filter path required — skipped.")

    # ── OCR speed-limit hard filter (optional) ────────────────────────────────
    if args.ocr_speed_filter:
        if not os.path.exists(args.ocr_speed_filter):
            print(f"  [OCR-speed] Cache not found at {args.ocr_speed_filter} — "
                  f"run scripts/build_ocr_cache.py first. Skipping.")
        else:
            print(f"  [OCR-speed] Loading cache from {args.ocr_speed_filter} ...")
            ocr_map = load_ocr_cache(args.ocr_speed_filter)
            dist = apply_ocr_speed_filter(
                dist, q_cls, g_cls, q_names, g_names,
                ocr_map, conf_threshold=args.ocr_conf_threshold)

    # ── Metrics (reranked) ───────────────────────────────────────────────────
    cmc, mAP = eval_func(dist, q_pids, g_pids, q_cams, g_cams, max_rank=100)

    # ── mAP without reranking (raw cosine distance) ──────────────────────────
    # This is LESS affected by memorisation than reranked mAP because
    # reranking amplifies local structure that the model may have overfit.
    # A model that improves raw mAP *and* reranked mAP is more trustworthy.
    raw_dist = 1.0 - q_g   # cosine similarity → distance (L2-normalised feats)
    raw_dist_cf = _class_filter(raw_dist, q_cls, g_cls)
    _, raw_mAP = eval_func(raw_dist_cf, q_pids, g_pids, q_cams, g_cams,
                           max_rank=100)
    _, raw_mAP_10 = eval_func(raw_dist_cf, q_pids, g_pids, q_cams, g_cams,
                              max_rank=10)

    # ── Per-class mAP (reranked) ─────────────────────────────────────────────
    # Useful because Kaggle test may have different class proportions than
    # our local val (e.g. RubbishBins is under-represented locally).
    # A model that improves only on trafficsignal (the majority class) may
    # not generalise to other classes.
    unique_cls = sorted(set(q_cls))
    class_mAP = {}
    for cls in unique_cls:
        idx = [i for i, c in enumerate(q_cls) if c == cls]
        if not idx:
            continue
        sub_dist = dist[np.ix_(idx, np.arange(len(g_pids)))]
        sub_q_pids  = q_pids[idx]
        sub_q_cams  = q_cams[idx]
        try:
            _, cls_mAP = eval_func(sub_dist, sub_q_pids, g_pids,
                                   sub_q_cams, g_cams, max_rank=100)
            class_mAP[cls] = cls_mAP
        except AssertionError:
            class_mAP[cls] = float('nan')

    # ── Feature space quality: intra/inter-class cosine similarity ───────────
    # intra = avg cosine similarity between same-PID different-cam pairs
    # inter = avg cosine similarity between different-PID pairs (sampled)
    # ratio = intra / |inter|  → higher is better; less sensitive to overfit
    # since it measures the geometry of the embedding space, not retrieval rank
    sim   = q_g   # already computed: (N_q, N_g) cosine similarities

    same_pid_mask  = (q_pids[:, None] == g_pids[None, :]) & \
                     (q_cams[:, None] != g_cams[None, :])   # same PID, diff cam
    diff_pid_mask  = q_pids[:, None] != g_pids[None, :]

    intra_sims = sim[same_pid_mask]
    diff_sims  = sim[diff_pid_mask]
    # subsample diff pairs to keep it fast
    rng = np.random.default_rng(42)
    sample_size = min(len(intra_sims) * 10, len(diff_sims))
    diff_sims_s = rng.choice(diff_sims, size=sample_size, replace=False)

    intra_mean = float(intra_sims.mean())  if len(intra_sims)  else float('nan')
    inter_mean = float(diff_sims_s.mean()) if len(diff_sims_s) else float('nan')
    gap        = intra_mean - inter_mean   # higher = better separated

    # ── Camera invariance: centroid-based camera probe ────────────────────────
    # Combine query + gallery features, compute per-camera centroids, then
    # predict each image's camera by nearest centroid (cosine similarity).
    # Lower accuracy → features encode less camera info → GRL is working.
    #
    # Ideal (perfect GRL): accuracy ≈ 1/num_cameras (random chance)
    # No GRL baseline   : accuracy typically 80-95%
    all_feats_np  = np.vstack([qf, gf])                      # [N_q+N_g, D]
    all_cams_np   = np.concatenate([q_cams, g_cams])         # [N_q+N_g]
    unique_cam_ids = np.unique(all_cams_np)
    num_cams       = len(unique_cam_ids)

    # L2-normalise (already normalised, but guard against fp drift)
    norms = np.linalg.norm(all_feats_np, axis=1, keepdims=True).clip(min=1e-8)
    all_feats_norm = all_feats_np / norms

    # Compute centroid per camera (normalised)
    cam_centroids = []
    for c in unique_cam_ids:
        mask_c = all_cams_np == c
        centroid = all_feats_norm[mask_c].mean(0)
        centroid /= (np.linalg.norm(centroid) + 1e-8)
        cam_centroids.append(centroid)
    cam_centroids_arr = np.stack(cam_centroids)              # [num_cams, D]

    cent_sims  = all_feats_norm @ cam_centroids_arr.T        # [N, num_cams]
    pred_cam_idx = cent_sims.argmax(1)
    pred_cams    = unique_cam_ids[pred_cam_idx]
    cam_probe    = float((pred_cams == all_cams_np).mean())  # ↓ better w/ GRL
    chance_level = 1.0 / num_cams

    # Per-camera recall: fraction of images in each camera correctly identified
    cam_recall = {}
    for c in unique_cam_ids:
        mask_c = all_cams_np == c
        cam_recall[c] = float((pred_cams[mask_c] == c).mean())

    # Per-camera-pair intra-ID similarity (query cam → each gallery cam).
    # If GRL is working, similarities should be equal across gallery cameras.
    # Disparity indicates the model is still biased toward some cameras.
    gal_cam_ids = np.unique(g_cams)
    cam_pair_sims = {}
    for gc in gal_cam_ids:
        gal_mask = g_cams == gc
        pair_mask = same_pid_mask[:, gal_mask]              # [N_q, N_gc]
        sims_for_gc = sim[:, gal_mask][pair_mask]
        cam_pair_sims[gc] = float(sims_for_gc.mean()) if len(sims_for_gc) else float('nan')

    # ── Print report ─────────────────────────────────────────────────────────
    W = 60
    print()
    print("=" * W)
    print(f"  Checkpoint : {args.checkpoint}")
    print("-" * W)

    print("  [A] Reranked mAP  — Kaggle-equivalent pipeline")
    print(f"      mAP@100    : {mAP * 100:.2f}%   (inflated: model saw val data)")
    print(f"      Rank-1     : {cmc[0]  * 100:.2f}%")
    print(f"      Rank-5     : {cmc[4]  * 100:.2f}%")
    print(f"      Rank-10    : {cmc[9]  * 100:.2f}%")
    print(f"      Rank-20    : {cmc[19] * 100:.2f}%")
    print(f"      Rank-50    : {cmc[49] * 100:.2f}%")
    print("-" * W)

    print("  [B] Raw cosine mAP  — less affected by memorisation")
    print(f"      mAP@100    : {raw_mAP    * 100:.2f}%")
    print(f"      mAP@10     : {raw_mAP_10 * 100:.2f}%")
    print(f"      Rank-1     : {cmc[0]  * 100:.2f}%  (same as reranked Rank-1)")
    print("-" * W)

    print("  [C] Per-class mAP (reranked)  — checks class-level generalisation")
    n_q_total = len(q_cls)
    for cls in unique_cls:
        n_q = sum(1 for c in q_cls if c == cls)
        pct = 100.0 * n_q / n_q_total
        v   = class_mAP.get(cls, float('nan'))
        val_str = f"{v * 100:.2f}%" if not np.isnan(v) else "  n/a"
        print(f"      {cls:<22} mAP={val_str}   (n_query={n_q}, {pct:.1f}%)")
    print("-" * W)

    print("  [D] Feature space quality  — geometry of the embedding")
    print(f"      Intra-ID cosine sim  : {intra_mean:+.4f}  (same PID, diff cam)")
    print(f"      Inter-ID cosine sim  : {inter_mean:+.4f}  (diff PID, sampled)")
    print(f"      Separation gap       : {gap:+.4f}  "
          f"(higher = better separated, compare across ckpts)")
    print("-" * W)

    print("  [E] Camera invariance  — how much camera info is in the features")
    print(f"      Cam probe accuracy   : {cam_probe * 100:.2f}%  "
          f"(centroid-NN; chance={chance_level * 100:.1f}%; ↓ is better w/ GRL)")
    print(f"      Per-camera recall:")
    for c in unique_cam_ids:
        rc = cam_recall[c]
        n  = int((all_cams_np == c).sum())
        print(f"        c{c:03d} : {rc * 100:.1f}%  ({n} images)")
    if cam_pair_sims:
        print(f"      Intra-ID sim by gallery camera  (query=c{int(q_cams[0]):03d}):")
        for gc, s in sorted(cam_pair_sims.items()):
            s_str = f"{s:+.4f}" if not np.isnan(s) else "   n/a"
            print(f"        →c{gc:03d} : {s_str}")
    # machine-parseable line consumed by compare_checkpoints.sh
    print(f"  >> Cam probe: {cam_probe:.5f}")
    print("=" * W)

    # ── Kaggle calibration ───────────────────────────────────────────────────
    calib_result = _predict_kaggle(raw_mAP * 100, args.calibration)
    if calib_result is not None:
        pred_k, slope, intercept, calib_pairs = calib_result
        print()
        print("  [F] Predicted Kaggle score  — linear fit on raw mAP@100")
        print(f"      Calibration points ({len(calib_pairs)}):")
        for x, y in calib_pairs:
            fitted = slope * x + intercept
            print(f"        raw mAP={x:.2f}%  →  actual={y:.5f}  "
                  f"fitted={fitted:.5f}  err={y - fitted:+.5f}")
        print(f"      Model  :  Kaggle ≈ {slope:.6f} × rawmAP(%) + {intercept:.5f}")
        print(f"      Input  :  raw mAP@100 = {raw_mAP * 100:.2f}%")
        # machine-parseable line for compare_checkpoints.sh
        print(f"  >> Predicted Kaggle: {pred_k:.5f}")


if __name__ == '__main__':
    main()
