#!/usr/bin/env python3
import argparse
import csv
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ─── Consistent colour palette ────────────────────────────────────────────────
# Dataset comparison colours — used identically in every comparison chart
C_OLD     = "#4C72B0"    # blue   — UrbAM_Old  (old dataset / Setup 1)
C_UNIFIED = "#DD8452"    # orange — UAM_Unified (new dataset / Setup 2)
C_SETUP2  = "#43A047"    # green  — ViT-Large + UAM_Unified bars in score progression
C_VITL_OLD = "#8172B2"  # purple — ViT-Large + UrbAM_Old (transition group)
C_1ST     = "#C44E52"    # red    — 1st-place reference line

# Camera colours — use distinct shades that do NOT clash with C_OLD / C_UNIFIED
CAM_COLOURS = {
    "c001": "#8DA0CB",   # light blue  (forward)
    "c002": "#A8C5DA",   # lighter blue (forward)
    "c003": "#6A8DB8",   # medium blue  (forward)
    "c004": C_1ST,       # red — reverse direction (matches bottleneck annotation)
}

# Class colours — consistent everywhere classes are shown individually
CLASS_COLOURS = {
    "trafficsignal": "#E64B35",
    "Crosswalk":     "#4DBBD5",
    "Container":     "#00A087",
    "RubbishBins":   "#3C5488",
}

CLASSES = ["trafficsignal", "Crosswalk", "Container", "RubbishBins"]
CAMERAS = ["c001", "c002", "c003", "c004"]

# Exact labels — used as panel titles & legend entries in every chart
LABEL_OLD     = "Urban2026 + UrbAM_Old (13,996)"
LABEL_UNIFIED = "Urban2026 + UAM_Unified (19,868)"

# ─── Hardcoded UrbAM_Old statistics ──────────────────────────────────────────
# Source: legacy_documentation/PRESENTATION.md + DOCUMENTATION_OLD.md
PHASE4 = {
    "label": LABEL_OLD,
    "total": 13_996,
    "class_counts": {
        "trafficsignal": 7_568,
        "Crosswalk":     2_883,
        "Container":     2_308,
        "RubbishBins":   1_237,
    },
    "camera_counts": {
        "c001": 4_384,
        "c002": 4_181,
        "c003": 4_721,
        "c004": 710,
    },
    "c004_by_class": {
        "trafficsignal": 0,
        "Crosswalk":     324,
        "Container":     332,
        "RubbishBins":    54,
    },
    "bridge_ids_by_class": {
        "trafficsignal": 0,
        "Crosswalk":     92,
        "Container":     51,
        "RubbishBins":   21,
    },
    "bridge_ids_total": 164,
    "n_ids":      1_281,
    "n_ids_c004": 164,
}


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_train_csv(data_root: str) -> dict:
    path = os.path.join(data_root, "train_classes.csv")
    cam_ctr  = Counter()
    cls_ctr  = Counter()
    cam_cls  = defaultdict(Counter)
    id_cams  = defaultdict(set)
    id_cls   = {}
    id_count = Counter()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cam = row["cameraID"].strip()
            pid = row["Corresponding Indexes"].strip()
            cls = row["Class"].strip()
            cam_ctr[cam]      += 1
            cls_ctr[cls]      += 1
            cam_cls[cam][cls] += 1
            id_cams[pid].add(cam)
            id_count[pid]     += 1
            if pid not in id_cls:
                id_cls[pid] = cls

    total = sum(cam_ctr.values())
    fwd   = {"c001", "c002", "c003"}
    bridge_ids = {pid for pid, cams in id_cams.items()
                  if "c004" in cams and (cams & fwd)}

    bridge_ids_by_class = {cls: 0 for cls in CLASSES}
    for pid in bridge_ids:
        cls = id_cls.get(pid)
        if cls in bridge_ids_by_class:
            bridge_ids_by_class[cls] += 1

    return {
        "label":               LABEL_UNIFIED,
        "total":                total,
        "class_counts":         dict(cls_ctr),
        "camera_counts":        dict(cam_ctr),
        "c004_by_class":        {cls: cam_cls["c004"].get(cls, 0) for cls in CLASSES},
        "cam_cls":              cam_cls,
        "id_cams":              id_cams,
        "id_count":             id_count,
        "bridge_ids":           bridge_ids,
        "bridge_ids_by_class":  bridge_ids_by_class,
        "n_ids":                len(id_count),
        "n_ids_c004":           sum(1 for cams in id_cams.values() if "c004" in cams),
        "bridge_ids_total":     len(bridge_ids),
        "imgs_per_id":          list(id_count.values()),
    }


def load_query_test_csv(data_root: str):
    results = []
    for fname in ("query_classes.csv", "test_classes.csv"):
        path = os.path.join(data_root, fname)
        ctr = Counter(); cls_ctr = Counter()
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ctr[row["cameraID"].strip()]  += 1
                cls_ctr[row["Class"].strip()] += 1
        results.append({"cam": ctr, "cls": cls_ctr, "total": sum(ctr.values())})
    return results[0], results[1]


# ─── Plot helpers ─────────────────────────────────────────────────────────────

def _save(fig, out_dir: str, name: str):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {path}")


def _bar_label(ax, bar, text, y_offset=0, colour="black", fs=9):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + y_offset, text,
            ha="center", va="bottom", fontsize=fs, color=colour)


# ─── Figure 1 — Class distribution ────────────────────────────────────────────

def plot_class_distribution(p4: dict, ua: dict, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Class Distribution", fontsize=14, fontweight="bold")
    for ax, ds, colour in zip(axes, [p4, ua], [C_OLD, C_UNIFIED]):
        total  = ds["total"]
        counts = [ds["class_counts"].get(c, 0) for c in CLASSES]
        pcts   = [100 * v / total for v in counts]
        bars   = ax.barh(CLASSES, pcts,
                         color=[CLASS_COLOURS[c] for c in CLASSES],
                         edgecolor="white", linewidth=0.5)
        for bar, pct, cnt in zip(bars, pcts, counts):
            ax.text(bar.get_width() + 0.4,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct:.1f}%  ({cnt:,})", va="center", fontsize=9)
        ax.set_xlim(0, 80)
        ax.set_xlabel("% of training images", fontsize=10)
        ax.set_title(ds["label"], fontsize=11, fontweight="bold", color=colour)
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, out_dir, "01_class_distribution.png")


# ─── Figure 2 — Camera distribution ──────────────────────────────────────────

def plot_camera_distribution(p4: dict, ua: dict, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Camera Distribution", fontsize=14, fontweight="bold")
    for ax, ds, colour in zip(axes, [p4, ua], [C_OLD, C_UNIFIED]):
        total  = ds["total"]
        counts = [ds["camera_counts"].get(c, 0) for c in CAMERAS]
        pcts   = [100 * v / total for v in counts]
        bars   = ax.bar(CAMERAS, pcts,
                        color=[CAM_COLOURS[c] for c in CAMERAS],
                        edgecolor="white", linewidth=0.5, width=0.5)
        for bar, pct, cnt in zip(bars, pcts, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                    f"{pct:.1f}%\n({cnt:,})", ha="center", fontsize=8.5)
        ax.set_ylim(0, 50)
        ax.set_ylabel("% of training images", fontsize=10)
        ax.set_title(ds["label"], fontsize=11, fontweight="bold", color=colour)
        ax.spines[["top", "right"]].set_visible(False)
        ticks = ax.get_xticklabels()
        ticks[-1].set_color(C_1ST)
        ticks[-1].set_fontweight("bold")
    fig.tight_layout()
    _save(fig, out_dir, "02_camera_distribution.png")


# ─── Figure 3 — c004 coverage per class ──────────────────────────────────────

def plot_c004_per_class(p4: dict, ua: dict, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("c004 Images per Class", fontsize=14, fontweight="bold")
    for ax, ds, colour in zip(axes, [p4, ua], [C_OLD, C_UNIFIED]):
        c004_vals = [ds["c004_by_class"].get(c, 0) for c in CLASSES]
        total_cls = [ds["class_counts"].get(c, 0) for c in CLASSES]
        ax.bar(CLASSES, c004_vals,
               color=[CLASS_COLOURS[c] for c in CLASSES],
               edgecolor="white", linewidth=0.5, width=0.5)
        for i, (val, tot) in enumerate(zip(c004_vals, total_cls)):
            pct   = 100 * val / tot if tot > 0 else 0
            label = f"{val}\n({pct:.1f}%)" if val > 0 else "0\n(0%)"
            lc    = C_1ST if val == 0 else "black"
            ax.text(i, val + 2, label, ha="center", fontsize=9, color=lc)
        ax.set_ylabel("c004 image count", fontsize=10)
        ax.set_title(ds["label"], fontsize=11, fontweight="bold", color=colour)
        ax.set_ylim(0, max(max(c004_vals), 1) * 1.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticklabels(CLASSES, rotation=15, ha="right")
    fig.tight_layout()
    _save(fig, out_dir, "03_c004_coverage_per_class.png")


# ─── Figure 4 — Bridge identities per class ──────────────────────────────────

def plot_bridge_ids(p4: dict, ua: dict, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Bridge Identities per Class\n"
                 "(identities with images in both c004 and c001–c003)",
                 fontsize=12, fontweight="bold")
    for ax, ds, colour in zip(axes, [p4, ua], [C_OLD, C_UNIFIED]):
        bridge = [ds["bridge_ids_by_class"].get(c, 0) for c in CLASSES]
        ax.bar(CLASSES, bridge,
               color=[CLASS_COLOURS[c] for c in CLASSES],
               edgecolor="white", linewidth=0.5, width=0.5)
        for i, val in enumerate(bridge):
            lc    = C_1ST if val == 0 else "black"
            label = str(val) if val > 0 else "0 ←"
            ax.text(i, val + 0.5, label,
                    ha="center", fontsize=10, color=lc, fontweight="bold")
        ax.set_ylabel("Bridge identities", fontsize=10)
        ax.set_title(ds["label"], fontsize=11, fontweight="bold", color=colour)
        ax.set_ylim(0, max(max(bridge), 1) * 1.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticklabels(CLASSES, rotation=15, ha="right")
        total_b = ds.get("bridge_ids_total", sum(bridge))
        ax.text(0.97, 0.97, f"Total: {total_b}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    axes[0].annotate("No reverse-direction\ntraining signal!",
                     xy=(0, 0), xytext=(0.62, 0.55), textcoords="axes fraction",
                     color=C_1ST, fontsize=8.5, style="italic",
                     arrowprops=dict(arrowstyle="->", color=C_1ST, lw=1.2))
    fig.tight_layout()
    _save(fig, out_dir, "04_bridge_identities.png")


# ─── Figure 5 — Images per identity ──────────────────────────────────────────

def plot_imgs_per_id(ua: dict, out_dir: str):
    imgs = ua["imgs_per_id"]
    fig, ax = plt.subplots(figsize=(10, 4))
    bins = np.arange(1, min(max(imgs) + 2, 61))
    ax.hist(imgs, bins=bins, color=C_UNIFIED, edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(imgs), color=C_1ST,  linestyle="--", linewidth=1.5,
               label=f"Median = {np.median(imgs):.0f}")
    ax.axvline(np.mean(imgs),   color=C_OLD,  linestyle=":",  linewidth=1.5,
               label=f"Mean = {np.mean(imgs):.1f}")
    ax.set_xlabel("Images per identity", fontsize=11)
    ax.set_ylabel("Number of identities", fontsize=11)
    ax.set_title("Images per Identity — UAM_Unified (19,868)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, out_dir, "05_imgs_per_id_distribution.png")


# ─── Figure 6 — Class × Camera heatmap ───────────────────────────────────────

def plot_class_camera_heatmap(ua: dict, out_dir: str):
    cam_cls = ua["cam_cls"]
    matrix  = np.array([[cam_cls[cam].get(cls, 0) for cam in CAMERAS]
                         for cls in CLASSES], dtype=float)
    row_tot    = matrix.sum(axis=1, keepdims=True)
    matrix_pct = 100 * matrix / row_tot.clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    fig.suptitle("Class × Camera Heatmap — UAM_Unified (19,868)",
                 fontsize=13, fontweight="bold")
    for ax, data, fmt, title in zip(
        axes, [matrix, matrix_pct], ["{:.0f}", "{:.1f}%"],
        ["Absolute counts", "% within class"],
    ):
        im = ax.imshow(data, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(CAMERAS))); ax.set_xticklabels(CAMERAS, fontsize=11)
        ax.set_yticks(range(len(CLASSES)));  ax.set_yticklabels(CLASSES, fontsize=11)
        ax.set_title(title, fontsize=11)
        for i, row in enumerate(data):
            for j, val in enumerate(row):
                colour = "white" if val > data.max() * 0.6 else "black"
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        fontsize=9, color=colour)
        plt.colorbar(im, ax=ax, shrink=0.8)
        rect = plt.Rectangle((-0.5 + CAMERAS.index("c004"), -0.5),
                              1, 1, fill=False, edgecolor=C_1ST, linewidth=2.5)
        ax.add_patch(rect)
        ax.text(CAMERAS.index("c004"), CLASSES.index("trafficsignal") + 0.45,
                "BOTTLENECK", ha="center", va="bottom", color=C_1ST,
                fontsize=7.5, fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir, "06_class_camera_heatmap.png")


# ─── Figure 7 — Dataset summary comparison ───────────────────────────────────

def plot_summary_comparison(p4: dict, ua: dict, out_dir: str):
    metrics  = ["Total\nimages", "c004\nimages", "c004 traffic-\nsignal images",
                "Total\nidentities", "Bridge\nidentities"]
    vals_p4  = [p4["total"], p4["camera_counts"].get("c004", 0),
                p4["c004_by_class"].get("trafficsignal", 0),
                p4["n_ids"], p4["bridge_ids_total"]]
    vals_ua  = [ua["total"], ua["camera_counts"].get("c004", 0),
                ua["c004_by_class"].get("trafficsignal", 0),
                ua["n_ids"], ua["bridge_ids_total"]]

    x = np.arange(len(metrics)); width = 0.35
    fig, ax = plt.subplots(figsize=(13, 5))
    b1 = ax.bar(x - width/2, vals_p4, width, label=LABEL_OLD,     color=C_OLD,     edgecolor="white")
    b2 = ax.bar(x + width/2, vals_ua, width, label=LABEL_UNIFIED,  color=C_UNIFIED, edgecolor="white")
    for bars in [b1, b2]:
        for bar in bars:
            h   = bar.get_height()
            col = C_1ST if h == 0 else "black"
            fw  = "bold" if h == 0 else "normal"
            ax.text(bar.get_x() + bar.get_width()/2, h + 50,
                    f"{int(h):,}" if h > 0 else "0",
                    ha="center", va="bottom", fontsize=8.5, color=col, fontweight=fw)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Dataset Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, out_dir, "07_summary_comparison.png")


# ─── Figure 8 — Score progression bar chart ──────────────────────────────────

def plot_score_progression(out_dir: str):
    # Setup 1 — ViT-Base PAT
    s1_labels = ["Baseline\n(ViT-Base)", "Class filter\n+ CAJ",
                 "Bug fixes\n(retrain)", "UrbAM_Old\nmerge"]
    s1_scores = [0.09649, 0.09858, 0.11416, 0.12784]

    # ViT-Large + UrbAM_Old (transition — same old data, bigger backbone)
    s2_labels  = ["ViT-Large\n(Phase 8b)", "N=2 CLS\nfusion\n(0.13553)"]
    s2_scores  = [0.12978, 0.13553]

    # ViT-Large + UAM_Unified (new data + post-processing)
    s3_labels  = ["UAM_Unified\nretrain + CAJ\n(0.16642)",
                  "256×192\ninference\n(0.17190)", "cam_norm\n(0.17323)",
                  "OCR filter\n(0.17552)"]
    s3_scores  = [0.16642, 0.17190, 0.17323, 0.17552]

    all_labels = s1_labels + s2_labels + s3_labels
    all_scores = s1_scores + s2_scores + s3_scores
    colours    = ([C_OLD]      * len(s1_labels) +
                  [C_VITL_OLD] * len(s2_labels) +
                  [C_SETUP2]   * len(s3_labels))

    x = np.arange(len(all_labels))
    fig, ax = plt.subplots(figsize=(17, 6))
    bars = ax.bar(x, all_scores, width=0.65, color=colours,
                  edgecolor="white", linewidth=0.6)
    for bar, score in zip(bars, all_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{score:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Two group dividers
    div1 = len(s1_labels) - 0.5
    div2 = len(s1_labels) + len(s2_labels) - 0.5
    for div in [div1, div2]:
        ax.axvline(div, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)

    # Group labels
    ax.text((0 + div1) / 2, 0.082, "ViT-Base\n(UrbAM_Old)",
            ha="center", fontsize=8.5, color=C_OLD,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_OLD, alpha=0.9))
    ax.text((div1 + div2) / 2, 0.082, "ViT-Large\n(UrbAM_Old)",
            ha="center", fontsize=8.5, color=C_VITL_OLD,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_VITL_OLD, alpha=0.9))
    ax.text((div2 + len(all_labels) - 1) / 2 + 0.5, 0.082, "ViT-Large\n(UAM_Unified)",
            ha="center", fontsize=8.5, color=C_SETUP2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=C_SETUP2, alpha=0.9))

    # 1st place
    FIRST_PLACE = 0.19423
    ax.axhline(FIRST_PLACE, color=C_1ST, linestyle="--", linewidth=1.5, alpha=0.85)
    ax.text(len(all_labels) - 0.4, FIRST_PLACE + 0.001,
            f"1st place  {FIRST_PLACE}", ha="right", color=C_1ST,
            fontsize=9, fontweight="bold")

    # Gap annotation
    best = 0.17552
    ax.annotate("", xy=(len(all_labels) - 0.7, FIRST_PLACE),
                xytext=(len(all_labels) - 0.7, best),
                arrowprops=dict(arrowstyle="<->", color=C_1ST, lw=1.5))
    ax.text(len(all_labels) - 0.55, (FIRST_PLACE + best) / 2,
            f"gap\n{FIRST_PLACE - best:.3f}", color=C_1ST, fontsize=8, va="center")

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color=C_OLD,      label="ViT-Base PAT — Urban2026 + UrbAM_Old"),
        Patch(color=C_VITL_OLD, label="ViT-Large PAT — Urban2026 + UrbAM_Old"),
        Patch(color=C_SETUP2,   label="ViT-Large PAT — Urban2026 + UAM_Unified"),
    ], fontsize=9, loc="upper left")

    ax.set_xticks(x); ax.set_xticklabels(all_labels, fontsize=8)
    ax.set_ylabel("Kaggle mAP@100", fontsize=11)
    ax.set_title("Score Progression — All Submissions", fontsize=14, fontweight="bold")
    ax.set_ylim(0.08, 0.21)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, out_dir, "08_score_progression.png")


# ─── Figure 9 — Gain decomposition ───────────────────────────────────────────

def plot_gain_decomposition(out_dir: str):
    start         = 0.13553
    train_gain    = 0.16642 - start    # +0.031
    postproc_gain = 0.17552 - 0.16642  # +0.009 (256×192 + cam_norm + OCR)
    total_gain    = 0.17552 - start    # +0.040

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle(f"Gain Decomposition  (0.13553 → 0.17552,  Δ = +{total_gain:.3f})",
                 fontsize=13, fontweight="bold")

    # ── Left: waterfall ─────────────────────────────────────────
    ax = axes[0]
    base   = [start,  start,       0.16642, 0.17190, 0.17323]
    gains  = [0,      train_gain,  0.17190 - 0.16642,
              0.17323 - 0.17190,   0.17552 - 0.17323]
    labels = ["Start\n0.13553", "UAM_Unified\nretrain\n(+0.031)",
              "256×192\ninference\n(+0.005)", "cam_norm\n(+0.001)",
              "OCR filter\n(+0.002)"]
    colours = ["gray", C_SETUP2, C_UNIFIED, C_UNIFIED, C_UNIFIED]

    for i, (b, g, lbl, col) in enumerate(zip(base, gains, labels, colours)):
        if i == 0:
            ax.bar(i, b, color=col, alpha=0.85, width=0.55, edgecolor="white")
            ax.text(i, b + 0.001, f"{b:.4f}", ha="center", va="bottom", fontsize=9)
        else:
            ax.bar(i, g, bottom=b, color=col, alpha=0.85, width=0.55, edgecolor="white")
            top = b + g
            ax.text(i, top + 0.001, f"{top:.4f}", ha="center", va="bottom", fontsize=9)
            ax.text(i, b + g / 2, f"+{g:.3f}", ha="center", va="center",
                    fontsize=8.5, color="white", fontweight="bold")

    ax.axhline(0.19423, color=C_1ST, linestyle="--", linewidth=1.2, alpha=0.7,
               label="1st place  0.19423")
    ax.text(len(labels) - 0.4, 0.19423 + 0.001,
            "1st place  0.19423", ha="right", color=C_1ST, fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Kaggle mAP@100", fontsize=10)
    ax.set_ylim(0.12, 0.205)
    ax.set_title("Score Waterfall", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="upper left")

    # ── Right: pie ──────────────────────────────────────────────
    ax2 = axes[1]
    sizes = [train_gain, postproc_gain]
    labels_pie = [
        f"Training\n(UAM_Unified retrain)\n+{train_gain:.3f}  ({100*train_gain/total_gain:.0f}%)",
        f"Post-Processing\n(256×192 + cam_norm + OCR)\n+{postproc_gain:.3f}  ({100*postproc_gain/total_gain:.0f}%)",
    ]
    wedges, texts, autotexts = ax2.pie(
        sizes, labels=labels_pie,
        colors=[C_SETUP2, C_UNIFIED],
        autopct="%1.0f%%", startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        pctdistance=0.6, textprops={"fontsize": 9},
    )
    for at in autotexts:
        at.set_fontweight("bold"); at.set_fontsize(12); at.set_color("white")
    ax2.set_title(f"Gain Breakdown  (total: +{total_gain:.3f})",
                  fontsize=11, fontweight="bold")

    fig.tight_layout()
    _save(fig, out_dir, "09_gain_decomposition.png")


# ─── Printed summary ─────────────────────────────────────────────────────────

def print_summary(p4: dict, ua: dict, query: dict, gallery: dict):
    sep = "=" * 65
    print(f"\n{sep}")
    print("  URBAN ELEMENTS ReID 2026 — DATASET SUMMARY")
    print(sep)
    print(f"\n{'Metric':<35} {LABEL_OLD:>16} {LABEL_UNIFIED:>20}")
    print("-" * 74)
    rows = [
        ("Total images",           p4["total"],                                  ua["total"]),
        ("Total identities",       p4["n_ids"],                                  ua["n_ids"]),
        ("c004 images",            p4["camera_counts"].get("c004", 0),           ua["camera_counts"].get("c004", 0)),
        ("c004 trafficsignal",     p4["c004_by_class"].get("trafficsignal", 0),  ua["c004_by_class"].get("trafficsignal", 0)),
        ("c004 Crosswalk",         p4["c004_by_class"].get("Crosswalk", 0),      ua["c004_by_class"].get("Crosswalk", 0)),
        ("c004 Container",         p4["c004_by_class"].get("Container", 0),      ua["c004_by_class"].get("Container", 0)),
        ("c004 RubbishBins",       p4["c004_by_class"].get("RubbishBins", 0),    ua["c004_by_class"].get("RubbishBins", 0)),
        ("Bridge IDs total",       p4["bridge_ids_total"],                       ua["bridge_ids_total"]),
        ("Bridge IDs trafficsig",  p4["bridge_ids_by_class"].get("trafficsignal",0), ua["bridge_ids_by_class"].get("trafficsignal",0)),
        ("Bridge IDs Crosswalk",   p4["bridge_ids_by_class"].get("Crosswalk",0), ua["bridge_ids_by_class"].get("Crosswalk",0)),
        ("Bridge IDs Container",   p4["bridge_ids_by_class"].get("Container",0), ua["bridge_ids_by_class"].get("Container",0)),
        ("Bridge IDs RubbishBins", p4["bridge_ids_by_class"].get("RubbishBins",0),ua["bridge_ids_by_class"].get("RubbishBins",0)),
    ]
    for label, v1, v2 in rows:
        flag = "  ← NEW!" if v1 == 0 and v2 > 0 else ""
        print(f"  {label:<33} {v1:>16,} {v2:>20,}{flag}")
    print(f"\n{sep}\n")


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="EDA for Urban Elements ReID 2026")
    parser.add_argument("--data_root", default="Urban2026")
    parser.add_argument("--out_dir",   default="eda_plots")
    args = parser.parse_args()

    print(f"Loading UAM_Unified from {args.data_root}/train_classes.csv ...")
    ua   = load_train_csv(args.data_root)
    q, g = load_query_test_csv(args.data_root)
    p4   = PHASE4

    print_summary(p4, ua, q, g)

    print("Generating plots ...")
    plot_class_distribution(p4, ua,   args.out_dir)
    plot_camera_distribution(p4, ua,  args.out_dir)
    plot_c004_per_class(p4, ua,       args.out_dir)
    plot_bridge_ids(p4, ua,           args.out_dir)
    plot_imgs_per_id(ua,              args.out_dir)
    plot_class_camera_heatmap(ua,     args.out_dir)
    plot_summary_comparison(p4, ua,   args.out_dir)
    plot_score_progression(           args.out_dir)
    plot_gain_decomposition(          args.out_dir)

    print(f"\nDone. All 9 figures saved to ./{args.out_dir}/")


if __name__ == "__main__":
    main()
