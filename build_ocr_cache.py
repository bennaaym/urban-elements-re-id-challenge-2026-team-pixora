#!/usr/bin/env python
"""scripts/build_ocr_cache.py — Build OCR speed-limit number cache.

Scans all 'speed_limit' images across all dataset splits and extracts the
speed number from each using EasyOCR.  Results are saved to
Urban2026/speed_ocr.json (configurable via --output).

Requirements:
    pip install easyocr

Usage:
    python scripts/build_ocr_cache.py
    python scripts/build_ocr_cache.py --data_root Urban2026 \\
                                       --output Urban2026/speed_ocr.json \\
                                       --conf_threshold 0.4

The resulting JSON is consumed at inference time by:
    local_val.py  --ocr_speed_filter Urban2026/speed_ocr.json
    update.py     --ocr_speed_filter Urban2026/speed_ocr.json
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from PIL import Image

VALID_SPEEDS = {20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130}


def load_easyocr():
    try:
        import easyocr
        print("[OCR] Loading EasyOCR (en) — first run downloads model weights (~150 MB) ...")
        reader = easyocr.Reader(['en'], gpu=True)
        print("[OCR] EasyOCR ready.")
        return reader
    except ImportError:
        print("[OCR] ERROR: easyocr not installed.  Run:  pip install easyocr")
        sys.exit(1)


def extract_speed(reader, img_path):
    """Return (speed_int, confidence) or (None, 0.0) if not recognised."""
    try:
        img = Image.open(img_path).convert('RGB')
        w, h = img.size

        # Focus on the central square region where the speed number lives
        crop_size = min(w, h)
        cx, cy = w // 2, h // 2
        left   = max(0, cx - crop_size // 2)
        top    = max(0, cy - crop_size // 2)
        right  = min(w, cx + crop_size // 2)
        bottom = min(h, cy + crop_size // 2)
        img_crop = img.crop((left, top, right, bottom))

        results = reader.readtext(np.array(img_crop), allowlist='0123456789')
        if not results:
            return None, 0.0

        # Take the highest-confidence detection whose text parses as a valid speed
        best_speed, best_conf = None, 0.0
        for _, text, conf in sorted(results, key=lambda x: -x[2]):
            for n in re.findall(r'\d+', text.strip()):
                v = int(n)
                if v in VALID_SPEEDS and conf > best_conf:
                    best_speed, best_conf = v, conf

        return best_speed, float(best_conf)

    except Exception as exc:
        print(f"  [WARN] {img_path}: {exc}")
        return None, 0.0


def collect_speed_images(data_root):
    """Return list of (imageName, imagePath) for all speed_limit images."""
    splits = [
        ('train', 'train_classes.csv', 'image_train'),
        ('query', 'query_classes.csv', 'image_query'),
        ('test',  'test_classes.csv',  'image_test'),
    ]
    images = []
    for split_name, csv_name, img_dir_name in splits:
        csv_path = os.path.join(data_root, csv_name)
        img_dir  = os.path.join(data_root, img_dir_name)
        if not os.path.exists(csv_path):
            print(f"  [OCR] {csv_path} not found — skipping {split_name} split.")
            continue
        with open(csv_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get('imageName', '')
                cls  = row.get('Class', row.get('class', ''))
                if cls == 'trafficsignal':
                    path = os.path.join(img_dir, name)
                    if os.path.exists(path):
                        images.append((name, path))
                    else:
                        print(f"  [WARN] Image not found: {path}")
    return images


def main():
    parser = argparse.ArgumentParser(
        description='Build OCR speed-limit number cache for Re-ID post-processing.')
    parser.add_argument('--data_root',       default='Urban2026',
                        help='Root directory of the Urban2026 dataset.')
    parser.add_argument('--output',          default='Urban2026/speed_ocr.json',
                        help='Output JSON cache path.')
    parser.add_argument('--conf_threshold',  type=float, default=0.4,
                        help='Minimum OCR confidence to include in cache (default 0.4).')
    args = parser.parse_args()

    reader = load_easyocr()
    images = collect_speed_images(args.data_root)
    print(f"[OCR] Found {len(images)} speed_limit images to process.")
    if not images:
        print("[OCR] Nothing to do.")
        return

    cache = {}
    n_recognised = 0
    for i, (name, path) in enumerate(images):
        speed, conf = extract_speed(reader, path)
        if speed is not None and conf >= args.conf_threshold:
            cache[name] = {"speed": int(speed), "conf": conf}
            n_recognised += 1
        if (i + 1) % 50 == 0 or (i + 1) == len(images):
            print(f"  {i+1}/{len(images)}  recognised so far: {n_recognised}")

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(cache, f, indent=2)

    print(f"\n[OCR] Done. {n_recognised}/{len(images)} images recognised "
          f"({100.0*n_recognised/max(len(images),1):.1f}%).")
    print(f"[OCR] Cache saved → {args.output}")

    speeds = [v['speed'] for v in cache.values()]
    print("[OCR] Speed distribution:", dict(sorted(Counter(speeds).items())))


if __name__ == '__main__':
    main()
