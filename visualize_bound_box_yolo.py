# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 13:28:41 2025

@author: ArVrStudent
"""

# 05_visualize_yolo_labels.py
"""
Overlay YOLO-format labels (class cx cy w h in [0,1]) onto images and save previews.

Usage (example):
  python 05_visualize_yolo_labels.py \
    --root /content/gtsdb_yolo \
    --split val \
    --n 24 \
    --out /content/yolo_previews

Assumes a YOLO dataset layout:
  <root>/
    images/<split>/*.jpg
    labels/<split>/*.txt
"""

import argparse
from pathlib import Path
import random
import cv2
import glob

def denorm_box(cx, cy, bw, bh, W, H):
    x1 = int((cx - bw/2) * W)
    y1 = int((cy - bh/2) * H)
    x2 = int((cx + bw/2) * W)
    y2 = int((cy + bh/2) * H)
    # clip
    x1 = max(0, min(W - 1, x1))
    y1 = max(0, min(H - 1, y1))
    x2 = max(0, min(W - 1, x2))
    y2 = max(0, min(H - 1, y2))
    return x1, y1, x2, y2

def parse_label_file(txt_path):
    """
    Returns list of (cls, cx, cy, w, h) (floats). Empty list if no objects (valid).
    """
    if not txt_path.exists():
        return []
    lines = [ln.strip() for ln in txt_path.read_text().splitlines() if ln.strip()]
    boxes = []
    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            boxes.append((cls, cx, cy, bw, bh))
        except Exception:
            continue
    return boxes

def draw_labels(img_bgr, boxes, class_names=("traffic_sign",), thickness=2):
    """
    Draw boxes and class names onto BGR image (in place).
    """
    H, W = img_bgr.shape[:2]
    for (cls, cx, cy, bw, bh) in boxes:
        # sanity clamp (if labels slightly out-of-range)
        cx = min(max(cx, 0.0), 1.0)
        cy = min(max(cy, 0.0), 1.0)
        bw = min(max(bw, 0.0), 1.0)
        bh = min(max(bh, 0.0), 1.0)

        x1, y1, x2, y2 = denorm_box(cx, cy, bw, bh, W, H)
        # green box
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        # label text
        name = class_names[cls] if 0 <= cls < len(class_names) else str(cls)
        label = f"{name}"
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img_bgr, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), (0, 255, 0), -1)
        cv2.putText(img_bgr, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="YOLO dataset root (with images/ and labels/)")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val"])
    ap.add_argument("--n", type=int, default=16, help="number of samples to visualize")
    ap.add_argument("--out", type=str, default="yolo_previews")
    ap.add_argument("--thickness", type=int, default=2)
    args = ap.parse_args()

    root = Path(args.root)
    img_dir = root / "images" / args.split
    lbl_dir = root / "labels" / args.split
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # list images
    img_paths = sorted(glob.glob(str(img_dir / "*.jpg")))
    if not img_paths:
        raise SystemExit(f"No images found under: {img_dir}")

    # sample
    sample_paths = img_paths if args.n >= len(img_paths) else random.sample(img_paths, args.n)

    total = 0
    with_boxes = 0
    missing_lbl = 0

    for ip in sample_paths:
        ipath = Path(ip)
        stem = ipath.stem
        lpath = lbl_dir / f"{stem}.txt"

        img = cv2.imread(str(ipath), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Could not read image: {ipath}")
            continue

        boxes = parse_label_file(lpath)
        if not lpath.exists():
            missing_lbl += 1
        if boxes:
            with_boxes += 1

        draw_labels(img, boxes, class_names=("traffic_sign",), thickness=args.thickness)

        outp = out_dir / f"{stem}_viz.jpg"
        cv2.imwrite(str(outp), img)
        total += 1

    print(f"\nWrote {total} previews to: {out_dir}")
    print(f" - Images with at least one box: {with_boxes}/{total}")
    print(f" - Missing label files: {missing_lbl}")
    print(f"Check a few samples (open these):")
    for p in list(out_dir.glob("*_viz.jpg"))[:5]:
        print(" ", p)

if __name__ == "__main__":
    main()
