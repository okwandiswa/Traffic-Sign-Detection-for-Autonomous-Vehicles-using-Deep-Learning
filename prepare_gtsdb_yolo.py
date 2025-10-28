# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 12:04:20 2025

@author: ArVrStudent
"""

# 01_prepare_gtsdb_yolo_first600.py
"""
Deterministic split for GTSDB -> YOLOv8 (single class: traffic_sign), mimicking SSD:
- Sort filenames; take FIRST 600 images for TRAIN, the rest for VAL (no shuffling).
- Reads:  <data_root>/FullIJCNN2013/{*.ppm, gt.txt}
- Writes:
    <out_root>/
      images/train/*.jpg
      images/val/*.jpg
      labels/train/*.txt       # YOLO: "0 cx cy w h" normalized; empty file = background
      labels/val/*.txt
      gtsdb_yolo.yaml

Notes:
- All traffic sign categories are collapsed to class 0 ("traffic_sign").
- Optional square resize (e.g., 512) before saving JPG; label boxes are scaled consistently.
- This split can yield very sparse validation positives depending on dataset ordering.
"""

import argparse
from pathlib import Path
from PIL import Image
import csv
from typing import Dict, List, Tuple
import yaml
from tqdm import tqdm

SUPPORTED = {".ppm", ".jpg", ".jpeg", ".png", ".bmp"}

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def list_images(folder: Path) -> List[Path]:
    xs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED]
    # deterministic sort: numeric stem if possible, else lexicographic
    def key(p):
        try:
            return (0, int(p.stem))
        except Exception:
            return (1, p.name)
    return sorted(xs, key=key)

def parse_gt_txt(gt_path: Path) -> Dict[str, List[Tuple[int,int,int,int,int]]]:
    """
    gt.txt format (semicolon-separated):
      image_name;x1;y1;x2;y2;class_id
    Returns: dict[name] -> list of (x1,y1,x2,y2,cid)
    """
    m: Dict[str, List[Tuple[int,int,int,int,int]]] = {}
    with open(gt_path, "r") as f:
        for row in csv.reader(f, delimiter=';'):
            if not row:
                continue
            name = Path(row[0]).name  # keep original extension
            try:
                x1, y1, x2, y2 = map(int, row[1:5])
                cid = int(row[5]) if len(row) > 5 else 0
            except Exception:
                continue
            m.setdefault(name, []).append((x1, y1, x2, y2, cid))
    return m

def voc_to_yolo(x1, y1, x2, y2, w, h):
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / float(w)
    bh = (y2 - y1) / float(h)
    return cx, cy, bw, bh

def write_label(dst: Path, boxes):
    # boxes: list of (cx,cy,bw,bh) in [0,1]
    if not boxes:
        dst.write_text("")  # empty file = valid background image
        return
    lines = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (cx,cy,bw,bh) in boxes]
    dst.write_text("\n".join(lines) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True, help="Folder containing FullIJCNN2013/")
    ap.add_argument("--out_root", type=str, default="/content/gtsdb_yolo")
    ap.add_argument("--train_count", type=int, default=600, help="FIRST N images -> train; rest -> val")
    ap.add_argument("--resize", type=int, default=512, help="Square resize; set 0/None to keep original")
    args = ap.parse_args()

    src_dir = Path(args.data_root) / "FullIJCNN2013"
    gt_file = src_dir / "gt.txt"
    if not src_dir.exists() or not gt_file.exists():
        raise SystemExit(f"Expected {src_dir}/ and {gt_file}")

    out_root = Path(args.out_root)
    img_tr = out_root / "images" / "train"
    img_va = out_root / "images" / "val"
    lab_tr = out_root / "labels" / "train"
    lab_va = out_root / "labels" / "val"
    for d in [img_tr, img_va, lab_tr, lab_va]:
        ensure_dir(d)

    # deterministic list of images
    imgs = list_images(src_dir)
    names = [p.name for p in imgs]  # keep extension (.ppm)
    if len(names) < args.train_count:
        raise SystemExit(f"Not enough images: found {len(names)}, need at least {args.train_count} for train")

    # parse gt
    gt = parse_gt_txt(gt_file)

    # split: FIRST N -> train, REST -> val
    train_names = names[:args.train_count]
    val_names   = names[args.train_count:]

    resize_to = args.resize if args.resize and int(args.resize) > 0 else None

    def process(split_names, out_img_dir, out_lbl_dir):
        for nm in tqdm(split_names, desc=f"Writing {out_img_dir.parent.name}"):
            src = src_dir / nm
            stem = Path(nm).stem
            dst_img = out_img_dir / f"{stem}.jpg"
            dst_lbl = out_lbl_dir / f"{stem}.txt"

            # open & (optionally) resize, save to JPG
            with Image.open(src) as im:
                im = im.convert("RGB")
                w0, h0 = im.size
                if resize_to:
                    im = im.resize((resize_to, resize_to))
                    w, h = resize_to, resize_to
                else:
                    w, h = w0, h0
                im.save(dst_img, "JPEG", quality=95)

            # collect boxes (collapse all to class 0); scale if resized
            boxes = []
            for (x1, y1, x2, y2, _cid) in gt.get(nm, []):
                # clip to original bounds
                x1 = max(0, min(w0 - 1, x1))
                y1 = max(0, min(h0 - 1, y1))
                x2 = max(0, min(w0 - 1, x2))
                y2 = max(0, min(h0 - 1, y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                if resize_to:
                    sx, sy = w / float(w0), h / float(h0)
                    x1r = int(round(x1 * sx)); y1r = int(round(y1 * sy))
                    x2r = int(round(x2 * sx)); y2r = int(round(y2 * sy))
                    cx, cy, bw, bh = voc_to_yolo(x1r, y1r, x2r, y2r, w, h)
                else:
                    cx, cy, bw, bh = voc_to_yolo(x1, y1, x2, y2, w, h)
                # clamp
                cx = min(max(cx, 0.0), 1.0); cy = min(max(cy, 0.0), 1.0)
                bw = min(max(bw, 0.0), 1.0); bh = min(max(bh, 0.0), 1.0)
                if bw > 0 and bh > 0:
                    boxes.append((cx, cy, bw, bh))

            write_label(dst_lbl, boxes)

    process(train_names, img_tr, lab_tr)
    process(val_names,   img_va, lab_va)

    # write dataset YAML for Ultralytics
    yaml_path = out_root / "gtsdb_yolo.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": str(out_root),
        "train": "images/train",
        "val":   "images/val",
        "nc": 1,
        "names": ["traffic_sign"],
    }, sort_keys=False))

    # simple report
    def count_boxes(split_names):
        n_img = len(split_names)
        n_boxes = 0
        n_img_pos = 0
        for nm in split_names:
            if gt.get(nm, []):
                n_img_pos += 1
                n_boxes += len(gt[nm])
        return n_img, n_img_pos, n_boxes

    tr_img, tr_img_pos, tr_boxes = count_boxes(train_names)
    va_img, va_img_pos, va_boxes = count_boxes(val_names)

    print("\n=== First-600 deterministic split summary ===")
    print(f"Total images: {len(names)}")
    print(f"Train: {tr_img} images (pos imgs: {tr_img_pos}, boxes: {tr_boxes})")
    print(f"Val:   {va_img} images (pos imgs: {va_img_pos}, boxes: {va_boxes})")
    print(f"YAML: {yaml_path}")
    print("Done.")

if __name__ == "__main__":
    main()
