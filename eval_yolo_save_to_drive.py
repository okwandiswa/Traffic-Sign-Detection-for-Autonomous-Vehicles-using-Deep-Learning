# -*- coding: utf-8 -*-
"""
Created on Tue Sep  2 12:20:42 2025

@author: ArVrStudent
"""

# 09_eval_yolo_save_to_drive.py
"""
YOLOv8 evaluation with visual evidence (side-by-side GT vs Predictions) saved to Google Drive.

Outputs under --out_root (e.g., /content/drive/MyDrive/yolo_val_vis):
  - all/IMG_<name>.png           (LEFT: GT (cyan) | RIGHT: TP green (score), FP red (score), FN yellow)
  - success/IMG_<name>.png       (meets per-image success rule)
  - low_or_none/IMG_<name>.png   (fails success rule)
  - per_image_report.csv         (image_name, #gt, #pred, TP, FP, FN, recall_img, bucket)
  - summary.txt                  (dataset paths, thresholds, global P/R/F1 and counts)

Usage:
  python 09_eval_yolo_save_to_drive.py \
    --weights runs_yolo/gtsdb_yolov8n/weights/best.pt \
    --data /content/drive/MyDrive/gtsdb_yolo/gtsdb_yolo.yaml \
    --split val \
    --imgsz 512 \
    --conf 0.25 \
    --iou 0.5 \
    --device 0 \
    --success_recall_thr 0.5 \
    --min_tp 1 \
    --out_root /content/drive/MyDrive/yolo_val_vis
"""

import argparse
from pathlib import Path
import yaml
import glob
import cv2
import numpy as np
from ultralytics import YOLO

# ----------------- helpers -----------------

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def yolo_label_path(img_path, labels_root):
    stem = Path(img_path).stem
    return Path(labels_root) / f"{stem}.txt"

def read_yolo_labels(txt_path):
    """
    YOLO .txt: cls cx cy w h (normalized)
    Returns: Nx5 array [cls, cx, cy, w, h], float (empty if file missing/empty)
    """
    if not Path(txt_path).exists():
        return np.zeros((0,5), dtype=np.float32)
    lines = [ln.strip() for ln in Path(txt_path).read_text().splitlines() if ln.strip()]
    out = []
    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            continue
        try:
            c = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:])
            out.append([c, cx, cy, w, h])
        except:
            continue
    if not out:
        return np.zeros((0,5), dtype=np.float32)
    return np.array(out, dtype=np.float32)

def denorm_xyxy(lbls, W, H):
    """
    lbls: Nx5 [cls, cx, cy, w, h] normalized
    Returns: (xyxy boxes Nx4 float32, classes N int)
    """
    if lbls.shape[0] == 0:
        return np.zeros((0,4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    cls = lbls[:,0].astype(np.int32)
    cx = lbls[:,1] * W
    cy = lbls[:,2] * H
    bw = lbls[:,3] * W
    bh = lbls[:,4] * H
    x1 = (cx - bw/2.0).clip(0, W-1)
    y1 = (cy - bh/2.0).clip(0, H-1)
    x2 = (cx + bw/2.0).clip(0, W-1)
    y2 = (cy + bh/2.0).clip(0, H-1)
    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
    return boxes, cls

def iou_matrix(a, b):
    """a: (Na,4) b:(Nb,4) xyxy -> IoU (Na x Nb)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    A, B = a.shape[0], b.shape[0]
    area_a = ((a[:,2]-a[:,0]).clip(min=0) * (a[:,3]-a[:,1]).clip(min=0))
    area_b = ((b[:,2]-b[:,0]).clip(min=0) * (b[:,3]-b[:,1]).clip(min=0))
    iou = np.zeros((A, B), dtype=np.float32)
    for i in range(A):
        xx1 = np.maximum(a[i,0], b[:,0])
        yy1 = np.maximum(a[i,1], b[:,1])
        xx2 = np.minimum(a[i,2], b[:,2])
        yy2 = np.minimum(a[i,3], b[:,3])
        w = (xx2 - xx1).clip(min=0); h = (yy2 - yy1).clip(min=0)
        inter = w * h
        union = area_a[i] + area_b - inter
        v = union > 0
        iou[i, v] = inter[v] / union[v]
    return iou

def greedy_match(gt_boxes, pred_boxes, pred_scores, iou_thr=0.5, class_gt=None, class_pred=None):
    """
    Greedy match by score (desc). Optional class-aware matching if class arrays provided.
    Returns: tp_idx (pred indices), fp_idx (pred indices), fn_idx (gt indices)
    """
    if len(pred_boxes) == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.arange(len(gt_boxes))
    order = np.argsort(-pred_scores)
    pb = pred_boxes[order]
    iou = iou_matrix(gt_boxes, pb)
    gt_used = np.zeros(len(gt_boxes), dtype=bool)
    pr_used = np.zeros(len(pb), dtype=bool)

    for j in range(len(pb)):
        # Best GT for this pred
        gi = np.argmax(iou[:, j]) if len(gt_boxes) else None
        if gi is None: 
            continue
        if iou[gi, j] >= iou_thr and not gt_used[gi]:
            if class_gt is not None and class_pred is not None:
                if class_gt[gi] != class_pred[order[j]]:
                    continue
            gt_used[gi] = True
            pr_used[j] = True

    tp_sorted = np.where(pr_used)[0]
    fp_sorted = np.where(~pr_used)[0]
    fn_idx = np.where(~gt_used)[0]
    # map tp/fp back to original pred indices
    tp_idx = order[tp_sorted]
    fp_idx = order[fp_sorted]
    return tp_idx, fp_idx, fn_idx

def draw_boxes(img_bgr, boxes, color, label=None, scores=None, thickness=2):
    for idx, b in enumerate(boxes):
        x1,y1,x2,y2 = map(int, b)
        cv2.rectangle(img_bgr, (x1,y1), (x2,y2), color, thickness)
        txt = label if label else ""
        if scores is not None and idx < len(scores) and label in ("TP","FP"):
            txt = f"{label} {scores[idx]:.2f}"
        if txt:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            y0 = max(0, y1 - th - 6)
            cv2.rectangle(img_bgr, (x1, y0), (x1 + tw + 6, y0 + th + 4), color, -1)
            cv2.putText(img_bgr, txt, (x1 + 3, y0 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

def make_side_by_side(img_bgr, gt_xyxy, tp_xyxy, tp_scores, fp_xyxy, fp_scores, fn_xyxy):
    left = img_bgr.copy()
    right = img_bgr.copy()
    # Left: GT in cyan
    draw_boxes(left, gt_xyxy, (255,255,0), "GT")
    # Right: TP/FP/FN
    draw_boxes(right, tp_xyxy, (0,255,0), "TP", tp_scores)
    draw_boxes(right, fp_xyxy, (0,0,255), "FP", fp_scores)
    draw_boxes(right, fn_xyxy, (0,255,255), "FN")
    if left.shape[:2] != right.shape[:2]:
        right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_LINEAR)
    composite = np.hstack([left, right])
    # Titles
    cv2.putText(composite, "Ground Truth (GT)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(composite, "Ground Truth (GT)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 1)
    right_title_x = left.shape[1] + 10
    cv2.putText(composite, "Predictions (TP/FP/FN)", (right_title_x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(composite, "Predictions (TP/FP/FN)", (right_title_x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 1)
    return composite

# ----------------- main -----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="Path to YOLOv8 weights (e.g., best.pt)")
    ap.add_argument("--data", type=str, required=True, help="Dataset YAML path")
    ap.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for matching (NOT NMS)")
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--success_recall_thr", type=float, default=0.5)
    ap.add_argument("--min_tp", type=int, default=1)
    ap.add_argument("--out_root", type=str, required=True)
    args = ap.parse_args()

    # Paths from YAML
    y = load_yaml(args.data)
    base = Path(y.get("path", Path(args.data).parent))
    imgs_dir = base / y["train" if args.split=="train" else args.split]
    labels_dir = base / "labels" / args.split
    # imgs_dir may be relative string like "images/val"
    if not imgs_dir.exists():
        imgs_dir = base / y[args.split]  # try raw value
    if not labels_dir.exists():
        labels_dir = base / "labels" / args.split

    img_paths = sorted(glob.glob(str(Path(imgs_dir) / "*.jpg"))) + \
                sorted(glob.glob(str(Path(imgs_dir) / "*.png"))) + \
                sorted(glob.glob(str(Path(imgs_dir) / "*.jpeg")))

    if not img_paths:
        raise SystemExit(f"No images found under: {imgs_dir}")

    # Output dirs
    out_root = Path(args.out_root)
    dir_all = out_root / "all"
    dir_success = out_root / "success"
    dir_low = out_root / "low_or_none"
    for d in (dir_all, dir_success, dir_low):
        d.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "per_image_report.csv"
    summary_path = out_root / "summary.txt"

    # Model
    model = YOLO(args.weights)

    total_TP = total_FP = total_FN = 0
    total_preds = 0
    total_gts = 0

    import csv as _csv
    with open(csv_path, "w", newline="") as fcsv:
        writer = _csv.writer(fcsv)
        writer.writerow(["image_name", "num_gt", "num_pred", "TP", "FP", "FN", "recall_img", "bucket"])

        for ip in img_paths:
            img_bgr = cv2.imread(ip, cv2.IMREAD_COLOR)
            if img_bgr is None:
                print(f"[WARN] Could not read image: {ip}")
                continue
            H, W = img_bgr.shape[:2]

            # Ground truth
            gt_lbls = read_yolo_labels(yolo_label_path(ip, labels_dir))
            gt_xyxy, gt_cls = denorm_xyxy(gt_lbls, W, H)

            # Predict
            res = model.predict(
                source=ip, imgsz=args.imgsz, conf=args.conf, device=args.device,
                iou=0.7,  # NMS IoU (independent of matching IoU below)
                verbose=False
            )[0]
            if res is None or res.boxes is None:
                pred_xyxy = np.zeros((0,4), dtype=np.float32)
                pred_scores = np.zeros((0,), dtype=np.float32)
                pred_cls = np.zeros((0,), dtype=np.int32)
            else:
                pred_xyxy = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                pred_scores = res.boxes.conf.cpu().numpy().astype(np.float32)
                pred_cls = res.boxes.cls.cpu().numpy().astype(np.int32) if res.boxes.cls is not None else np.zeros((len(pred_xyxy),), dtype=np.int32)

            # Filter by score (for visualization/metrics)
            keep = pred_scores >= args.conf
            pred_xyxy_f = pred_xyxy[keep]
            pred_scores_f = pred_scores[keep]
            pred_cls_f = pred_cls[keep]

            # Greedy match (class-aware if multi-class)
            class_aware = (len(np.unique(gt_cls)) > 1) or (len(np.unique(pred_cls_f)) > 1)
            if class_aware:
                tp_idx, fp_idx, fn_idx = greedy_match(gt_xyxy, pred_xyxy_f, pred_scores_f, iou_thr=args.iou,
                                                      class_gt=gt_cls, class_pred=pred_cls_f)
            else:
                tp_idx, fp_idx, fn_idx = greedy_match(gt_xyxy, pred_xyxy_f, pred_scores_f, iou_thr=args.iou)

            TP = len(tp_idx); FP = len(fp_idx); FN = len(fn_idx)
            num_pred = len(pred_xyxy_f); num_gt = len(gt_xyxy)
            recall_img = (TP / num_gt) if num_gt > 0 else (1.0 if num_pred == 0 else 0.0)

            total_TP += TP; total_FP += FP; total_FN += FN
            total_preds += num_pred; total_gts += num_gt

            # Build side-by-side panel
            tp_boxes = pred_xyxy_f[tp_idx] if TP > 0 else np.zeros((0,4))
            fp_boxes = pred_xyxy_f[fp_idx] if FP > 0 else np.zeros((0,4))
            fn_boxes = gt_xyxy[fn_idx]     if FN > 0 else np.zeros((0,4))
            tp_scores = pred_scores_f[tp_idx] if TP > 0 else []
            fp_scores = pred_scores_f[fp_idx] if FP > 0 else []

            composite = make_side_by_side(img_bgr, gt_xyxy, tp_boxes, tp_scores, fp_boxes, fp_scores, fn_boxes)

            # Decide bucket
            is_success = (recall_img >= args.success_recall_thr) and (TP >= args.min_tp)
            bucket = "success" if is_success else "low_or_none"

            name = Path(ip).name
            out_all = dir_all / f"IMG_{name}.png"
            cv2.imwrite(str(out_all), composite)
            out_bucket = (dir_success if is_success else dir_low) / f"IMG_{name}.png"
            cv2.imwrite(str(out_bucket), composite)

            writer.writerow([name, num_gt, num_pred, TP, FP, FN, f"{recall_img:.4f}", bucket])

    # Global metrics
    precision = total_TP / max(1, total_TP + total_FP)
    recall = total_TP / max(1, total_TP + total_FN)
    f1 = (2 * precision * recall) / max(1e-8, (precision + recall))

    summary = []
    summary.append("==== YOLOv8 Validation Visual Report ====")
    summary.append(f"Split:                {args.split}")
    summary.append(f"Dataset images dir:   {imgs_dir}")
    summary.append(f"Dataset labels dir:   {labels_dir}")
    summary.append(f"imgsz:                {args.imgsz}")
    summary.append(f"score threshold:      {args.conf}")
    summary.append(f"IoU (matching):       {args.iou}")
    summary.append(f"Success rule:         recall_img >= {args.success_recall_thr} and TP >= {args.min_tp}")
    summary.append("")
    summary.append(f"GT boxes total:       {total_gts}")
    summary.append(f"Pred boxes total:     {total_preds}")
    summary.append(f"TP: {total_TP}  FP: {total_FP}  FN: {total_FN}")
    summary.append(f"Precision:            {precision:.4f}")
    summary.append(f"Recall:               {recall:.4f}")
    summary.append(f"F1-score:             {f1:.4f}")
    summary.append("")
    summary.append(f"Saved ALL panels:     {dir_all}")
    summary.append(f"Saved SUCCESS:        {dir_success}")
    summary.append(f"Saved LOW/None:       {dir_low}")
    summary.append(f"Per-image CSV:        {csv_path}")

    summary_text = "\n".join(summary) + "\n"
    summary_path.write_text(summary_text)
    print(summary_text)

if __name__ == "__main__":
    main()
