# -*- coding: utf-8 -*-
"""
Created on Tue Sep  2 11:11:50 2025

@author: ArVrStudent
"""

# 09_eval_ssd_save_to_drive.py
"""
Run SSD over a full split and SAVE side-by-side panels (GT vs Predictions) to Google Drive.

Outputs (under --out_root, e.g., /content/drive/MyDrive/ssd_val_vis):
  - all/IMG_<key>.png           (LEFT: GT only; RIGHT: TP/FP/FN with scores)
  - success/IMG_<key>.png       (meets success rule)
  - low_or_none/IMG_<key>.png   (fails success rule)
  - per_image_report.csv        (image_key, #gt, #pred, TP, FP, FN, recall_img, bucket)
  - summary.txt

Colors:
  - GT (left panel): CYAN
  - TP (right panel): GREEN (with "TP <score>")
  - FP (right panel): RED   (with "FP <score>")
  - FN (right panel): YELLOW (with "FN")

Success rule (per image):
  recall_img >= --success_recall_thr  AND  TP >= --min_tp

Usage example:
  python 09_eval_ssd_save_to_drive.py \
    --weights /content/drive/MyDrive/gtsdb_voc/ssd512_vgg16_gtsdb.pth \
    --split test \
    --batch 8 \
    --score_thresh 0.25 \
    --iou 0.5 \
    --success_recall_thr 0.5 \
    --min_tp 1 \
    --out_root /content/drive/MyDrive/ssd_val_vis
"""

import argparse
from pathlib import Path
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import cv2

from build_model import build_model
from dataset_voc import VOCDataset, collate_fn
from transforms import EvalTransform

# ---------- helpers ----------

def to_float01(images):
    out = []
    for img in images:
        out.append(img.float() / 255.0 if img.dtype == torch.uint8 else img.float())
    return out

def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = a.astype(np.float32); b = b.astype(np.float32)
    A, B = a.shape[0], b.shape[0]
    area_a = (a[:,2]-a[:,0]).clip(min=0) * (a[:,3]-a[:,1]).clip(min=0)
    area_b = (b[:,2]-b[:,0]).clip(min=0) * (b[:,3]-b[:,1]).clip(min=0)
    iou = np.zeros((A, B), dtype=np.float32)
    for i in range(A):
        xx1 = np.maximum(a[i,0], b[:,0])
        yy1 = np.maximum(a[i,1], b[:,1])
        xx2 = np.minimum(a[i,2], b[:,2])
        yy2 = np.minimum(a[i,3], b[:,3])
        w = (xx2 - xx1).clip(min=0); h = (yy2 - yy1).clip(min=0)
        inter = w * h
        union = area_a[i] + area_b - inter
        valid = union > 0
        iou[i, valid] = inter[valid] / union[valid]
    return iou

def match_tp_fp_fn(gt_boxes, pred_boxes, pred_scores, iou_thr=0.5):
    """
    Greedy match: sort preds by score desc; match to best GT IoU>=thr if available.
    Returns indices w.r.t. *filtered preds order*: tp_idx, fp_idx, fn_idx, pairs
    """
    if len(pred_boxes) == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.arange(len(gt_boxes)), []
    order = np.argsort(-pred_scores)
    pb = pred_boxes[order]
    ious = iou_matrix(gt_boxes, pb)
    gt_m = np.zeros(len(gt_boxes), dtype=bool)
    pr_m = np.zeros(len(pb), dtype=bool)
    pairs = []
    for j in range(len(pb)):
        if len(gt_boxes) == 0:
            break
        gi = np.argmax(ious[:, j])
        if ious[gi, j] >= iou_thr and not gt_m[gi]:
            gt_m[gi] = True
            pr_m[j] = True
            pairs.append((gi, j))
    tp_idx_sorted = np.where(pr_m)[0]
    fp_idx_sorted = np.where(~pr_m)[0]
    fn_idx = np.where(~gt_m)[0]
    # map back to original pre-filter order
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    tp_idx = order[tp_idx_sorted]
    fp_idx = order[fp_idx_sorted]
    pairs = [(gi, order[j]) for (gi, j) in pairs]
    return tp_idx, fp_idx, fn_idx, pairs

def draw_boxes(img_bgr, boxes, color, label=None, scores=None, thickness=2):
    """
    Draw bounding boxes with optional label and score.
    label: e.g., "TP", "FP", "FN"  (left panel GT uses "GT")
    scores: array-like of same length as boxes (only used for TP/FP)
    """
    for idx, b in enumerate(boxes):
        x1,y1,x2,y2 = map(int, b)
        cv2.rectangle(img_bgr, (x1,y1), (x2,y2), color, thickness)
        txt = label if label else ""
        if scores is not None and idx < len(scores) and (label == "TP" or label == "FP"):
            txt = f"{label} {scores[idx]:.2f}"
        if txt:
            (tw, th), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            y0 = max(0, y1 - th - 6)
            cv2.rectangle(img_bgr, (x1, y0), (x1 + tw + 6, y0 + th + 4), color, -1)
            cv2.putText(img_bgr, txt, (x1 + 3, y0 + th),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

def tensor_to_bgr(img_t):
    # img_t: CHW, float [0,1] or uint8
    img = img_t.detach().cpu().numpy()
    if img.dtype != np.float32 and img.dtype != np.float64:
        img = img.astype(np.float32) / 255.0
    img = np.clip(img, 0.0, 1.0)
    img = (img * 255).round().astype(np.uint8)
    img = np.transpose(img, (1, 2, 0))  # HWC RGB
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def make_side_by_side(img_bgr, gt_np, tp_boxes, tp_scores, fp_boxes, fp_scores, fn_boxes):
    """
    Returns a side-by-side composite: LEFT (GT only, cyan) | RIGHT (TP/FP/FN, colored)
    """
    left = img_bgr.copy()
    right = img_bgr.copy()

    # Left panel: GT only (cyan)
    draw_boxes(left, gt_np, (255, 255, 0), "GT")  # cyan-ish (BGR)

    # Right panel: TP/FP/FN
    draw_boxes(right, tp_boxes, (0, 255, 0), "TP", tp_scores)     # green
    draw_boxes(right, fp_boxes, (0, 0, 255), "FP", fp_scores)     # red
    draw_boxes(right, fn_boxes, (0, 255, 255), "FN")              # yellow

    # Stack horizontally
    h = max(left.shape[0], right.shape[0])
    # ensure same size
    if left.shape[:2] != right.shape[:2]:
        right = cv2.resize(right, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_LINEAR)
    composite = np.hstack([left, right])

    # Titles on top of panels
    cv2.putText(composite, "Ground Truth (GT)", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(composite, "Ground Truth (GT)", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 1)

    right_title_x = left.shape[1] + 10
    cv2.putText(composite, "Predictions (TP/FP/FN)", (right_title_x, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    cv2.putText(composite, "Predictions (TP/FP/FN)", (right_title_x, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 1)
    return composite

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="Path to SSD .pth")
    ap.add_argument("--split", type=str, default="test", choices=["train", "test"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--score_thresh", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--success_recall_thr", type=float, default=0.5,
                    help="Per-image recall threshold to be 'successful'")
    ap.add_argument("--min_tp", type=int, default=1,
                    help="Minimum TP detections to be 'successful'")
    ap.add_argument("--out_root", type=str, required=True,
                    help="OUTPUT ROOT (e.g., /content/drive/MyDrive/ssd_val_vis)")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    dir_all = out_root / "all"
    dir_success = out_root / "success"
    dir_low = out_root / "low_or_none"
    for d in [dir_all, dir_success, dir_low]:
        d.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "per_image_report.csv"
    summary_path = out_root / "summary.txt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(load_detection_pretrain=False).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    ds = VOCDataset(args.split, transforms=EvalTransform())
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)

    total_TP = total_FP = total_FN = 0
    total_preds = 0
    total_gts = 0

    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["image_key", "num_gt", "num_pred", "TP", "FP", "FN", "recall_img", "bucket"])

        with torch.no_grad():
            running_idx = 0
            for images, targets in tqdm(dl, ncols=100, desc=f"Eval {args.split}"):
                images = [img.to(device) for img in images]
                images = to_float01(images)

                outputs = model(images)

                for i, out in enumerate(outputs):
                    boxes = out.get("boxes")
                    scores = out.get("scores")
                    if boxes is None or scores is None:
                        boxes_np = np.zeros((0,4), dtype=np.float32)
                        scores_np = np.zeros((0,), dtype=np.float32)
                    else:
                        boxes_np = boxes.detach().cpu().numpy()
                        scores_np = scores.detach().cpu().numpy()

                    # score filter for base metrics/visuals
                    keep = scores_np >= args.score_thresh
                    boxes_f = boxes_np[keep]
                    scores_f = scores_np[keep]

                    gt_boxes = targets[i].get("boxes")
                    gt_np = gt_boxes.detach().cpu().numpy() if gt_boxes is not None else np.zeros((0,4), dtype=np.float32)

                    tp_idx, fp_idx, fn_idx, _ = match_tp_fp_fn(gt_np, boxes_f, scores_f, iou_thr=args.iou)

                    TP = len(tp_idx)
                    FP = len(fp_idx)
                    FN = len(fn_idx)
                    num_pred = len(boxes_f)
                    num_gt = len(gt_np)
                    recall_img = (TP / num_gt) if num_gt > 0 else (1.0 if num_pred == 0 else 0.0)

                    total_TP += TP
                    total_FP += FP
                    total_FN += FN
                    total_preds += num_pred
                    total_gts += num_gt

                    # overlays (side-by-side)
                    img_bgr = tensor_to_bgr(images[i].detach().cpu())
                    tp_boxes = boxes_f[tp_idx] if TP > 0 else np.zeros((0,4))
                    fp_boxes = boxes_f[fp_idx] if FP > 0 else np.zeros((0,4))
                    fn_boxes = gt_np[fn_idx]   if FN > 0 else np.zeros((0,4))
                    tp_scores = scores_f[tp_idx] if TP > 0 else []
                    fp_scores = scores_f[fp_idx] if FP > 0 else []

                    composite = make_side_by_side(
                        img_bgr, gt_np,
                        tp_boxes, tp_scores,
                        fp_boxes, fp_scores,
                        fn_boxes
                    )

                    key = targets[i].get("image_id", torch.tensor([running_idx])).item() \
                          if isinstance(targets[i].get("image_id", None), torch.Tensor) \
                          else targets[i].get("image_id", running_idx)
                    running_idx += 1

                    # Decide bucket
                    is_success = (recall_img >= args.success_recall_thr) and (TP >= args.min_tp)
                    bucket = "success" if is_success else "low_or_none"

                    # Save images (all + bucket)
                    out_all = dir_all / f"IMG_{str(key)}.png"
                    cv2.imwrite(str(out_all), composite)
                    out_bucket = (dir_success if is_success else dir_low) / f"IMG_{str(key)}.png"
                    cv2.imwrite(str(out_bucket), composite)

                    # CSV row
                    writer.writerow([key, num_gt, num_pred, TP, FP, FN, f"{recall_img:.4f}", bucket])

    precision = total_TP / max(1, total_TP + total_FP)
    recall    = total_TP / max(1, total_TP + total_FN)
    f1        = (2 * precision * recall) / max(1e-8, (precision + recall))

    summary = []
    summary.append("==== SSD Validation Visual Report ====")
    summary.append(f"Split:              {args.split}")
    summary.append(f"IoU threshold:      {args.iou}")
    summary.append(f"Score threshold:    {args.score_thresh}")
    summary.append(f"Success rule:       recall_img >= {args.success_recall_thr} and TP >= {args.min_tp}")
    summary.append(f"GT boxes:           {total_gts}")
    summary.append(f"Pred boxes:         {total_preds}")
    summary.append(f"TP: {total_TP}  FP: {total_FP}  FN: {total_FN}")
    summary.append(f"Precision:          {precision:.4f}")
    summary.append(f"Recall:             {recall:.4f}")
    summary.append(f"F1-score:           {f1:.4f}")
    summary.append(f"Saved 'all'         -> {dir_all}")
    summary.append(f"Saved 'success'     -> {dir_success}")
    summary.append(f"Saved 'low_or_none' -> {dir_low}")
    summary.append(f"Per-image CSV:      {csv_path}")
    summary_path.write_text("\n".join(summary) + "\n")
    print("\n".join(summary))

if __name__ == "__main__":
    main()
