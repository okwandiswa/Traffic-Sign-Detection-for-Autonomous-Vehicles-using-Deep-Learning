# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 12:06:25 2025

@author: ArVrStudent
"""

# 03_eval_yolov8.py
"""
Evaluate YOLOv8 model on the validation split (Precision/Recall/mAP).
"""
import argparse
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="path to best.pt or last.pt")
    ap.add_argument("--data", type=str, default="/content/gtsdb_yolo/gtsdb_yolo.yaml")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.50)
    args = ap.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        split="val"
    )
    
    print("\n--- Key Metrics (IoU=%.2f) ---" % args.iou)
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall:    {metrics.box.r:.4f}")
    print(f"mAP@0.5:   {metrics.box.map50:.4f}")
    print(f"mAP@0.5:.95 {metrics.box.map:.4f}")

if __name__ == "__main__":
    main()
