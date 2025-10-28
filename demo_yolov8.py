# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 12:07:11 2025

@author: ArVrStudent
"""

# 04_demo_yolov8.py
"""
Run YOLOv8 inference on a single image and save an annotated result.
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True)
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--out_dir", type=str, default="runs_yolo/pred")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model.predict(
        source=args.image,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        project=args.out_dir,
        name="",
        save=True,
        exist_ok=True,
        verbose=True
    )
    # Ultralytics saves annotated image under out_dir
    print(f"\nSaved annotated image(s) under: {args.out_dir}")

if __name__ == "__main__":
    main()
