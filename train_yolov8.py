# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 12:05:24 2025

@author: ArVrStudent
"""

# 02_train_yolov8.py
"""
Train YOLOv8 (single class: traffic_sign) on the prepared dataset.
"""
import argparse
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="/content/drive/MyDrive/gtsdb_yolo/gtsdb_yolo.yaml")
    ap.add_argument("--model", type=str, default="yolov8n.pt", help="base model")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", type=str, default="0")  # "cpu" or "0"
    ap.add_argument("--project", type=str, default="runs_yolo")
    ap.add_argument("--name", type=str, default="gtsdb_yolov8n")
    ap.add_argument("--optimizer", type=str, default="SGD")  # align with your SSD paper
    args = ap.parse_args()

    model = YOLO(args.model)  # will adapt head to nc=1 from data yaml
    r = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        optimizer=args.optimizer,
        verbose=True,
        exist_ok=True,
       
    )
    print("\nTraining complete.")
    print(f"Best weights: {r.save_dir}/weights/best.pt")
    print(f"Last weights: {r.save_dir}/weights/last.pt")

if __name__ == "__main__":
    main()
