# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 15:00:45 2025

@author: ArVrStudent
"""

# 07_video_infer_yolov8.py
"""
Run YOLOv8 inference on a video (or webcam) and save an annotated MP4.

Examples:
  # From a video file
  python 07_video_infer_yolov8.py --weights runs_yolo/gtsdb_yolov8n/weights/best.pt \
      --source /content/input.mp4 --out_dir runs_yolo/video_pred --conf 0.25 --imgsz 512 --device 0

  # From webcam (index 0)
  python 07_video_infer_yolov8.py --weights runs_yolo/gtsdb_yolov8n/weights/best.pt \
      --source 0 --out_dir runs_yolo/video_pred --conf 0.25 --imgsz 512 --device 0 --show
"""

import argparse
from pathlib import Path
import time
import cv2
from ultralytics import YOLO

def parse_source(src: str):
    # If source is a digit, treat as webcam index
    try:
        idx = int(src)
        return idx
    except ValueError:
        return src

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="Path to YOLOv8 weights (e.g., best.pt)")
    ap.add_argument("--source", type=str, required=True, help="Video path or webcam index (e.g., 0)")
    ap.add_argument("--out_dir", type=str, default="runs_yolo/video_pred", help="Output directory")
    ap.add_argument("--out_name", type=str, default="out.mp4", help="Output MP4 file name")
    ap.add_argument("--imgsz", type=int, default=512, help="Inference size")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for NMS")
    ap.add_argument("--device", type=str, default="0", help='"cpu" or CUDA device id, e.g., "0"')
    ap.add_argument("--show", action="store_true", help="Show live window while processing")
    args = ap.parse_args()

    source = parse_source(args.source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name

    # Open video source for metadata (fps/size) and optional display
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1e-2:
        fps = 30.0  # fallback if metadata missing
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if W == 0 or H == 0:
        # if width/height not available yet, we’ll infer from first result frame
        W = H = None

    cap.release()

    # Prepare model
    model = YOLO(args.weights)

    # Use Ultralytics streaming predictor (handles video decoding internally)
    # stream=True yields per-frame Results objects
    t0 = time.time()
    results = model.predict(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        stream=True,
        verbose=False,
        save=False,       # we handle our own writing
        vid_stride=1
    )

    writer = None
    n_frames = 0
    for res in results:
        # res.orig_img is the original frame; res.plot() returns an annotated frame (numpy array)
        frame = res.plot()  # Typically BGR, suitable for cv2 VideoWriter
        if frame is None:
            continue

        if writer is None:
            # Initialize writer once we know frame size
            h, w = frame.shape[:2]
            if not W or not H:
                W, H = w, h
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

        # If model changed resolution, ensure output matches writer's size
        if (frame.shape[1], frame.shape[0]) != (W, H):
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)

        writer.write(frame)
        n_frames += 1

        if args.show:
            cv2.imshow("YOLOv8 - video", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                break

    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    dt = time.time() - t0
    if n_frames > 0:
        print(f"\nSaved annotated video to: {out_path}")
        print(f"Processed {n_frames} frames in {dt:.2f}s  (~{n_frames/max(dt,1e-6):.2f} FPS)")
    else:
        print("No frames processed (check your source).")

if __name__ == "__main__":
    main()
