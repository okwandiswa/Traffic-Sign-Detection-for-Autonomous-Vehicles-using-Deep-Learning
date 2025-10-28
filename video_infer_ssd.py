# 07_video_infer_ssd.py
# Run SSD inference on a video/webcam and save an annotated MP4 with class label text.
import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import torch

from build_model import build_model  # your SSD512-VGG16 builder

def parse_source(src: str):
    try:
        return int(src)  # webcam index
    except ValueError:
        return src       # file path

def to_tensor_float01(chw_rgb_uint8: np.ndarray, device):
    t = torch.from_numpy(chw_rgb_uint8)  # uint8 CHW
    t = t.float() / 255.0
    return [t.to(device)]

def run_infer(model, frame_bgr, device, infer_size=None):
    """Return boxes (Nx4 xyxy) and scores (N,) mapped to original frame size."""
    H, W = frame_bgr.shape[:2]
    if infer_size:
        resized = cv2.resize(frame_bgr, (infer_size, infer_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        images = to_tensor_float01(chw, device)
        with torch.no_grad():
            outputs = model(images)
        out = outputs[0]
        boxes = out.get("boxes"); scores = out.get("scores")
        if boxes is None or scores is None or len(boxes) == 0:
            return np.zeros((0,4), np.float32), np.zeros((0,), np.float32)
        boxes_np = boxes.detach().cpu().numpy().astype(np.float32)
        sx = W / float(infer_size); sy = H / float(infer_size)
        boxes_np[:, [0, 2]] *= sx; boxes_np[:, [1, 3]] *= sy
        scores_np = scores.detach().cpu().numpy().astype(np.float32)
        return boxes_np, scores_np
    else:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        images = to_tensor_float01(chw, device)
        with torch.no_grad():
            outputs = model(images)
        out = outputs[0]
        boxes = out.get("boxes"); scores = out.get("scores")
        if boxes is None or scores is None or len(boxes) == 0:
            return np.zeros((0,4), np.float32), np.zeros((0,), np.float32)
        return (boxes.detach().cpu().numpy().astype(np.float32),
                scores.detach().cpu().numpy().astype(np.float32))

def annotate(frame_bgr, boxes_xyxy, scores, conf_thr=0.25, label_text="traffic_sign",
             color=(0,255,0), thickness=2):
    """Draw boxes with 'label_text score' when score >= conf_thr."""
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return frame_bgr
    img = frame_bgr.copy()
    for i, b in enumerate(boxes_xyxy):
        s = float(scores[i]) if scores is not None and i < len(scores) else 0.0
        if s < conf_thr:
            continue
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        txt = f"{label_text} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        y0 = max(0, y1 - th - 6)
        cv2.rectangle(img, (x1, y0), (x1 + tw + 6, y0 + th + 6), color, -1)
        cv2.putText(img, txt, (x1 + 3, y0 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)
    return img

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="Path to SSD .pth")
    ap.add_argument("--source", type=str, required=True, help="Video path or webcam index (e.g., 0)")
    ap.add_argument("--out_dir", type=str, default="runs_ssd/video_pred", help="Output directory")
    ap.add_argument("--out_name", type=str, default="out.mp4", help="Output MP4 file name")
    ap.add_argument("--imgsz", type=int, default=0, help="Optional inference size (square). 0 = native")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou", type=float, default=0.5, help="(parity only; SSD does built-in NMS)")
    ap.add_argument("--device", type=str, default="0", help='"cpu" or CUDA device id, e.g., "0"')
    ap.add_argument("--show", action="store_true", help="Show live window")
    ap.add_argument("--label", type=str, default="traffic_sign", help="Label text to draw on boxes")
    args = ap.parse_args()

    source = parse_source(args.source)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name

    # Probe video props
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open source: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS);  fps = fps if fps and fps > 1e-2 else 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if W == 0 or H == 0:
        ok, fr = cap.read()
        if not ok: raise SystemExit("ERROR: No frames available to infer size.")
        H, W = fr.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cap.release()

    # Load model
    device = torch.device("cuda:" + args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    model = build_model(load_detection_pretrain=False).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Stream
    cap = cv2.VideoCapture(source)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    t0 = time.time(); n_frames = 0
    infer_size = int(args.imgsz) if args.imgsz and int(args.imgsz) > 0 else None

    while True:
        ok, frame = cap.read()
        if not ok: break
        boxes_np, scores_np = run_infer(model, frame, device, infer_size=infer_size)
        annotated = annotate(frame, boxes_np, scores_np, conf_thr=args.conf, label_text=args.label)
        hud = f"SSD | imgsz={infer_size or 'native'} | conf={args.conf:.2f}"
        cv2.putText(annotated, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
        cv2.putText(annotated, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1)
        if (annotated.shape[1], annotated.shape[0]) != (W, H):
            annotated = cv2.resize(annotated, (W, H), interpolation=cv2.INTER_LINEAR)
        writer.write(annotated); n_frames += 1
        if args.show:
            cv2.imshow("SSD - video", annotated)
            if cv2.waitKey(1) & 0xFF == 27: break

    cap.release(); writer.release()
    if args.show: cv2.destroyAllWindows()
    dt = time.time() - t0
    if n_frames:
        print(f"\nSaved annotated video to: {out_path}")
        print(f"Processed {n_frames} frames in {dt:.2f}s (~{n_frames/max(dt,1e-6):.2f} FPS)")
    else:
        print("No frames processed (check your source).")

if __name__ == "__main__":
    main()
