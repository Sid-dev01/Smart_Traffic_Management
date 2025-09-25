import argparse
from typing import Dict, List, Tuple

import cv2
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time vehicle detection and lane-wise counting using YOLOv5s and OpenCV"
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam index to open (default: 0)",
    )
    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.35,
        help="Confidence threshold for detections (default: 0.35)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size for YOLOv5 (default: 640)",
    )
    return parser.parse_args()


def load_model(imgsz: int):
    # Assumes yolov5 is installed and available via PyTorch Hub
    model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    model.conf = 0.25  # default inside model; we still filter later
    model.iou = 0.45
    model.max_det = 1000
    model.classes = None  # detect all, filter manually by label names
    model.eval()
    # imgsz can be set at inference call; retain here for convenience
    model._custom_imgsz = imgsz  # attribute for passing around
    return model


def define_zones(frame_shape: Tuple[int, int, int]) -> Dict[str, Tuple[int, int, int, int]]:
    h, w = frame_shape[:2]
    # Non-overlapping rectangular zones for a 4-way intersection view:
    # - top: upper band
    # - bottom: lower band
    # - left: vertical band on left
    # - right: vertical band on right
    band_h = int(0.22 * h)
    band_w = int(0.22 * w)

    zones = {
        "top": (int(0.05 * w), int(0.05 * h), int(0.95 * w), int(0.05 * h) + band_h),
        "bottom": (int(0.05 * w), h - band_h - int(0.05 * h), int(0.95 * w), h - int(0.05 * h)),
        "left": (int(0.05 * w), int(0.35 * h), int(0.05 * w) + band_w, int(0.65 * h)),
        "right": (w - band_w - int(0.05 * w), int(0.35 * h), w - int(0.05 * w), int(0.65 * h)),
    }
    return zones


def draw_zones(frame, zones: Dict[str, Tuple[int, int, int, int]], counts: Dict[str, int]) -> None:
    colors = {
        "top": (0, 255, 0),
        "bottom": (255, 0, 0),
        "left": (0, 165, 255),
        "right": (255, 255, 0),
    }
    for name, (x1, y1, x2, y2) in zones.items():
        color = colors.get(name, (0, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name}: {counts.get(name, 0)}"
        cv2.putText(
            frame,
            label,
            (x1 + 6, y1 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )


def is_point_in_rect(px: int, py: int, rect: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = rect
    return x1 <= px <= x2 and y1 <= py <= y2


def filter_vehicle_detections(results, conf_thres: float, allowed_names: List[str]):
    det = results.xyxy[0]  # [x1,y1,x2,y2,conf,cls]
    names = results.names
    filtered = []
    if det is None or len(det) == 0:
        return filtered
    for *xyxy, conf, cls_idx in det.tolist():
        if conf < conf_thres:
            continue
        class_name = names[int(cls_idx)]
        if class_name in allowed_names:
            x1, y1, x2, y2 = map(int, xyxy)
            filtered.append((x1, y1, x2, y2, float(conf), class_name))
    return filtered


def assign_to_zone(x1: int, y1: int, x2: int, y2: int, zones: Dict[str, Tuple[int, int, int, int]]) -> str:
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    # Priority order ensures single assignment without overlap issues
    for zone_name in ["top", "bottom", "left", "right"]:
        if is_point_in_rect(cx, cy, zones[zone_name]):
            return zone_name
    return ""


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {args.camera_index}")

    # Grab one frame to compute zones relative to frame size
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        raise RuntimeError("Failed to read initial frame from webcam")

    zones = define_zones(frame.shape)

    model = load_model(args.imgsz)
    allowed_vehicle_names = ["car", "motorcycle", "bus", "truck"]

    window_name = "YOLOv5 Vehicle Detection & Lane Counts (press 'q' to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # Inference
        results = model(frame, size=getattr(model, "_custom_imgsz", 640))

        # Filter vehicle-like detections
        detections = filter_vehicle_detections(results, args.conf_thres, allowed_vehicle_names)

        # Reset per-frame counts (represents current vehicles present per lane)
        lane_counts: Dict[str, int] = {"top": 0, "bottom": 0, "left": 0, "right": 0}

        # Draw detections and accumulate counts by zone membership (center point)
        for x1, y1, x2, y2, conf, cls_name in detections:
            zone_name = assign_to_zone(x1, y1, x2, y2, zones)
            if zone_name:
                lane_counts[zone_name] += 1

            color = (0, 255, 255) if zone_name else (200, 200, 200)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name} {conf:.2f}"
            cv2.putText(
                frame,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        # Draw zones and counts overlay
        draw_zones(frame, zones, lane_counts)

        # Overall FPS (optional): YOLO results include timing but not directly here
        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


