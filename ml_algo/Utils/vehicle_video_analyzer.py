import argparse
import json
import os
from typing import Dict, List, Tuple

import cv2
import torch
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a traffic video: detect vehicles per frame, count per lane, aggregate vehicle-time, and recommend priority."
    )
    parser.add_argument(
        "--input",
        default="",
        help="Path to input traffic video file or directory. If empty, will search in ml_algo/Data",
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.join("ml_algo", "Data"),
        help="Directory to search for a video when --input is empty or a directory (default: ml_algo/Data)",
    )
    parser.add_argument(
        "--output-video",
        default="",
        help="Optional path to save annotated video (e.g., output.mp4). Leave empty to skip",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional path to save JSON summary (e.g., summary.json). Leave empty to skip",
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
    parser.add_argument(
        "--every-n",
        type=int,
        default=1,
        help="Process every Nth frame to speed up (default: 1 processes all frames)",
    )
    return parser.parse_args()


def load_model(imgsz: int):
    model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    model.conf = 0.25
    model.iou = 0.45
    model.max_det = 1000
    model.classes = None
    model.eval()
    model._custom_imgsz = imgsz
    return model


def define_zones(frame_shape: Tuple[int, int, int]) -> Dict[str, Tuple[int, int, int, int]]:
    h, w = frame_shape[:2]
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
    det = results.xyxy[0]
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
    for zone_name in ["top", "bottom", "left", "right"]:
        if is_point_in_rect(cx, cy, zones[zone_name]):
            return zone_name
    return ""


def main():
    args = parse_args()

    # Resolve input path: if empty, or a directory, search for a video in data-dir
    resolved_input = args.input
    if not resolved_input:
        resolved_input = args.data_dir
    if os.path.isdir(resolved_input):
        # Find first video with common extensions
        exts = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
        candidates = []
        try:
            for name in os.listdir(resolved_input):
                lower = name.lower()
                if any(lower.endswith(ext) for ext in exts):
                    candidates.append(os.path.join(resolved_input, name))
        except FileNotFoundError:
            pass
        if not candidates:
            raise FileNotFoundError(f"No video files found in {resolved_input}")
        # Prefer filenames with 'traffic' if present, else first
        preferred = [p for p in candidates if "traffic" in os.path.basename(p).lower()]
        resolved_input = preferred[0] if preferred else sorted(candidates)[0]
    if not os.path.exists(resolved_input):
        raise FileNotFoundError(f"Input video not found: {resolved_input}")

    cap = cv2.VideoCapture(resolved_input)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {resolved_input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Read first frame to define zones
    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        cap.release()
        raise RuntimeError("Failed to read the first frame from the video")

    zones = define_zones(first_frame.shape)
    model = load_model(args.imgsz)
    allowed_vehicle_names = ["car", "motorcycle", "bus", "truck"]

    # Prepare writer if requested
    writer = None
    if args.output_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output_video, fourcc, fps, (width, height))

    # Aggregation metrics
    cumulative_vehicle_time: Dict[str, float] = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    sum_counts: Dict[str, int] = {"top": 0, "bottom": 0, "left": 0, "right": 0}
    max_counts: Dict[str, int] = {"top": 0, "bottom": 0, "left": 0, "right": 0}
    processed_frames = 0

    # Rewind to include the first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frame_index = 0
    pbar_total = total_frames if total_frames > 0 else None
    with tqdm(total=pbar_total, desc="Analyzing video", unit="frame") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if args.every_n > 1 and (frame_index % args.every_n != 0):
                frame_index += 1
                pbar.update(1)
                continue

            results = model(frame, size=getattr(model, "_custom_imgsz", 640))
            detections = filter_vehicle_detections(results, args.conf_thres, allowed_vehicle_names)

            lane_counts: Dict[str, int] = {"top": 0, "bottom": 0, "left": 0, "right": 0}
            for x1, y1, x2, y2, conf, cls_name in detections:
                zone_name = assign_to_zone(x1, y1, x2, y2, zones)
                if zone_name:
                    lane_counts[zone_name] += 1

                color = (0, 255, 255) if zone_name else (200, 200, 200)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{cls_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            # Update aggregates
            for name in lane_counts.keys():
                sum_counts[name] += lane_counts[name]
                if lane_counts[name] > max_counts[name]:
                    max_counts[name] = lane_counts[name]
                # vehicle-time approximated as count * frame_duration (seconds)
                frame_duration = (args.every_n / fps) if args.every_n > 1 else (1.0 / fps)
                cumulative_vehicle_time[name] += lane_counts[name] * frame_duration

            draw_zones(frame, zones, lane_counts)

            if writer is not None:
                writer.write(frame)

            processed_frames += 1
            frame_index += 1
            pbar.update(1)

    cap.release()
    if writer is not None:
        writer.release()

    # Decide recommendation: lane with highest cumulative vehicle-time
    recommended_lane = max(cumulative_vehicle_time.items(), key=lambda kv: kv[1])[0]

    summary = {
        "video_path": os.path.abspath(resolved_input),
        "fps": fps,
        "processed_frames": processed_frames,
        "every_n": args.every_n,
        "cumulative_vehicle_time_seconds": cumulative_vehicle_time,
        "average_count_per_frame": {k: (sum_counts[k] / max(processed_frames, 1)) for k in sum_counts},
        "max_count_in_any_frame": max_counts,
        "recommended_lane_to_prioritize": recommended_lane,
    }

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    # Print concise recommendation
    print(f"Recommended lane to prioritize: {recommended_lane}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()


