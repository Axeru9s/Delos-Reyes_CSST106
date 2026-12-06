"""Lab Activity 6: YOLO11n Object Detection (Standalone Script).

Requirements:
    pip install ultralytics opencv-python

Example:
    python lab06_yolo_detection.py --image path/to/image.jpg --confidence 0.25
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Lab 6: YOLO11n Object Detection")
    parser.add_argument("--image", required=True, help="Path to an input image")
    parser.add_argument("--confidence", type=float, default=0.25, help="Confidence threshold (0.01-1.0)")
    parser.add_argument("--weights", default="models/yolo11n.pt", help="Path to YOLO11n weights")
    parser.add_argument("--output-dir", default="outputs/lab06")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    Path(args.weights).parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights, task="detect")
    prediction = model.predict(image, conf=args.confidence, imgsz=640, device="cpu", verbose=False)[0]

    annotated = image.copy()
    line = max(1, round(max(image.shape[:2]) / 450))
    font = max(0.42, line * 0.42)
    print(f"Detections ({len(prediction.boxes)}):")
    for coords, score, category in zip(
        prediction.boxes.xyxy.tolist(),
        prediction.boxes.conf.tolist(),
        prediction.boxes.cls.tolist(),
    ):
        x1, y1, x2, y2 = map(round, coords)
        label = prediction.names[int(category)]
        color = (109, 242, 160)
        text = f"{label} {score:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line)
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, line)
        bottom = max(height + 6, y1)
        cv2.rectangle(annotated, (x1, bottom - height - 6), (x1 + width + 6, bottom), color, -1)
        cv2.putText(annotated, text, (x1 + 3, bottom - 3), cv2.FONT_HERSHEY_SIMPLEX, font,
                    (16, 29, 22), line, cv2.LINE_AA)
        print(f"  - {label}: {score:.1%} at ({x1}, {y1}) - ({x2}, {y2})")

    cv2.imwrite(str(out / "original.png"), image)
    cv2.imwrite(str(out / "detection.png"), annotated)
    print(f"Saved outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
