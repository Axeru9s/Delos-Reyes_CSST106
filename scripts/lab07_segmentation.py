"""Lab Activity 7: Segmentation Techniques (Standalone Script).

Requirements:
    pip install opencv-python numpy pillow torch torchvision

Examples:
    python lab07_segmentation.py --image path/to/image.png --method compare
    python lab07_segmentation.py --image path/to/image.jpg --method semantic
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def run_watershed(image, mono, invert, distance_ratio):
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    smoothed = cv2.GaussianBlur(mono, (5, 5), 0)
    _, binary = cv2.threshold(smoothed, 0, 255, mode | cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), dtype=np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    background = cv2.dilate(opened, kernel, iterations=2)
    padded = cv2.copyMakeBorder(opened, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    seeds = ((distance > distance.max() * distance_ratio) * 255).astype(np.uint8)
    count, markers = cv2.connectedComponents(seeds)
    markers += 1
    markers[cv2.subtract(background, seeds) > 0] = 0
    cv2.watershed(image, markers)
    mask = np.zeros_like(image)
    palette = np.random.default_rng(106).integers(65, 255, (count + 1, 3), dtype=np.uint8)
    foreground = markers > 1
    mask[foreground] = palette[markers[foreground]]
    overlay = image.copy()
    overlay[foreground] = cv2.addWeighted(image, 0.55, mask, 0.45, 0)[foreground]
    overlay[markers == -1] = (145, 250, 100)
    return overlay, mask, len(np.unique(markers[foreground]))


def run_semantic(image, out):
    import torch
    from PIL import Image
    from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large

    weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
    model = lraspp_mobilenet_v3_large(weights=weights).eval()
    transform = weights.transforms(resize_size=None)
    categories = weights.meta["categories"]

    height, width = image.shape[:2]
    ratio = min(520 / min(height, width), 840 / max(height, width))
    size = (max(24, round(width * ratio)), max(24, round(height * ratio)))
    interp = cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR
    scaled = cv2.resize(image, size, interpolation=interp)
    pil = Image.fromarray(cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB))

    with torch.inference_mode():
        labels = model(transform(pil).unsqueeze(0))["out"][0].argmax(0).cpu().numpy().astype("uint8")

    labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
    count = np.bincount(labels.ravel(), minlength=len(categories))
    palette = np.random.default_rng(106).integers(55, 255, (len(categories), 3), dtype=np.uint8)
    palette[0] = (0, 0, 0)
    colors = palette[labels]
    overlay = image.copy()
    foreground = labels != 0
    overlay[foreground] = cv2.addWeighted(image, 0.45, colors, 0.55, 0)[foreground]

    cv2.imwrite(str(out / "semantic.png"), overlay)
    cv2.imwrite(str(out / "semantic-mask.png"), colors)
    print("Semantic classes:")
    for idx, pixels in enumerate(count):
        if pixels:
            print(f"  - {categories[idx]}: {pixels / labels.size:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Lab 7: Segmentation Techniques")
    parser.add_argument("--image", required=True, help="Path to an input image")
    parser.add_argument("--method", choices=["compare", "global", "otsu", "adaptive", "watershed", "edge", "semantic"], default="compare")
    parser.add_argument("--polarity", choices=["bright", "dark"], default="bright")
    parser.add_argument("--threshold", type=int, default=125)
    parser.add_argument("--block-size", type=int, default=31)
    parser.add_argument("--offset", type=int, default=4)
    parser.add_argument("--seed-ratio", type=float, default=0.60)
    parser.add_argument("--output-dir", default="outputs/lab07")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "original.png"), image)

    if args.method == "semantic":
        run_semantic(image, out)
        print(f"Saved outputs to {out.resolve()}")
        return

    mono = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    invert = args.polarity == "dark"
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    if args.method in ("compare", "global"):
        _, mask = cv2.threshold(mono, args.threshold, 255, mode)
        cv2.imwrite(str(out / "global.png"), mask)
    if args.method in ("compare", "otsu"):
        cutoff, mask = cv2.threshold(mono, 0, 255, mode | cv2.THRESH_OTSU)
        cv2.imwrite(str(out / "otsu.png"), mask)
        print(f"Otsu threshold: {cutoff:.0f}")
    if args.method in ("compare", "adaptive"):
        block = args.block_size if args.block_size % 2 == 1 else args.block_size + 1
        mask = cv2.adaptiveThreshold(mono, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, block, args.offset)
        cv2.imwrite(str(out / "adaptive.png"), mask)
    if args.method in ("compare", "watershed"):
        overlay, mask, regions = run_watershed(image, mono, invert, args.seed_ratio)
        cv2.imwrite(str(out / "watershed.png"), overlay)
        cv2.imwrite(str(out / "watershed-mask.png"), mask)
        print(f"Watershed regions: {regions}")
    if args.method in ("compare", "edge"):
        edges = cv2.Canny(cv2.GaussianBlur(mono, (5, 5), 0), 50, 150)
        joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        mask = np.zeros_like(mono)
        retained = [c for c in contours if cv2.contourArea(c) >= 16]
        cv2.drawContours(mask, retained, -1, 255, cv2.FILLED)
        cv2.imwrite(str(out / "edges.png"), edges)
        cv2.imwrite(str(out / "contour-mask.png"), mask)
        print(f"Retained contours: {len(retained)}")

    print(f"Saved outputs to {out.resolve()}")


if __name__ == "__main__":
    main()
