"""
verify_kit.py — Run inference on a kit photo and verify against a manifest.

Usage:
    python scripts/verify_kit.py --image path/to/kit_photo.jpg --manifest manifests/fishing_kit.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


CONFIDENCE_THRESHOLD = 0.5   # Detections below this are flagged for manual review
REVIEW_THRESHOLD = 0.3        # Detections between this and CONFIDENCE_THRESHOLD are uncertain


def load_manifest(manifest_path: str) -> dict:
    """Load the expected kit contents from a JSON manifest."""
    with open(manifest_path) as f:
        return json.load(f)


def run_inference(model: YOLO, image_path: str) -> list[dict]:
    """Run YOLOv8 inference and return a list of detections."""
    results = model(image_path, conf=REVIEW_THRESHOLD)  # Low threshold to catch uncertain ones too
    detections = []

    for result in results:
        for box in result.boxes:
            detections.append({
                "class": result.names[int(box.cls)],
                "confidence": float(box.conf),
                "bbox": box.xyxy.tolist()[0],
            })

    return detections


def verify(detections: list[dict], manifest: dict) -> dict:
    """Compare detections to the manifest and return a verification report."""
    expected = manifest["components"]  # e.g. {"hook_worm": 1, "crankbait_red": 1, ...}

    # Split detections by confidence tier
    confirmed = [d for d in detections if d["confidence"] >= CONFIDENCE_THRESHOLD]
    uncertain = [d for d in detections if REVIEW_THRESHOLD <= d["confidence"] < CONFIDENCE_THRESHOLD]

    detected_counts = Counter(d["class"] for d in confirmed)

    missing = {}
    unexpected = {}
    correct = {}
    wrong_quantity = {}

    for component, expected_qty in expected.items():
        detected_qty = detected_counts.get(component, 0)
        if detected_qty == 0:
            missing[component] = expected_qty
        elif detected_qty < expected_qty:
            wrong_quantity[component] = {"expected": expected_qty, "detected": detected_qty}
        elif detected_qty > expected_qty:
            unexpected[component] = {"expected": expected_qty, "detected": detected_qty}
        else:
            correct[component] = detected_qty

    # Anything detected that isn't in the manifest at all
    for component, count in detected_counts.items():
        if component not in expected:
            unexpected[component] = {"expected": 0, "detected": count}

    passed = len(missing) == 0 and len(unexpected) == 0 and len(wrong_quantity) == 0

    return {
        "passed": passed,
        "correct": correct,
        "missing": missing,
        "unexpected": unexpected,
        "wrong_quantity": wrong_quantity,
        "needs_review": [d["class"] for d in uncertain],
    }


def print_report(report: dict):
    """Print a human-readable verification report."""
    status = "✅ PASS" if report["passed"] else "❌ FAIL"
    print(f"\n{'='*40}")
    print(f"  Kit Verification: {status}")
    print(f"{'='*40}")

    if report["correct"]:
        print("\n✔ Confirmed:")
        for item, qty in report["correct"].items():
            print(f"    {item} x{qty}")

    if report["missing"]:
        print("\n✘ Missing:")
        for item, qty in report["missing"].items():
            print(f"    {item} x{qty}")

    if report["wrong_quantity"]:
        print("\n⚠ Wrong quantity:")
        for item, counts in report["wrong_quantity"].items():
            print(f"    {item}: expected {counts['expected']}, found {counts['detected']}")

    if report["unexpected"]:
        print("\n⚠ Unexpected items:")
        for item, counts in report["unexpected"].items():
            print(f"    {item}: found {counts['detected']}, not in manifest")

    if report["needs_review"]:
        print("\n? Low confidence — manual review recommended:")
        for item in report["needs_review"]:
            print(f"    {item}")

    print()


def main():
    parser = argparse.ArgumentParser(description="Verify a kit photo against a manifest.")
    parser.add_argument("--image", required=True, help="Path to the kit photo")
    parser.add_argument("--manifest", required=True, help="Path to the kit manifest JSON")
    parser.add_argument("--model", default="models/fishing_kit_v1/weights/best.pt",
                        help="Path to trained model weights")
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"Model not found at {args.model}. Have you trained yet? Run scripts/train.py first.")
        return

    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    print(f"Running inference on: {args.image}")
    detections = run_inference(model, args.image)

    manifest = load_manifest(args.manifest)
    report = verify(detections, manifest)
    print_report(report)


if __name__ == "__main__":
    main()
