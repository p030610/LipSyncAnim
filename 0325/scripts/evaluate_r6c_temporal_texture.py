from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare normalized temporal texture change in paired renders.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lower-face-start", type=float, default=0.28)
    return parser.parse_args()


def read_gray(path: Path, lower_face_start: float) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        start = int(round(gray.shape[0] * lower_face_start))
        frames.append(gray[start:])
    capture.release()
    if len(frames) < 2:
        raise ValueError(f"Video has fewer than two frames: {path}")
    return frames


def metrics(frames: list[np.ndarray]) -> dict[str, float]:
    high = [cv2.Laplacian(frame, cv2.CV_32F, ksize=3) for frame in frames]
    spatial = np.asarray([np.mean(np.abs(value)) for value in high], np.float64)
    temporal_high = np.asarray(
        [np.mean(np.abs(current - previous)) for previous, current in zip(high, high[1:])],
        np.float64,
    )
    temporal_rgb = np.asarray(
        [np.mean(np.abs(current - previous)) for previous, current in zip(frames, frames[1:])],
        np.float64,
    )
    normalized = temporal_high / np.maximum((spatial[:-1] + spatial[1:]) * 0.5, 1e-8)
    return {
        "frames": len(frames),
        "spatial_high_frequency_mean": float(spatial.mean()),
        "temporal_high_frequency_mean": float(temporal_high.mean()),
        "normalized_temporal_high_frequency_mean": float(normalized.mean()),
        "normalized_temporal_high_frequency_p95": float(np.quantile(normalized, 0.95)),
        "temporal_luminance_mean": float(temporal_rgb.mean()),
    }


def main() -> None:
    args = parse_args()
    baseline_frames = read_gray(args.baseline, args.lower_face_start)
    candidate_frames = read_gray(args.candidate, args.lower_face_start)
    count = min(len(baseline_frames), len(candidate_frames))
    baseline = metrics(baseline_frames[:count])
    candidate = metrics(candidate_frames[:count])
    ratio = (
        candidate["normalized_temporal_high_frequency_mean"]
        / max(baseline["normalized_temporal_high_frequency_mean"], 1e-8)
    )
    report = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "lower_face_start": args.lower_face_start,
        "baseline_metrics": baseline,
        "candidate_metrics": candidate,
        "candidate_to_baseline_normalized_temporal_ratio": ratio,
        "gate": {"no_disproportionate_shimmer": ratio <= 1.15, "passed": ratio <= 1.15},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
