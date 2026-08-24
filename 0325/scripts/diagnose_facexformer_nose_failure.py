from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from lipsync_postprocess.parsing import NOSE_LABEL, _preprocess_frames, build_face_parser


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize FaceXFormer nose parsing failures across nearby frames.")
    parser.add_argument("--frame-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--facexformer-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[128, 129, 130, 131, 132])
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def largest_component(mask: np.ndarray) -> tuple[np.ndarray, int]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask > 0), connectivity=8)
    if count <= 1:
        return np.zeros_like(mask, dtype=np.uint8), 0
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.uint8(labels == component), int(stats[component, cv2.CC_STAT_AREA])


def header(panel: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    top = np.full((42, panel.shape[1], 3), 14, dtype=np.uint8)
    cv2.putText(top, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(top, subtitle, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 230, 255), 1, cv2.LINE_AA)
    return np.vstack([top, panel])


def main() -> None:
    args = parse_args()
    paths = [args.frame_dir.resolve() / f"{index:06d}.png" for index in args.frames]
    frames = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in paths]
    if any(frame is None for frame in frames):
        missing = [str(path) for path, frame in zip(paths, frames) if frame is None]
        raise FileNotFoundError(missing)

    parser = build_face_parser(
        "facexformer",
        args.checkpoint,
        device=args.device,
        facexformer_root=args.facexformer_root,
    )
    tensors, _ = _preprocess_frames(frames, parser)
    device = next(parser.parameters()).device
    with torch.inference_mode():
        logits = parser(torch.stack(tensors).to(device))[0].float()
    probabilities = logits.softmax(dim=1)[:, NOSE_LABEL].cpu().numpy()
    predictions = logits.argmax(dim=1).byte().cpu().numpy()

    rows = []
    for frame_index, frame, probability, prediction in zip(args.frames, frames, probabilities, predictions):
        height, width = frame.shape[:2]
        probability = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)
        prediction = cv2.resize(prediction, (width, height), interpolation=cv2.INTER_NEAREST)
        raw = np.uint8(prediction == NOSE_LABEL)
        component, area = largest_component(raw)
        raw_view = frame.copy()
        raw_view[raw > 0] = cv2.addWeighted(raw_view[raw > 0], 0.35, np.full_like(raw_view[raw > 0], (0, 220, 255)), 0.65, 0)
        heat = cv2.applyColorMap(np.uint8(np.clip(probability, 0.0, 1.0) * 255.0), cv2.COLORMAP_TURBO)
        component_view = frame.copy()
        component_view[component > 0] = cv2.addWeighted(
            component_view[component > 0],
            0.35,
            np.full_like(component_view[component > 0], (0, 255, 0)),
            0.65,
            0,
        )
        rows.append(
            np.hstack(
                [
                    header(frame, f"FRAME {frame_index:04d}"),
                    header(raw_view, "Nose argmax", f"pixels={int(raw.sum())}"),
                    header(heat, "Nose probability", f"max={float(probability.max()):.3f}"),
                    header(component_view, "Largest component", f"area={area}"),
                ]
            )
        )

    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output.resolve()), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(args.output.resolve())


if __name__ == "__main__":
    main()
