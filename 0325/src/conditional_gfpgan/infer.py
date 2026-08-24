from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .dataset import ConditionalGFPGANDataset
from .model import ConditionalGFPGANEnhancer
from .model_v2 import ConditionalGFPGANEnhancerV2


def tensor_image(tensor: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(
        np.clip(tensor.detach().cpu().permute(1, 2, 0).numpy(), 0, 1)
        * 255
        + 0.5
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Review conditional GFPGAN enhancer samples")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--indices", default="0,1,2,3,4")
    parser.add_argument("--vendor-root", default="0325/vendor/videoretalking/GFPGAN")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = payload.get("config", {})
    model_class = (
        ConditionalGFPGANEnhancerV2
        if payload.get("stage") == ConditionalGFPGANEnhancerV2.architecture_version
        else ConditionalGFPGANEnhancer
    )
    model = model_class(
        config.get("vendor_root", args.vendor_root)
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    dataset = ConditionalGFPGANDataset(args.manifest)
    indices = [int(value) for value in args.indices.split(",") if value.strip()]
    summary = []
    with torch.inference_mode():
        for index in indices:
            sample = dataset[index]
            tensor_keys = (
                "raw_face",
                "raw_alpha",
                "geometry81",
                "pose6",
                "projection63",
                "roi_box",
                "audio_window",
            )
            batch = {
                key: sample[key][None].to(device) for key in tensor_keys
            }
            output = model(**batch)
            raw = tensor_image(sample["raw_face"])
            prior = tensor_image(output["prior"][0])
            enhanced = tensor_image(output["enhanced"][0])
            target = tensor_image(sample["target_face"])
            canvas = np.concatenate([raw, prior, enhanced, target], axis=1)
            path = args.out_dir / f"sample_{index:05d}_raw_prior_enhanced_gt.jpg"
            cv2.imwrite(str(path), canvas)
            summary.append(
                {
                    "index": index,
                    "video_id": sample["video_id"],
                    "frame_idx": sample["frame_idx"],
                    "output": str(path.resolve()),
                }
            )
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
