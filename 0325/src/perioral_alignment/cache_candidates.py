from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from conditional_gfpgan.dataset import ConditionalGFPGANDataset
from conditional_gfpgan.model_v2 import ConditionalGFPGANEnhancerV2


def load_model(checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if payload.get("stage") != ConditionalGFPGANEnhancerV2.architecture_version:
        raise ValueError(f"Unsupported conditional GFPGAN stage: {payload.get('stage')}")
    vendor_root = payload.get("config", {}).get(
        "vendor_root", "0325/vendor/videoretalking/GFPGAN"
    )
    model = ConditionalGFPGANEnhancerV2(vendor_root).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval(), payload


def save_rgb(path: Path, value: torch.Tensor) -> None:
    rgb = np.uint8(value.float().cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255.0 + 0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 96])


def save_alpha(path: Path, value: torch.Tensor) -> None:
    image = np.uint8(value.float().cpu().numpy().clip(0, 1) * 255.0 + 0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache conditional-GFPGAN candidates for AlignNet")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ConditionalGFPGANDataset(args.manifest)
    if 0 < args.max_samples < len(dataset):
        indices = np.linspace(0, len(dataset) - 1, args.max_samples, dtype=np.int64)
        loader_dataset = Subset(dataset, indices.tolist())
        source_indices = indices.tolist()
    else:
        loader_dataset = dataset
        source_indices = list(range(len(dataset)))
    loader = DataLoader(loader_dataset, batch_size=args.batch_size, num_workers=0, pin_memory=True)
    model, payload = load_model(args.checkpoint, device)
    rows = []
    offset = 0
    with torch.inference_mode():
        for batch in tqdm(loader, desc="cache_align_candidates"):
            keys = ("raw_face", "raw_alpha", "geometry81", "pose6", "projection63", "roi_box", "audio_window")
            values = {key: batch[key].to(device, non_blocking=True) for key in keys}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(
                    values["raw_face"], values["raw_alpha"], values["geometry81"],
                    values["pose6"], values["projection63"], values["roi_box"], values["audio_window"],
                )
            for local in range(values["raw_face"].shape[0]):
                row_index = source_indices[offset + local]
                row = dict(dataset.rows[row_index])
                stem = str(row.get("sample_id", f"sample_{row_index:07d}"))
                face_path = (args.out_dir / "enhanced_face" / f"{stem}.jpg").resolve()
                alpha_path = (args.out_dir / "enhanced_alpha" / f"{stem}.png").resolve()
                save_rgb(face_path, output["enhanced"][local])
                save_alpha(alpha_path, output["alpha"][local, 0])
                row["enhanced_face"] = str(face_path)
                row["enhanced_alpha"] = str(alpha_path)
                row["conditional_gfpgan_checkpoint"] = str(args.checkpoint.resolve())
                rows.append(row)
            offset += values["raw_face"].shape[0]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_manifest = args.out_dir / args.manifest.name
    output_manifest.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    summary = {
        "samples": len(rows),
        "source_manifest": str(args.manifest.resolve()),
        "conditional_gfpgan_checkpoint": str(args.checkpoint.resolve()),
        "conditional_gfpgan_epoch": int(payload.get("epoch", -1)),
        "output_manifest": str(output_manifest.resolve()),
    }
    (args.out_dir / f"summary_{args.manifest.stem}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
