from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import (  # noqa: E402
    LowerFaceTextureDatasetV5,
    LowerFaceTextureV5,
    LowerFaceTextureV5Config,
    lower_face_texture_v5_loss,
)


MODEL_KEYS = (
    "source_rgb", "source_masked", "references_skin_rgb", "target_points_px",
    "reference_points_px", "geometry81", "source_lip_support_mask",
    "target_lip_support_mask", "direct_rgb_ownership_mask",
    "safe_reference_skin_mask", "mouth_skin_transition_mask", "edit_union_mask",
    "alpha_target_mask", "nose_exclusion_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the V5.3 exclusive renderer contract.")
    parser.add_argument(
        "--manifest", type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V5_Train_Pilot\manifest_v5.jsonl"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "0325/runs/lower_face_texture_v5_smoke",
    )
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--samples", type=int, default=4)
    return parser.parse_args()


def bgr(value: torch.Tensor) -> np.ndarray:
    image = value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(np.uint8(image * 255 + 0.5), cv2.COLOR_RGB2BGR)


def labeled(value: torch.Tensor, title: str) -> np.ndarray:
    image = bgr(value)
    cv2.rectangle(image, (0, 0), (image.shape[1], 26), (8, 8, 8), -1)
    cv2.putText(image, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .42, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = LowerFaceTextureDatasetV5(args.manifest, "train")
    if args.checkpoint:
        count = max(1, min(int(args.samples), len(dataset)))
        indices = np.linspace(0, len(dataset) - 1, count).round().astype(int).tolist()
    else:
        indices, seen = [], set()
        for clip, row in enumerate(dataset.rows):
            if row["domain"] not in seen:
                indices.append(dataset.global_index(clip, int(row["frame_count"]) // 2))
                seen.add(row["domain"])
        if len(indices) < 2:
            raise ValueError("V5.3 smoke requires one HDTF and one VoxCeleb2 training sample")
    raw = next(iter(DataLoader(Subset(dataset, indices), batch_size=len(indices))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = {
        key: value.to(device) if torch.is_tensor(value) else value for key, value in raw.items()
    }
    inputs = {key: batch[key] for key in MODEL_KEYS}
    state = None
    config = LowerFaceTextureV5Config(base_channels=args.base_channels)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        config = LowerFaceTextureV5Config(**state["config"])
    model = LowerFaceTextureV5(config).to(device)
    if state is not None:
        if state.get("architecture") != model.architecture_version:
            raise ValueError(f"Incompatible V5 checkpoint: {args.checkpoint}")
        model.load_state_dict(state["model"])
    prediction = model(**inputs)
    loss, metrics = lower_face_texture_v5_loss(prediction, batch)
    loss.backward()
    with torch.no_grad():
        changed = dict(inputs)
        changed["references_skin_rgb"] = torch.flip(
            inputs["references_skin_rgb"], dims=(1,)
        )
        counterfactual = model(**changed)
    exterior = (inputs["alpha_target_mask"] == 0).expand_as(prediction["final_output"])
    nose = (inputs["nose_exclusion_mask"] > 0).expand_as(prediction["final_output"])
    gates = {
        "required_outputs": all(
            name in prediction for name in (
                "direct_mouth_rgb", "reference_skin_rgb", "transition_rgb",
                "completed_lower_face", "final_output",
            )
        ),
        "direct_reference_invariance": float(
            (prediction["direct_mouth_rgb"] - counterfactual["direct_mouth_rgb"]).abs().max().detach()
        ) == 0.0,
        "exterior_bit_exact": float(
            (prediction["final_output"][exterior] - inputs["source_rgb"][exterior]).abs().max().detach()
        ) == 0.0,
        "nose_bit_exact": float(
            (prediction["final_output"][nose] - inputs["source_rgb"][nose]).abs().max().detach()
        ) == 0.0,
        "finite_gradients": all(
            parameter.grad is None or torch.isfinite(parameter.grad).all().item()
            for parameter in model.parameters()
        ),
        "ownership_overlap_zero": float(metrics["ownership_overlap"]) == 0.0,
        "ownership_unassigned_zero": float(metrics["ownership_unassigned"]) == 0.0,
    }
    gates["passed"] = all(gates.values())
    report = {
        "stage": (
            "lower_face_texture_v5_4_checkpoint_audit"
            if args.checkpoint else "lower_face_texture_v5_3_smoke"
        ),
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_epoch": int(state["epoch"]) if state is not None else None,
        "device": str(device),
        "domains": list(raw["domain"]),
        "samples": len(indices),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "loss": float(loss.detach()),
        "metrics": {key: float(value) for key, value in metrics.items()},
        "gates": gates,
    }
    rows = []
    for item, domain in enumerate(raw["domain"]):
        panels = (
            labeled(batch["source_rgb"][item], f"{domain}: same-frame source"),
            labeled(batch["source_masked"][item], "masked source"),
            labeled(batch["references_skin_rgb"][item, 0], "mouth-free reference"),
            labeled(batch["target_rgb"][item], "pixel-aligned GT"),
            labeled(prediction["direct_mouth_rgb"][item], "direct mouth branch"),
            labeled(prediction["reference_skin_rgb"][item], "reference skin branch"),
            labeled(prediction["transition_rgb"][item], "transition branch"),
            labeled(prediction["completed_lower_face"][item], "exclusive completion"),
            labeled(prediction["final_output"][item], "final output"),
            labeled(batch["alpha_target_mask"][item].repeat(3, 1, 1), "fixed V5 alpha"),
        )
        rows.append(np.vstack((np.hstack(panels[:5]), np.hstack(panels[5:]))))
    sheet_name = "v5_4_checkpoint_audit_sheet.jpg" if args.checkpoint else "v5_3_forward_sheet.jpg"
    report_name = "v5_4_checkpoint_audit.json" if args.checkpoint else "report.json"
    cv2.imwrite(
        str(args.output_dir / sheet_name),
        np.vstack(rows),
        [cv2.IMWRITE_JPEG_QUALITY, 96],
    )
    (args.output_dir / report_name).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if not gates["passed"]:
        raise SystemExit("V5.3 renderer smoke gate failed")


if __name__ == "__main__":
    main()
