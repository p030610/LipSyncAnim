from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import PerioralCompletionDataset
from .model import RegionPreservingPerioralNet, build_perioral_model
from .train import forward_model, move_batch


def inject_gfpgan_mouth(
    completed_rgb: torch.Tensor,
    restored_rgb: torch.Tensor,
    restored_detail: torch.Tensor,
    generated_lip: torch.Tensor,
    mode: str,
    gain: float,
    feather_px: int,
    keep_alpha: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve GFPGAN detail only inside the generated mouth support."""
    mask = generated_lip.float().clamp(0.0, 1.0)
    if mode == "region":
        if keep_alpha is None:
            raise ValueError("region mode requires keep_alpha")
        mask = keep_alpha.float().clamp(0.0, 1.0)
    radius = max(0, int(feather_px))
    if radius > 0:
        kernel_size = radius * 2 + 1
        mask = torch.nn.functional.avg_pool2d(mask, kernel_size, stride=1, padding=radius)
        mask = mask * generated_lip

    amount = mask * float(gain)
    if mode in {"rgb", "region"}:
        source = completed_rgb * (1.0 - amount) + restored_rgb * amount
    elif mode == "detail":
        source = completed_rgb + restored_detail * amount
    elif mode == "none":
        source = completed_rgb
        amount = torch.zeros_like(mask)
    else:
        raise ValueError(f"Unsupported GFPGAN mouth mode: {mode}")
    return source.clamp(0.0, 1.0), amount


def write_video(path: Path, frames_bgr: list[np.ndarray], fps: float, crf: int, preset: str) -> None:
    if not frames_bgr:
        raise RuntimeError("No output frames.")
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames_bgr[0].shape[:2]
    padded_height = height + height % 2
    padded_width = width + width % 2
    with tempfile.TemporaryDirectory(prefix="perioral_completion_") as temp_name:
        temp = Path(temp_name)
        for index, frame in enumerate(frames_bgr):
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)
            if (padded_height, padded_width) != (height, width):
                frame = cv2.copyMakeBorder(
                    frame,
                    0,
                    padded_height - height,
                    0,
                    padded_width - width,
                    cv2.BORDER_REPLICATE,
                )
            cv2.imwrite(str(temp / f"{index:08d}.png"), frame)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                str(float(fps)),
                "-i",
                str(temp / "%08d.png"),
                "-c:v",
                "libx264",
                "-crf",
                str(int(crf)),
                "-preset",
                preset,
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            check=True,
        )


def mux_audio(video: Path, audio: Path, output: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(video),
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct perioral completion from a prepared manifest.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--video-id", default=None, help="Optionally infer only one video from the selected split.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-output", type=Path, default=None, help="Optional raw draft | completion | target video.")
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--debug-dir", type=Path, default=None)
    parser.add_argument(
        "--gfpgan-mouth-mode",
        choices=["none", "rgb", "detail", "region"],
        default="none",
        help="Use GFPGAN inside the generated lip mask after learned completion.",
    )
    parser.add_argument("--gfpgan-mouth-gain", type=float, default=1.0)
    parser.add_argument("--gfpgan-mouth-feather", type=int, default=2)
    parser.add_argument("--keep-erode", type=int, default=None, help="Override checkpoint M_keep erosion at inference.")
    parser.add_argument("--keep-feather", type=int, default=None, help="Override checkpoint inner transition width.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    image_size = int(cfg.get("image_size", 384))
    dataset = PerioralCompletionDataset(
        args.manifest,
        split=args.split,
        image_size=image_size,
        core_dilate=int(cfg.get("core_dilate", 1)),
        feather_radius=int(cfg.get("feather_radius", 3)),
        keep_erode=int(cfg.get("keep_erode", 4) if args.keep_erode is None else args.keep_erode),
        keep_feather=int(cfg.get("keep_feather", 2) if args.keep_feather is None else args.keep_feather),
        augment=False,
    )
    if args.video_id is not None:
        dataset.rows = [row for row in dataset.rows if str(row.get("video_id")) == args.video_id]
        if not dataset.rows:
            raise RuntimeError(f"No rows for video_id={args.video_id} in split={args.split}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = build_perioral_model(cfg).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    if isinstance(model, RegionPreservingPerioralNet) and args.gfpgan_mouth_mode != "none":
        raise ValueError("Region-preserving checkpoints already contain the GFPGAN keep path; use --gfpgan-mouth-mode none.")

    output_frames: list[np.ndarray] = []
    compare_frames: list[np.ndarray] = []
    debug_index = 0
    row_index = 0
    if args.debug_dir is not None:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for raw_batch in tqdm(loader, desc="perioral_completion"):
            batch = move_batch(raw_batch, device, channels_last=False)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = forward_model(model, batch)
                if isinstance(model, RegionPreservingPerioralNet):
                    completed_source = out["source_rgb"]
                    gfpgan_amount = batch["keep_alpha"]
                else:
                    completed_source, gfpgan_amount = inject_gfpgan_mouth(
                        completed_rgb=out["completed_rgb"],
                        restored_rgb=batch["restored_rgb"],
                        restored_detail=batch["restored_detail"],
                        generated_lip=batch["generated_lip"],
                        mode=args.gfpgan_mouth_mode,
                        gain=args.gfpgan_mouth_gain,
                        feather_px=args.gfpgan_mouth_feather,
                        keep_alpha=batch["keep_alpha"],
                    )
                    alpha_tensor = out["alpha"]
                    out["rgb"] = (
                        alpha_tensor * completed_source + (1.0 - alpha_tensor) * batch["original_rgb"]
                    ).clamp(0.0, 1.0)
            rgb = out["rgb"].float().cpu().permute(0, 2, 3, 1).numpy()
            alpha = out["alpha"].float().cpu().numpy()[:, 0]
            completed = completed_source.float().cpu().permute(0, 2, 3, 1).numpy()
            network_completed = out["completed_rgb"].float().cpu().permute(0, 2, 3, 1).numpy()
            ring_residual = out.get("ring_residual")
            if ring_residual is not None:
                ring_residual = ring_residual.float().cpu().permute(0, 2, 3, 1).numpy()
            gfpgan_mask = gfpgan_amount.float().cpu().numpy()[:, 0]
            raw_draft = batch["raw_draft"].float().cpu().permute(0, 2, 3, 1).numpy()
            target = batch["target"].float().cpu().permute(0, 2, 3, 1).numpy()
            for item in range(rgb.shape[0]):
                bgr = cv2.cvtColor(np.uint8(np.clip(rgb[item], 0.0, 1.0) * 255.0), cv2.COLOR_RGB2BGR)
                original_path = Path(dataset.rows[row_index]["original"])
                if not original_path.is_absolute():
                    original_path = dataset.root / original_path
                native = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
                if native is None:
                    raise FileNotFoundError(original_path)
                if bgr.shape[:2] != native.shape[:2]:
                    bgr = cv2.resize(bgr, native.shape[1::-1], interpolation=cv2.INTER_CUBIC)
                output_frames.append(bgr)
                if args.compare_output is not None:
                    raw_bgr = cv2.cvtColor(np.uint8(np.clip(raw_draft[item], 0.0, 1.0) * 255.0), cv2.COLOR_RGB2BGR)
                    target_bgr = cv2.cvtColor(np.uint8(np.clip(target[item], 0.0, 1.0) * 255.0), cv2.COLOR_RGB2BGR)
                    if raw_bgr.shape[:2] != native.shape[:2]:
                        raw_bgr = cv2.resize(raw_bgr, native.shape[1::-1], interpolation=cv2.INTER_CUBIC)
                        target_bgr = cv2.resize(target_bgr, native.shape[1::-1], interpolation=cv2.INTER_CUBIC)
                    compare_frames.append(np.concatenate([raw_bgr, bgr, target_bgr], axis=1))
                if args.debug_dir is not None:
                    cv2.imwrite(str(args.debug_dir / f"{debug_index:08d}_alpha.png"), np.uint8(alpha[item] * 255.0))
                    comp_bgr = cv2.cvtColor(np.uint8(np.clip(completed[item], 0.0, 1.0) * 255.0), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(args.debug_dir / f"{debug_index:08d}_completed.png"), comp_bgr)
                    cv2.imwrite(str(args.debug_dir / f"{debug_index:08d}_source.png"), comp_bgr)
                    network_bgr = cv2.cvtColor(
                        np.uint8(np.clip(network_completed[item], 0.0, 1.0) * 255.0), cv2.COLOR_RGB2BGR
                    )
                    cv2.imwrite(str(args.debug_dir / f"{debug_index:08d}_network_completion.png"), network_bgr)
                    cv2.imwrite(str(args.debug_dir / f"{debug_index:08d}_final.png"), bgr)
                    if ring_residual is not None:
                        residual_vis = np.clip(0.5 + ring_residual[item] / 0.16, 0.0, 1.0)
                        residual_bgr = cv2.cvtColor(np.uint8(residual_vis * 255.0), cv2.COLOR_RGB2BGR)
                        cv2.imwrite(str(args.debug_dir / f"{debug_index:08d}_ring_residual.png"), residual_bgr)
                    cv2.imwrite(
                        str(args.debug_dir / f"{debug_index:08d}_gfpgan_mouth_mask.png"),
                        np.uint8(np.clip(gfpgan_mask[item], 0.0, 1.0) * 255.0),
                    )
                    for mask_name in ("keep_core", "hole_mask", "completion_mask", "inner_ring", "ring", "base_alpha"):
                        mask_value = batch[mask_name][item, 0].float().cpu().numpy()
                        cv2.imwrite(
                            str(args.debug_dir / f"{debug_index:08d}_{mask_name}.png"),
                            np.uint8(np.clip(mask_value, 0.0, 1.0) * 255.0),
                        )
                debug_index += 1
                row_index += 1

    silent_output = args.output if args.audio is None else args.output.with_name(args.output.stem + "_silent" + args.output.suffix)
    write_video(silent_output, output_frames, args.fps, args.crf, args.preset)
    if args.compare_output is not None:
        write_video(args.compare_output, compare_frames, args.fps, args.crf, args.preset)
    if args.audio is not None:
        mux_audio(silent_output, args.audio, args.output)
    summary = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "split": args.split,
        "video_id": args.video_id,
        "frames": len(output_frames),
        "image_size": image_size,
        "output": str(args.output),
        "silent_output": str(silent_output),
        "compare_output": None if args.compare_output is None else str(args.compare_output),
        "gfpgan_mouth_mode": args.gfpgan_mouth_mode,
        "gfpgan_mouth_gain": args.gfpgan_mouth_gain,
        "gfpgan_mouth_feather": args.gfpgan_mouth_feather,
        "architecture": str(cfg.get("architecture", "direct")),
        "keep_erode": int(cfg.get("keep_erode", 4) if args.keep_erode is None else args.keep_erode),
        "keep_feather": int(cfg.get("keep_feather", 2) if args.keep_feather is None else args.keep_feather),
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
