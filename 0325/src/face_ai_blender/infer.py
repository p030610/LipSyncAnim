from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from .dataset import (
    build_mask_maps,
    extract_dark_hole_mask,
    load_rgb,
    mask_to_tensor,
    paste_roi_draft,
    resize_rgb,
    to_tensor,
)
from .model import ResidualFaceBlender, build_blender_input


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_p\d+_mask\.(jpg|jpeg|png)$", re.IGNORECASE)


def parse_frame_idx(path: Path) -> int | None:
    match = FRAME_RE.match(path.name)
    if match is None:
        return None
    return int(match.group("frame"))


def sorted_frame_paths(frame_dir: Path) -> list[Path]:
    paths = [p for p in frame_dir.glob("crop_f*_p*_mask.jpg") if parse_frame_idx(p) is not None]
    return sorted(paths, key=lambda p: (parse_frame_idx(p), p.name))


def resample_paths(paths: list[Path], target_len: int) -> list[Path]:
    if len(paths) == target_len:
        return paths
    idx = np.rint(np.linspace(0, len(paths) - 1, target_len)).astype(np.int64)
    return [paths[int(i)] for i in idx]


def load_roi_npy(path: Path) -> np.ndarray:
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D ROI array, got {arr.shape}")
    if arr.shape[1] == 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.max() <= 1.5:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def tensor_batch(original_context: np.ndarray, masked: np.ndarray, draft: np.ndarray, hard: np.ndarray, soft: np.ndarray, edge: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    batch = {
        "original_context": to_tensor(original_context)[None].to(device),
        "masked": to_tensor(masked)[None].to(device),
        "draft": to_tensor(draft)[None].to(device),
        "hard_mask": mask_to_tensor(hard)[None].to(device),
        "soft_mask": mask_to_tensor(soft)[None].to(device),
        "edge_ring": mask_to_tensor(edge)[None].to(device),
    }
    return batch


def write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    pad_h = h + (h % 2)
    pad_w = w + (w % 2)
    with tempfile.TemporaryDirectory(prefix="face_ai_blender_frames_") as tmp_name:
        tmp = Path(tmp_name)
        for i, frame in enumerate(frames):
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_CUBIC)
            if pad_h != h or pad_w != w:
                padded = np.zeros((pad_h, pad_w, 3), dtype=np.uint8)
                padded[:h, :w] = frame
                if pad_h != h:
                    padded[h:, :w] = frame[-1:, :, :]
                if pad_w != w:
                    padded[:, w:] = padded[:, w - 1 : w, :]
                frame = padded
            cv2.imwrite(str(tmp / f"frame_{i:06d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-framerate", str(float(fps)), "-i", str(tmp / "frame_%06d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            check=True,
        )


def mux_audio(video: Path, wav_path: Path, out_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(wav_path), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(out_path)],
        check=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run residual AI face blender over generated ROI sequence.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video-id", type=str, required=True)
    parser.add_argument("--face-root", type=Path, default=Path("/home/ubuntu/LipSyncAnim/data/processed/masked_landmark_out"))
    parser.add_argument("--roi-npy", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=29.97)
    parser.add_argument("--image-size", type=int, default=0)
    parser.add_argument("--base-channels", type=int, default=0)
    parser.add_argument("--residual-scale", type=float, default=0.0)
    parser.add_argument("--roi-fit-mode", choices=["stretch", "keep_aspect_pad", "keep_aspect_crop"], default="keep_aspect_crop")
    parser.add_argument("--bbox-expand", type=float, default=1.08)
    parser.add_argument("--face-length-mode", choices=["face", "roi"], default="roi")
    parser.add_argument("--frame-start", type=int, default=None)
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--save-compare", action="store_true")
    parser.add_argument("--debug-dir", type=Path, default=None)
    parser.add_argument("--alpha-gate-mask-dir", type=Path, default=None)
    parser.add_argument("--alpha-gate-pattern", default="*.png")
    parser.add_argument("--original-lip-mask-dir", type=Path, default=None)
    parser.add_argument("--opaque-core-erode", type=int, default=3)
    parser.add_argument(
        "--blend-policy",
        choices=(
            "legacy", "semantic_alpha", "rectangle_chroma_guard", "rectangle_union_guard",
            "opaque_hole_core",
        ),
        default="legacy",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    image_size = int(args.image_size or cfg.get("image_size", 384))
    base_channels = int(args.base_channels or cfg.get("base_channels", 48))
    residual_scale = float(args.residual_scale or cfg.get("residual_scale", 0.35))
    model = ResidualFaceBlender(base_channels=base_channels, residual_scale=residual_scale).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    rois = load_roi_npy(args.roi_npy)
    alpha_gate_paths = None
    if args.alpha_gate_mask_dir is not None:
        alpha_gate_paths = sorted(args.alpha_gate_mask_dir.resolve().glob(args.alpha_gate_pattern))
        if len(alpha_gate_paths) != len(rois):
            raise ValueError(f"Expected {len(rois)} alpha-gate masks, got {len(alpha_gate_paths)}")
    original_lip_paths = None
    if args.original_lip_mask_dir is not None:
        original_lip_paths = sorted(args.original_lip_mask_dir.resolve().glob(args.alpha_gate_pattern))
        if len(original_lip_paths) != len(rois):
            raise ValueError(f"Expected {len(rois)} original-lip masks, got {len(original_lip_paths)}")
    if args.blend_policy not in ("legacy", "opaque_hole_core") and alpha_gate_paths is None:
        raise ValueError(f"blend-policy={args.blend_policy} requires --alpha-gate-mask-dir")
    if args.blend_policy in ("rectangle_chroma_guard", "rectangle_union_guard") and original_lip_paths is None:
        raise ValueError(f"{args.blend_policy} requires --original-lip-mask-dir")
    masked_paths = sorted_frame_paths(args.face_root / args.video_id / "masked")
    if args.frame_start is not None:
        masked_paths = [path for path in masked_paths if parse_frame_idx(path) >= args.frame_start]
    if args.frame_end is not None:
        masked_paths = [path for path in masked_paths if parse_frame_idx(path) <= args.frame_end]
    if args.face_length_mode == "roi":
        masked_paths = resample_paths(masked_paths, len(rois))
    else:
        rois = rois[: len(masked_paths)]
    original_dir = args.face_root / args.video_id / "original"

    out_frames: list[np.ndarray] = []
    compare_frames: list[np.ndarray] = []
    debug_dir = args.debug_dir.resolve() if args.debug_dir is not None else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
    for i, (masked_path, roi) in enumerate(zip(masked_paths, rois)):
        original = load_rgb(original_dir / masked_path.name)
        masked = load_rgb(masked_path)
        native_h, native_w = original.shape[:2]
        original_s = resize_rgb(original, image_size)
        masked_s = resize_rgb(masked, image_size)
        roi_s = resize_rgb(roi, image_size)
        mask = extract_dark_hole_mask(masked_s, threshold=8, min_area=max(64, image_size * image_size // 2048))
        draft_s = paste_roi_draft(original_s, roi_s, mask, fit_mode=args.roi_fit_mode, bbox_expand=args.bbox_expand)
        hard, soft, edge = build_mask_maps(mask)
        original_context = original_s.copy()
        original_context[soft > 0.05] = masked_s[soft > 0.05]
        batch = tensor_batch(original_context, masked_s, draft_s, hard, soft, edge, device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            model_out = model(build_blender_input(batch), batch["draft"], batch["soft_mask"])
            learned_alpha = model_out["alpha"]
            effective_alpha = learned_alpha
            gate_t = None
            if alpha_gate_paths is not None:
                gate = cv2.imread(str(alpha_gate_paths[i]), cv2.IMREAD_GRAYSCALE)
                if gate is None:
                    raise FileNotFoundError(alpha_gate_paths[i])
                gate = cv2.resize(gate, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
                gate_t = torch.from_numpy(gate.astype(np.float32) / 255.0)[None, None].to(device)
            composite_draft = batch["draft"]
            effective_residual = model_out["residual"]
            opaque_core_t = None
            if args.blend_policy == "semantic_alpha":
                effective_alpha = learned_alpha * gate_t
            elif args.blend_policy in ("rectangle_chroma_guard", "rectangle_union_guard"):
                original_gate = cv2.imread(str(original_lip_paths[i]), cv2.IMREAD_GRAYSCALE)
                if original_gate is None:
                    raise FileNotFoundError(original_lip_paths[i])
                original_gate = cv2.resize(original_gate, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
                original_gate_t = torch.from_numpy(original_gate.astype(np.float32) / 255.0)[None, None].to(device)
                lip_union = torch.maximum(gate_t, original_gate_t).clamp(0.0, 1.0)
                safe_skin = batch["hard_mask"] * (1.0 - lip_union)
                original_t = to_tensor(original_s)[None].to(device)
                composite_draft = batch["draft"] * (1.0 - safe_skin) + original_t * safe_skin

                # The network still sees and predicts over its rectangular support, but
                # only the soft union of the old/new mouth may alter original skin.
                effective_alpha = learned_alpha * lip_union
            elif args.blend_policy == "opaque_hole_core":
                erode = max(0, int(args.opaque_core_erode))
                core = hard.astype(np.uint8)
                if erode > 0:
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode * 2 + 1, erode * 2 + 1))
                    core = cv2.erode(core, kernel)
                opaque_core_t = torch.from_numpy(core.astype(np.float32))[None, None].to(device)
                effective_alpha = learned_alpha * (1.0 - opaque_core_t)
            pred = (composite_draft + effective_residual * effective_alpha).clamp(0.0, 1.0)
            if opaque_core_t is not None:
                pred = pred * (1.0 - opaque_core_t) + batch["draft"] * opaque_core_t
        pred_s = (pred[0].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        pred_native = cv2.resize(pred_s, (native_w, native_h), interpolation=cv2.INTER_CUBIC)
        out_frames.append(pred_native)
        if debug_dir is not None:
            alpha_s = effective_alpha[0, 0].detach().float().cpu().clamp(0, 1).numpy()
            residual_s = model_out["residual"][0].detach().float().cpu().permute(1, 2, 0).numpy()
            residual_vis = np.uint8(np.clip(residual_s / max(1e-6, residual_scale) * 0.5 + 0.5, 0, 1) * 255)
            debug_items = {
                "hard": np.uint8(hard * 255),
                "soft": np.uint8(np.clip(soft, 0, 1) * 255),
                "alpha": np.uint8(alpha_s * 255),
                "residual": cv2.cvtColor(residual_vis, cv2.COLOR_RGB2BGR),
                "draft": cv2.cvtColor(draft_s, cv2.COLOR_RGB2BGR),
                "composite_draft": cv2.cvtColor(
                    np.uint8(
                        np.clip(
                            composite_draft[0].detach().float().cpu().permute(1, 2, 0).numpy(), 0, 1
                        )
                        * 255
                    ),
                    cv2.COLOR_RGB2BGR,
                ),
                "final": cv2.cvtColor(pred_s, cv2.COLOR_RGB2BGR),
            }
            for name, debug_image in debug_items.items():
                cv2.imwrite(str(debug_dir / f"{i:06d}_{name}.png"), debug_image)
        if args.save_compare:
            draft_native = cv2.resize(draft_s, (native_w, native_h), interpolation=cv2.INTER_CUBIC)
            compare_frames.append(np.concatenate([original, masked, draft_native, pred_native], axis=1))

    silent = args.out_dir / f"{args.video_id}_face_ai_blend_silent.mp4"
    write_video(silent, out_frames, args.fps)
    audio_video = None
    if args.wav_path is not None:
        audio_video = args.out_dir / f"{args.video_id}_face_ai_blend_with_audio.mp4"
        mux_audio(silent, args.wav_path, audio_video)
    compare_video = None
    if args.save_compare and compare_frames:
        compare_video = args.out_dir / f"{args.video_id}_face_ai_blend_compare_silent.mp4"
        write_video(compare_video, compare_frames, args.fps)
        if args.wav_path is not None:
            compare_audio = args.out_dir / f"{args.video_id}_face_ai_blend_compare_with_audio.mp4"
            mux_audio(compare_video, args.wav_path, compare_audio)
    summary = {
        "checkpoint": str(args.checkpoint),
        "video_id": args.video_id,
        "roi_npy": str(args.roi_npy),
        "frames": len(out_frames),
        "image_size": image_size,
        "silent_video": str(silent),
        "audio_video": None if audio_video is None else str(audio_video),
        "compare_video": None if compare_video is None else str(compare_video),
        "alpha_gate_mask_dir": None if args.alpha_gate_mask_dir is None else str(args.alpha_gate_mask_dir),
        "original_lip_mask_dir": None if args.original_lip_mask_dir is None else str(args.original_lip_mask_dir),
        "blend_policy": args.blend_policy,
        "opaque_core_erode": int(args.opaque_core_erode),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
