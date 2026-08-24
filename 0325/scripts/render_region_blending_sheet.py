from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = {
    "original": (39, 174, 96),
    "generated": (232, 76, 153),
    "keep": (38, 201, 211),
    "hole": (246, 153, 63),
    "completion": (104, 126, 239),
    "inner": (245, 205, 67),
    "outer": (74, 144, 226),
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\malgunbd.ttf" if bold else r"C:\Windows\Fonts\malgun.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != shape:
        mask = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_LINEAR)
    return mask.astype(np.float32) / 255.0


def read_video_frame(path: Path, index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {index} from {path}")
    return frame


def resize_bgr(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if image.shape[:2] == shape:
        return image
    return cv2.resize(image, shape[::-1], interpolation=cv2.INTER_CUBIC)


def overlay_mask(base_bgr: np.ndarray, mask: np.ndarray, color_rgb: tuple[int, int, int]) -> np.ndarray:
    base = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    dimmed = base * 0.48
    color = np.asarray(color_rgb, dtype=np.float32)[None, None]
    alpha = np.clip(mask[..., None] * 0.78, 0.0, 1.0)
    return np.uint8(np.clip(dimmed * (1.0 - alpha) + color * alpha, 0.0, 255.0))


def mask_gray(mask: np.ndarray) -> np.ndarray:
    value = np.uint8(np.clip(mask, 0.0, 1.0) * 255.0)
    return cv2.cvtColor(value, cv2.COLOR_GRAY2RGB)


def isolate(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    h, w = mask.shape
    yy, xx = np.indices((h, w))
    checker = (((xx // 16 + yy // 16) % 2) * 18 + 34).astype(np.float32)
    background = np.repeat(checker[..., None], 3, axis=2)
    alpha = np.clip(mask[..., None], 0.0, 1.0)
    return np.uint8(np.clip(image * alpha + background * (1.0 - alpha), 0.0, 255.0))


def abs_error(a_bgr: np.ndarray, b_bgr: np.ndarray) -> np.ndarray:
    a = a_bgr.astype(np.float32)
    b = b_bgr.astype(np.float32)
    error = np.abs(a - b).mean(axis=2)
    error = np.uint8(np.clip(error * 5.0, 0.0, 255.0))
    return cv2.cvtColor(cv2.applyColorMap(error, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def mouth_zoom(image_bgr: np.ndarray, union: np.ndarray, scale: float = 2.1) -> np.ndarray:
    ys, xs = np.where(union > 0.1)
    if len(xs) == 0:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    side = max(x1 - x0, y1 - y0) * float(scale)
    x0 = max(0, int(round(cx - side * 0.5)))
    x1 = min(image_bgr.shape[1], int(round(cx + side * 0.5)))
    y0 = max(0, int(round(cy - side * 0.5)))
    y1 = min(image_bgr.shape[0], int(round(cy + side * 0.5)))
    return cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)


def fit_tile(image_rgb: np.ndarray, size: int) -> Image.Image:
    image = Image.fromarray(image_rgb)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (24, 27, 31))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def load_row(manifest: Path, video_id: str, frame_index: int) -> dict:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        if str(row.get("video_id")) == video_id and int(row.get("frame_idx", -1)) == frame_index:
            return row
    candidates = [row for row in rows if str(row.get("video_id")) == video_id]
    if 0 <= frame_index < len(candidates):
        return candidates[frame_index]
    raise RuntimeError(f"No manifest row for {video_id} frame {frame_index}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render one-sheet visualization of region-preserving blending.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--debug-dir", type=Path, required=True)
    parser.add_argument("--direct-video", type=Path, required=True)
    parser.add_argument("--region-video", type=Path, required=True)
    parser.add_argument("--video-id", default="P5_56")
    parser.add_argument("--frame", type=int, default=88)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=252)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row = load_row(args.manifest, args.video_id, args.frame)
    stem = f"{args.frame:08d}"
    debug = args.debug_dir
    network_completion = read_bgr(debug / f"{stem}_network_completion.png")
    shape = network_completion.shape[:2]
    original = resize_bgr(read_bgr(Path(row["original"])), shape)
    raw = resize_bgr(read_bgr(Path(row["raw_draft"])), shape)
    restored = resize_bgr(read_bgr(Path(row["restored"])), shape)
    original_mask = read_mask(Path(row["original_mask"]), shape)
    generated_mask = read_mask(Path(row["generated_mask"]), shape)
    union = np.maximum(original_mask, generated_mask)

    keep_core = read_mask(debug / f"{stem}_keep_core.png", shape)
    keep_alpha = read_mask(debug / f"{stem}_gfpgan_mouth_mask.png", shape)
    hole = read_mask(debug / f"{stem}_hole_mask.png", shape)
    completion = read_mask(debug / f"{stem}_completion_mask.png", shape)
    inner_ring = read_mask(debug / f"{stem}_inner_ring.png", shape)
    outer_ring = read_mask(debug / f"{stem}_ring.png", shape)
    combined_ring = np.maximum(inner_ring, outer_ring)
    final_alpha = read_mask(debug / f"{stem}_alpha.png", shape)
    source = resize_bgr(read_bgr(debug / f"{stem}_source.png"), shape)
    residual = resize_bgr(read_bgr(debug / f"{stem}_ring_residual.png"), shape)
    final = resize_bgr(read_bgr(debug / f"{stem}_final.png"), shape)
    direct = resize_bgr(read_video_frame(args.direct_video, args.frame), shape)
    region = resize_bgr(read_video_frame(args.region_video, args.frame), shape)

    rows = [
        (
            "1. Inputs",
            [
                ("Original O", cv2.cvtColor(original, cv2.COLOR_BGR2RGB)),
                ("Raw ROI draft R", cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)),
                ("GFPGAN restored G", cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)),
                ("Original mouth", overlay_mask(original, original_mask, COLORS["original"])),
                ("Generated mouth", overlay_mask(original, generated_mask, COLORS["generated"])),
                ("Union support", overlay_mask(original, union, COLORS["completion"])),
            ],
        ),
        (
            "2. Region partition",
            [
                ("M_keep core", overlay_mask(original, keep_core, COLORS["keep"])),
                ("A_keep transition", mask_gray(keep_alpha)),
                ("M_hole", overlay_mask(original, hole, COLORS["hole"])),
                ("Completion support", overlay_mask(original, completion, COLORS["completion"])),
                ("Inner ring", overlay_mask(original, inner_ring, COLORS["inner"])),
                ("Outer ring", overlay_mask(original, outer_ring, COLORS["outer"])),
            ],
        ),
        (
            "3. Learned synthesis and one-pass composition",
            [
                ("Network completion C", cv2.cvtColor(network_completion, cv2.COLOR_BGR2RGB)),
                ("G x A_keep", isolate(restored, keep_alpha)),
                ("C x completion", isolate(network_completion, completion)),
                ("Source face S", cv2.cvtColor(source, cv2.COLOR_BGR2RGB)),
                ("Ring residual (8x)", isolate(residual, combined_ring)),
                ("Final alpha", mask_gray(final_alpha)),
            ],
        ),
        (
            "4. Output and mouth-detail comparison",
            [
                ("Direct completion", cv2.cvtColor(direct, cv2.COLOR_BGR2RGB)),
                ("Region-preserving F", cv2.cvtColor(final, cv2.COLOR_BGR2RGB)),
                ("GT target", cv2.cvtColor(original, cv2.COLOR_BGR2RGB)),
                ("Direct mouth zoom", mouth_zoom(direct, union)),
                ("Region mouth zoom", mouth_zoom(region, union)),
                ("GT mouth zoom", mouth_zoom(original, union)),
            ],
        ),
    ]

    tile = int(args.tile_size)
    columns = 6
    margin = 34
    gap = 12
    label_h = 36
    section_h = 42
    title_h = 126
    footer_h = 92
    width = margin * 2 + columns * tile + (columns - 1) * gap
    row_h = section_h + label_h + tile + 20
    height = title_h + len(rows) * row_h + footer_h
    sheet = Image.new("RGB", (width, height), (17, 19, 23))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 22), "Region-Preserving Perioral Blending Pipeline", font=font(34, True), fill=(245, 247, 250))
    draw.text(
        (margin, 69),
        f"{args.video_id}  |  frame {args.frame}  |  keep erosion 8 px  |  inner feather 6 px",
        font=font(20),
        fill=(170, 180, 194),
    )
    draw.text(
        (margin, 98),
        "O / raw ROI / GFPGAN + semantic masks  ->  completion + preserved mouth  ->  ring correction  ->  final F",
        font=font(16),
        fill=(126, 201, 174),
    )

    y = title_h
    for section, panels in rows:
        draw.rectangle((0, y, width, y + section_h), fill=(28, 32, 38))
        draw.text((margin, y + 8), section, font=font(21, True), fill=(226, 231, 238))
        panel_y = y + section_h
        for column, (label, image) in enumerate(panels):
            x = margin + column * (tile + gap)
            draw.text((x, panel_y + 7), label, font=font(16, True), fill=(194, 202, 214))
            sheet.paste(fit_tile(image, tile), (x, panel_y + label_h))
        y += row_h

    draw.line((margin, y + 4, width - margin, y + 4), fill=(68, 76, 88), width=1)
    draw.text(
        (margin, y + 18),
        "S = A_keep * G + (1 - A_keep) * C     |     F0 = A_union * S + (1 - A_union) * O",
        font=font(18, True),
        fill=(232, 235, 240),
    )
    draw.text(
        (margin, y + 51),
        "F = clip(F0 + max(M_inner_ring, M_outer_ring) * delta_RGB)     |     GFPGAN pixels are exact inside M_keep core",
        font=font(17),
        fill=(147, 211, 190),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=96)
    print(json.dumps({"output": str(args.output), "frame": args.frame, "size": [width, height]}, indent=2))


if __name__ == "__main__":
    main()
