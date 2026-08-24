from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "0408_image_editing") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "0408_image_editing"))

from poisson_edge_ring_blend import poisson_blend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggressive Poisson then recover lips with lasso foreground.")
    parser.add_argument("--lasso-summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--inward-px", type=int, required=True)
    parser.add_argument("--outward-px", type=int, required=True)
    parser.add_argument("--mode", type=str, default="seamless", choices=["seamless", "mixed"])
    parser.add_argument("--solver-iter", type=int, default=12000)
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--btol", type=float, default=1e-8)
    return parser.parse_args()


def dilate_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate(mask.astype(np.uint8) * 255, kernel, iterations=1) > 0


def erode_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    return cv2.erode(mask.astype(np.uint8) * 255, kernel, iterations=1) > 0


def build_aggressive_mask(lasso_mask: np.ndarray, inward_px: int, outward_px: int) -> np.ndarray:
    inner = erode_bool(lasso_mask, inward_px)
    outer = dilate_bool(lasso_mask, outward_px)
    return np.logical_and(outer, np.logical_not(inner))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(args.lasso_summary.read_text(encoding="utf-8"))
    original = np.asarray(Image.open(payload["original_png"]).convert("RGB"))
    pred_roi = np.asarray(Image.open(payload["pred_roi_png"]).convert("RGB"))
    lasso_foreground = np.asarray(Image.open(payload["lasso_foreground_png"]).convert("RGB"))
    direct_paste_lasso = np.asarray(Image.open(payload["direct_paste_lasso_png"]).convert("RGB"))
    lasso_mask = np.asarray(Image.open(payload["lasso_mask_png"]).convert("L")) > 0

    aggressive_mask = build_aggressive_mask(lasso_mask, int(args.inward_px), int(args.outward_px))
    pass1 = poisson_blend(
        source=original,
        target=direct_paste_lasso,
        mask=aggressive_mask,
        mode=str(args.mode),
        solver_iter=int(args.solver_iter),
        atol=float(args.atol),
        btol=float(args.btol),
    )

    recovered = pass1.copy()
    recovered[lasso_mask] = lasso_foreground[lasso_mask]

    Image.fromarray(original).save(args.out_dir / "original.png")
    Image.fromarray(pred_roi).save(args.out_dir / "pred_roi.png")
    Image.fromarray((lasso_mask.astype(np.uint8) * 255)).save(args.out_dir / "lasso_mask.png")
    Image.fromarray((aggressive_mask.astype(np.uint8) * 255)).save(args.out_dir / "aggressive_mask.png")
    Image.fromarray(direct_paste_lasso).save(args.out_dir / "direct_paste_lasso.png")
    Image.fromarray(pass1).save(args.out_dir / "poisson_pass1_aggressive.png")
    Image.fromarray(recovered).save(args.out_dir / "poisson_pass1_recovered.png")

    labels = [
        "original",
        "direct paste lasso",
        f"pass1 {args.inward_px}_{args.outward_px}",
        "recovered lips",
    ]
    panels = [original, direct_paste_lasso, pass1, recovered]
    h, w = original.shape[:2]
    margin = 16
    header = 40
    sheet = Image.new("RGB", (w * len(panels) + margin * (len(panels) + 1), h + header + margin * 2), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 10), f"aggressive poisson then lasso recover  {args.inward_px}_{args.outward_px}", fill=(235, 235, 235))
    for i, panel in enumerate(panels):
        x = margin + i * (w + margin)
        sheet.paste(Image.fromarray(panel), (x, header + margin))
        draw.text((x, header - 18), labels[i], fill=(220, 220, 220))
    sheet.save(args.out_dir / "contact_sheet.png")

    summary = {
        "lasso_summary": str(args.lasso_summary),
        "inward_px": int(args.inward_px),
        "outward_px": int(args.outward_px),
        "mode": str(args.mode),
        "solver_iter": int(args.solver_iter),
        "original_png": str(args.out_dir / "original.png"),
        "pred_roi_png": str(args.out_dir / "pred_roi.png"),
        "lasso_mask_png": str(args.out_dir / "lasso_mask.png"),
        "aggressive_mask_png": str(args.out_dir / "aggressive_mask.png"),
        "direct_paste_lasso_png": str(args.out_dir / "direct_paste_lasso.png"),
        "pass1_png": str(args.out_dir / "poisson_pass1_aggressive.png"),
        "recovered_png": str(args.out_dir / "poisson_pass1_recovered.png"),
        "contact_sheet": str(args.out_dir / "contact_sheet.png"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
