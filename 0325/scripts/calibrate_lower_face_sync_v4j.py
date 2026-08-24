from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2 import StableSyncSequenceDatasetV4J  # noqa: E402
from pose_aware_roi_generator.stable_syncnet_loss import StableSyncNetLoss  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate Stable SyncNet on untouched lower-face GT clips.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split-file", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7d_sequence_cache")
    parser.add_argument("--mel-cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7d_mel_cache")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "0325/checkpoints/latentsync/stable_syncnet.pt")
    parser.add_argument("--minimum-margin", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def counter_score(net, faces: torch.Tensor, mels: torch.Tensor) -> float:
    count = mels.shape[0]
    repeated = faces.expand(count, -1, -1, -1, -1)
    _, score = net(repeated, mels.cuda())
    return float(score)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Stable SyncNet calibration requires CUDA")
    dataset = StableSyncSequenceDatasetV4J(
        args.index, args.split_file, args.split, args.cache, seed=815,
        sequence_stride=16, shift_frames=8, mel_cache_dir=args.mel_cache,
    )
    net = StableSyncNetLoss(args.checkpoint, torch.device("cuda"), torch.float16, False).eval()
    rows = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for index in tqdm(range(len(dataset)), desc=f"r7d_calibrate_{args.split}"):
            sample = dataset[index]
            face = sample["target_rgb"][None].cuda()
            _, matched = net(face, sample["matched_mel"][None].cuda())
            shifted = counter_score(net, face, sample["shifted_mels"])
            cross = counter_score(net, face, sample["cross_mels"])
            offset_margin = float(matched) - shifted
            cross_margin = float(matched) - cross
            rows.append({
                "sequence_index": index,
                "sequence_key": f"{sample['clip_id'][0]}:{int(sample['sequence_start'])}",
                "domain": sample["domain"][0], "clip_id": sample["clip_id"][0],
                "start_frame": int(sample["sequence_start"]),
                "matched_sync": float(matched), "shifted_sync": shifted, "cross_sync": cross,
                "offset_margin": offset_margin, "cross_margin": cross_margin,
                "eligible": offset_margin >= args.minimum_margin and cross_margin >= args.minimum_margin,
            })
    domains = {}
    for domain in sorted({row["domain"] for row in rows}):
        values = [row for row in rows if row["domain"] == domain]
        accepted = [row for row in values if row["eligible"]]
        domains[domain] = {
            "total": len(values), "eligible": len(accepted),
            "coverage": len(accepted) / max(len(values), 1),
        }
    payload = {
        "stage": "lower_face_syncnet_gt_calibration_v4j", "split": args.split,
        "minimum_margin": args.minimum_margin, "domains": domains, "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2))
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
