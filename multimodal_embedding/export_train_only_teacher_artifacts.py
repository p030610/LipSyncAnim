import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_embedding.roi_av_utils import (
    DEFAULT_TEACHER_DIR,
    DEFAULT_TRAIN_ONLY_TEACHER_DIR,
    parse_teacher_key,
)


@dataclass
class Config:
    source_label_path: Path = DEFAULT_TEACHER_DIR / "final_all_labels.npy"
    source_embed_path: Path = DEFAULT_TEACHER_DIR / "final_all_embeds.npy"
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_v1.json"
    out_dir: Path = DEFAULT_TRAIN_ONLY_TEACHER_DIR
    overwrite: bool = False


def filter_teacher_artifacts(
    teacher_labels: Dict[str, int],
    teacher_embeds: Dict[str, np.ndarray],
    train_clips: set[str],
) -> Tuple[Dict[str, int], Dict[str, np.ndarray], Dict[str, int]]:
    kept_labels: Dict[str, int] = {}
    kept_embeds: Dict[str, np.ndarray] = {}
    stats = {
        "source_label_count": len(teacher_labels),
        "source_embed_count": len(teacher_embeds),
        "missing_embed_count": 0,
        "unparsed_key_count": 0,
        "non_train_key_count": 0,
        "kept_count": 0,
    }

    for file_key, label in teacher_labels.items():
        embed = teacher_embeds.get(file_key)
        if embed is None:
            stats["missing_embed_count"] += 1
            continue

        parsed = parse_teacher_key(str(file_key))
        if parsed is None:
            stats["unparsed_key_count"] += 1
            continue

        video_id, _ = parsed
        if video_id not in train_clips:
            stats["non_train_key_count"] += 1
            continue

        kept_labels[file_key] = int(label)
        kept_embeds[file_key] = np.asarray(embed, dtype=np.float32)

    stats["kept_count"] = len(kept_labels)
    return kept_labels, kept_embeds, stats


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Export train-only teacher artifacts from full teacher artifacts and a clip split.")
    parser.add_argument("--source-label-path", type=Path, default=Config.source_label_path)
    parser.add_argument("--source-embed-path", type=Path, default=Config.source_embed_path)
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--out-dir", type=Path, default=Config.out_dir)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    return Config(
        source_label_path=args.source_label_path,
        source_embed_path=args.source_embed_path,
        split_path=args.split_path,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
    )


def main() -> None:
    cfg = parse_args()
    if not cfg.source_label_path.exists():
        raise FileNotFoundError(f"source label artifact not found: {cfg.source_label_path}")
    if not cfg.source_embed_path.exists():
        raise FileNotFoundError(f"source embed artifact not found: {cfg.source_embed_path}")
    if not cfg.split_path.exists():
        raise FileNotFoundError(f"split file not found: {cfg.split_path}")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out_label_path = cfg.out_dir / "final_all_labels.npy"
    out_embed_path = cfg.out_dir / "final_all_embeds.npy"
    out_summary_path = cfg.out_dir / "summary.json"

    if not cfg.overwrite and out_label_path.exists() and out_embed_path.exists():
        print(f"Train-only teacher artifacts already exist in {cfg.out_dir}. Use --overwrite to regenerate.")
        return

    split = json.loads(cfg.split_path.read_text(encoding="utf-8"))
    train_clips = set(split.get("train_clips", []))
    if not train_clips:
        raise RuntimeError(f"No train_clips found in split file: {cfg.split_path}")

    teacher_labels = np.load(cfg.source_label_path, allow_pickle=True).item()
    teacher_embeds = np.load(cfg.source_embed_path, allow_pickle=True).item()

    kept_labels, kept_embeds, stats = filter_teacher_artifacts(teacher_labels, teacher_embeds, train_clips)
    if not kept_labels:
        raise RuntimeError("Filtering produced no train-only teacher artifacts.")

    np.save(out_label_path, kept_labels)
    np.save(out_embed_path, kept_embeds)

    summary = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "train_clip_count": len(train_clips),
        "train_clips": sorted(train_clips),
        **stats,
    }
    out_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved train-only teacher label artifact: {out_label_path}")
    print(f"Saved train-only teacher embed artifact: {out_embed_path}")
    print(f"Saved summary: {out_summary_path}")
    print(
        f"Kept {stats['kept_count']} / {stats['source_label_count']} keys "
        f"across {len(train_clips)} train clips."
    )


if __name__ == "__main__":
    main()
