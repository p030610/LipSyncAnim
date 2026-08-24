from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator.prosody import (  # noqa: E402
    extract_prosody,
    load_audio_ffmpeg,
    save_prosody_cache,
)


PILOT_CLIPS = (
    "AdamKinzinger0_0", "AdamSchiff_0", "AlexandriaOcasioCortez_0",
    "AndyKim_0", "BarackObama_0", "AnnMarieBuerkle_0", "DanKildee1_0",
    "JohnKasich3_0", "MarkWarner_0", "MittRomney_0",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache normalized F0/voicing/RMS aligned to HDTF wav2vec frames.")
    parser.add_argument("--clip-ids", default=",".join(PILOT_CLIPS))
    parser.add_argument("--video-root", type=Path, default=Path(r"D:\LipSyncAnim_HDTF\clips_cfr25"))
    parser.add_argument("--feature-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6"))
    parser.add_argument("--out-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\prosody50_v1"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--max-video-frames",
        type=int,
        default=300,
        help="At 25 FPS. Use 0 to cache each complete recording.",
    )
    parser.add_argument("--summary-out", type=Path, default=PROJECT_ROOT / "0325" / "runs" / "lower_face_audio_motion_v1" / "prosody_pilot_summary.json")
    return parser.parse_args()


def feature_path(root: Path, clip: str) -> Path:
    matches = list(root.rglob(f"{clip}_c.npy"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one wav2vec feature for {clip}, got {matches}")
    return matches[0]


def process_clip(args: argparse.Namespace, clip: str) -> dict[str, object]:
    output = args.out_root / f"{clip}_prosody.npy"
    if output.exists() and not args.overwrite:
        return json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    wav2vec = np.load(feature_path(args.feature_root, clip), mmap_mode="r")
    target_frames = len(wav2vec)
    duration = None
    if args.max_video_frames > 0:
        target_frames = min(target_frames, args.max_video_frames * 2)
        duration = args.max_video_frames / 25.0
    waveform = load_audio_ffmpeg(
        args.video_root / f"{clip}.mp4", duration_seconds=duration
    )
    features, report = extract_prosody(waveform, target_frames=target_frames)
    report.update(
        {"clip_id": clip, "video": str(args.video_root / f"{clip}.mp4")}
    )
    save_prosody_cache(output, features, report)
    return report


def main() -> None:
    args = parse_args()
    clips = [value.strip() for value in args.clip_ids.split(",") if value.strip()]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            reports = list(
                tqdm(
                    executor.map(process_clip, [args] * len(clips), clips),
                    total=len(clips),
                    desc="prosody_cache",
                )
            )
    else:
        reports = [process_clip(args, clip) for clip in tqdm(clips, desc="prosody_cache")]
    summary = {
        "stage": "hdtf_prosody50_v1",
        "clip_count": len(reports),
        "all_cover_requested_video_frames": all(
            int(report["output_frames"])
            >= min(
                len(np.load(feature_path(args.feature_root, str(report["clip_id"])), mmap_mode="r")),
                args.max_video_frames * 2 if args.max_video_frames > 0 else 10**18,
            )
            for report in reports
        ),
        "max_video_frames": int(args.max_video_frames),
        "clips": reports,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
