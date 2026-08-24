from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


FRAME_RE = re.compile(r"crop_f(?P<frame>\d+)_", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct frame-intact dataset clips as audio review footage."
    )
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--face-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--fps", type=float, default=30000 / 1001)
    parser.add_argument("--crf", type=int, default=17)
    return parser.parse_args()


def frame_index(path: Path) -> int:
    match = FRAME_RE.search(path.name)
    if match is None:
        raise ValueError(f"Cannot parse frame index: {path}")
    return int(match.group("frame"))


def resolve_audio(audio_root: Path, video_id: str) -> Path:
    subject, number_text = video_id.split("_", 1)
    number = int(number_text)
    directory = audio_root / f"{subject}_16khz"
    candidates = [
        directory / f"{subject}_{number_text}.wav",
        directory / f"{subject}_{number:03d}.wav",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Audio not found for {video_id}: {candidates}")


def run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(command)}\n{result.stderr}"
        )


def reconstruct_clip(
    frame_paths: list[Path], audio_path: Path, output_path: Path, fps: float, crf: int
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="intact_review_", dir=output_path.parent) as tmp_name:
        tmp = Path(tmp_name)
        for position, source in enumerate(frame_paths):
            target = tmp / f"{position:06d}{source.suffix.lower()}"
            try:
                target.hardlink_to(source)
            except OSError:
                shutil.copy2(source, target)

        silent = tmp / "silent.mp4"
        run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                f"{fps:.10f}",
                "-i",
                str(tmp / "%06d.jpg"),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(silent),
            ]
        )
        run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(silent),
                "-i",
                str(audio_path),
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
                "-af",
                "apad",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )


def main() -> None:
    args = parse_args()
    scan = json.loads(args.scan.read_text(encoding="utf-8"))
    excluded = set(args.exclude)
    candidates = sorted(
        (
            row
            for row in scan
            if row.get("full_intact") and row["video_id"] not in excluded
        ),
        key=lambda row: (-int(row["common"]), row["video_id"]),
    )[: args.top]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for rank, candidate in enumerate(candidates, start=1):
        video_id = str(candidate["video_id"])
        subject = video_id.split("_", 1)[0]
        original_dir = args.face_root / video_id / "original"
        masked_dir = args.face_root / video_id / "masked"
        frame_paths = sorted(original_dir.glob("*.jpg"), key=frame_index)
        indices = [frame_index(path) for path in frame_paths]
        expected = list(range(len(frame_paths)))
        if indices != expected:
            raise ValueError(f"{video_id}: non-contiguous original frames: {indices}")
        if len(frame_paths) != int(candidate["common"]):
            raise ValueError(
                f"{video_id}: scan={candidate['common']} original={len(frame_paths)}"
            )

        audio_path = resolve_audio(args.audio_root, video_id)
        output_path = args.output_dir / f"{rank:02d}_{video_id}_{len(frame_paths)}f_review_h264.mp4"
        reconstruct_clip(frame_paths, audio_path, output_path, args.fps, args.crf)

        rows.append(
            {
                "rank": rank,
                "video_id": video_id,
                "frame_count": len(frame_paths),
                "first_frame": indices[0],
                "last_frame": indices[-1],
                "fps": args.fps,
                "review_footage": str(output_path.resolve()),
                "original_frames": str(original_dir.resolve()),
                "masked_frames": str(masked_dir.resolve()),
                "geometry81": str(
                    (args.processed_root / "frontalized_facial81_with_only_trainsets" / video_id).resolve()
                ),
                "pose6": str((args.processed_root / "pose" / video_id).resolve()),
                "roi_frames": str((args.processed_root / "Image" / f"{subject}_roi").resolve()),
                "roi_pattern": f"{video_id}_f*.jpg",
                "audio": str(audio_path.resolve()),
                "wav2vec_layer6": str(
                    (
                        args.processed_root
                        / "features_layer6"
                        / f"{subject}_16khz"
                        / f"{video_id}_c.npy"
                    ).resolve()
                ),
            }
        )

    json_path = args.output_dir / "intact_review_manifest.json"
    csv_path = args.output_dir / "intact_review_manifest.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"count": len(rows), "manifest": str(json_path), "clips": rows}, indent=2))


if __name__ == "__main__":
    main()
