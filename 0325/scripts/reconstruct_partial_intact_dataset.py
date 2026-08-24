from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


FRAME_RE = re.compile(r"(?:crop_)?f(?P<frame>\d+)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recover the longest lossless common segment from non-intact clips."
    )
    parser.add_argument("--scan", type=Path, required=True)
    parser.add_argument("--face-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--fps", type=float, default=30000 / 1001)
    parser.add_argument("--crf", type=int, default=17)
    return parser.parse_args()


def index_of(path: Path) -> int:
    match = FRAME_RE.search(path.stem)
    if match is None:
        raise ValueError(f"Cannot parse frame index: {path}")
    return int(match.group("frame"))


def indexed(paths) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for path in sorted(paths, key=lambda item: item.name.lower()):
        frame = index_of(path)
        # Multi-face frames may contain p1 and p2. The established dataset
        # convention treats the lowest person index as the primary track.
        result.setdefault(frame, path)
    return result


def contiguous_runs(indices: set[int]) -> list[tuple[int, int, int]]:
    runs: list[list[int]] = []
    for frame in sorted(indices):
        if not runs or frame != runs[-1][-1] + 1:
            runs.append([frame])
        else:
            runs[-1].append(frame)
    return [(run[0], run[-1], len(run)) for run in runs]


def resolve_audio(audio_root: Path, video_id: str) -> Path:
    subject, number_text = video_id.split("_", 1)
    number = int(number_text)
    directory = audio_root / f"{subject}_16khz"
    for path in (
        directory / f"{subject}_{number_text}.wav",
        directory / f"{subject}_{number:03d}.wav",
    ):
        if path.exists():
            return path
    raise FileNotFoundError(f"Audio not found for {video_id}")


def source_maps(face_root: Path, processed_root: Path, video_id: str) -> dict[str, dict[int, Path]]:
    subject = video_id.split("_", 1)[0]
    face_dir = face_root / video_id
    return {
        "original": indexed(face_dir.joinpath("original").glob("*_mask.jpg")),
        "masked": indexed(face_dir.joinpath("masked").glob("*_mask.jpg")),
        "geometry81": indexed(
            (processed_root / "frontalized_facial81_with_only_trainsets" / video_id).glob("*_mask.npy")
        ),
        "pose6": indexed((processed_root / "pose" / video_id).glob("*_mask.npy")),
        "roi": indexed(
            (processed_root / "Image" / f"{subject}_roi").glob(f"{video_id}_f*.jpg")
        ),
    }


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.hardlink_to(source)
    except OSError:
        shutil.copy2(source, target)


def person_suffix(path: Path) -> str:
    match = re.search(r"_p\d+_mask$", path.stem, re.IGNORECASE)
    return match.group(0) if match else "_p1_mask"


def run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(command)}\n{result.stderr}")


def trim_audio(source: Path, target: Path, start_seconds: float, duration: float) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_seconds:.10f}",
            "-i",
            str(source),
            "-t",
            f"{duration:.10f}",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(target),
        ]
    )


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def slice_features(
    source: Path, target: Path, source_audio_duration: float, start_seconds: float, end_seconds: float
) -> tuple[int, int, int]:
    features = np.load(source)
    start = int(round(start_seconds / source_audio_duration * len(features)))
    end = int(round(end_seconds / source_audio_duration * len(features)))
    start = max(0, min(start, len(features)))
    end = max(start + 1, min(end, len(features)))
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, features[start:end])
    return start, end, end - start


def encode_review(frames: list[Path], audio: Path, output: Path, fps: float, crf: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="partial_review_", dir=output.parent) as tmp_name:
        tmp = Path(tmp_name)
        for position, source in enumerate(frames):
            link_or_copy(source, tmp / f"{position:06d}.jpg")
        silent = tmp / "silent.mp4"
        run(
            [
                "ffmpeg", "-loglevel", "error", "-y",
                "-framerate", f"{fps:.10f}", "-i", str(tmp / "%06d.jpg"),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(silent),
            ]
        )
        run(
            [
                "ffmpeg", "-loglevel", "error", "-y",
                "-i", str(silent), "-i", str(audio),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-af", "apad", "-shortest",
                "-movflags", "+faststart", str(output),
            ]
        )


def main() -> None:
    args = parse_args()
    scan = json.loads(args.scan.read_text(encoding="utf-8"))
    excluded = set(args.exclude)
    candidates = []
    for scan_row in scan:
        video_id = str(scan_row["video_id"])
        if scan_row.get("full_intact") or video_id in excluded:
            continue
        maps = source_maps(args.face_root, args.processed_root, video_id)
        if not all(maps.values()):
            continue
        common = set.intersection(*(set(mapping) for mapping in maps.values()))
        runs = contiguous_runs(common)
        if not runs:
            continue
        best = max(runs, key=lambda run: (run[2], -run[0]))
        candidates.append((best[2], len(common), video_id, best, runs, maps, scan_row))

    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    selected = candidates[: args.top]
    manifest = []
    dataset_root = args.output_root / "dataset"
    review_root = args.output_root / "review_footage"
    for rank, (length, common_count, video_id, best, runs, maps, scan_row) in enumerate(selected, 1):
        start, end, _ = best
        subject = video_id.split("_", 1)[0]
        reconstructed_id = f"{video_id}_recon_f{start}_{end}"
        frame_range = range(start, end + 1)

        original_out = dataset_root / "face" / reconstructed_id / "original"
        masked_out = dataset_root / "face" / reconstructed_id / "masked"
        geometry_out = dataset_root / "geometry81" / reconstructed_id
        pose_out = dataset_root / "pose6" / reconstructed_id
        roi_out = dataset_root / "Image" / f"{subject}_roi"
        for new_frame, source_frame in enumerate(frame_range):
            original_source = maps["original"][source_frame]
            masked_source = maps["masked"][source_frame]
            geometry_source = maps["geometry81"][source_frame]
            pose_source = maps["pose6"][source_frame]
            link_or_copy(
                original_source,
                original_out / f"crop_f{new_frame}{person_suffix(original_source)}.jpg",
            )
            link_or_copy(
                masked_source,
                masked_out / f"crop_f{new_frame}{person_suffix(masked_source)}.jpg",
            )
            link_or_copy(
                geometry_source,
                geometry_out / f"crop_f{new_frame}{person_suffix(geometry_source)}.npy",
            )
            link_or_copy(
                pose_source,
                pose_out / f"crop_f{new_frame}{person_suffix(pose_source)}.npy",
            )
            link_or_copy(maps["roi"][source_frame], roi_out / f"{reconstructed_id}_f{new_frame}.jpg")

        source_audio = resolve_audio(args.audio_root, video_id)
        start_seconds = start / args.fps
        duration = length / args.fps
        end_seconds = start_seconds + duration
        audio_out = dataset_root / "audio" / f"{reconstructed_id}.wav"
        trim_audio(source_audio, audio_out, start_seconds, duration)

        source_feature = (
            args.processed_root / "features_layer6" / f"{subject}_16khz" / f"{video_id}_c.npy"
        )
        feature_out = (
            dataset_root / "features_layer6" / f"{subject}_16khz" / f"{reconstructed_id}_c.npy"
        )
        feature_slice = None
        if source_feature.exists():
            feature_slice = slice_features(
                source_feature,
                feature_out,
                wav_duration(source_audio),
                start_seconds,
                end_seconds,
            )

        review = review_root / f"{rank:02d}_{reconstructed_id}_{length}f_review_h264.mp4"
        encode_review([maps["original"][frame] for frame in frame_range], audio_out, review, args.fps, args.crf)
        manifest.append(
            {
                "rank": rank,
                "source_video_id": video_id,
                "reconstructed_id": reconstructed_id,
                "source_frame_start": start,
                "source_frame_end": end,
                "reconstructed_frame_count": length,
                "all_common_frame_count": common_count,
                "common_runs": [list(run) for run in runs],
                "source_counts": {
                    name: len(mapping) for name, mapping in maps.items()
                },
                "scan_counts": {
                    key: scan_row.get(key)
                    for key in ("gt", "pose", "roi", "masked", "original")
                },
                "audio_source": str(source_audio.resolve()),
                "audio_trim_start_seconds": start_seconds,
                "audio_trim_duration_seconds": duration,
                "feature_source": str(source_feature.resolve()) if source_feature.exists() else None,
                "feature_slice_start_end_count": list(feature_slice) if feature_slice else None,
                "bundle_root": str(dataset_root.resolve()),
                "review_footage": str(review.resolve()),
            }
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "reconstruction_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(manifest), "manifest": str(manifest_path), "clips": manifest}, indent=2))


if __name__ == "__main__":
    main()
