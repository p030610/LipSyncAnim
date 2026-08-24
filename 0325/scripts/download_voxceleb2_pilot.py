from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any


IDENTITY_RE = re.compile(r"^id\d{5}$")
FRAME_RE = re.compile(
    r"^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$"
)
STATUS_LOCK = threading.Lock()


def run_command(command: list[str], *, quiet: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )


def require_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"Required executable is missing from PATH: {name}")
    return path


def archive_parts(member_name: str) -> tuple[str, str, str] | None:
    parts = Path(member_name).parts
    for index, part in enumerate(parts):
        if IDENTITY_RE.match(part) and index + 2 < len(parts):
            youtube_id = parts[index + 1]
            utterance_name = parts[index + 2]
            if utterance_name.lower().endswith(".txt"):
                return part, youtube_id, Path(utterance_name).stem
    return None


def parse_track(text: str) -> dict[str, Any]:
    identity = ""
    reference = ""
    frames: list[list[float]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Identity"):
            identity = stripped.split(":", 1)[1].strip()
            continue
        if stripped.startswith("Reference"):
            reference = stripped.split(":", 1)[1].strip()
            continue
        match = FRAME_RE.match(line)
        if match:
            frames.append([float(value) for value in match.groups()])
    if not identity or not reference or not frames:
        raise ValueError("Track metadata is missing identity, reference, or frame rows")
    return {
        "identity": identity,
        "reference": reference,
        "start_frame": int(frames[0][0]),
        "end_frame": int(frames[-1][0]),
        "frame_count": len(frames),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def prepare_manifest(args: argparse.Namespace) -> None:
    metadata_zip = Path(args.metadata_zip).resolve()
    output_root = Path(args.output_root).resolve()
    manifest_path = Path(args.manifest).resolve()
    tracks_root = output_root / "metadata" / "selected_tracks"
    tracks_root.mkdir(parents=True, exist_ok=True)

    print(f"Opening metadata archive: {metadata_zip}", flush=True)
    with zipfile.ZipFile(metadata_zip) as archive:
        members = [info for info in archive.infolist() if archive_parts(info.filename)]
        print(f"Indexed {len(members):,} utterance tracks", flush=True)

        videos_by_identity: dict[str, set[str]] = defaultdict(set)
        for info in members:
            identity, youtube_id, _ = archive_parts(info.filename)  # type: ignore[misc]
            videos_by_identity[identity].add(youtube_id)

        eligible = sorted(
            identity
            for identity, videos in videos_by_identity.items()
            if len(videos) >= args.videos_per_speaker
        )
        if len(eligible) < args.speakers:
            raise RuntimeError(
                f"Only {len(eligible)} speakers have at least "
                f"{args.videos_per_speaker} source videos"
            )

        rng = random.Random(args.seed)
        selected_identities = sorted(rng.sample(eligible, args.speakers))
        selected_set = set(selected_identities)
        candidates: dict[tuple[str, str], zipfile.ZipInfo] = {}
        for info in members:
            parsed = archive_parts(info.filename)
            if parsed is None:
                continue
            identity, youtube_id, _ = parsed
            if identity not in selected_set:
                continue
            key = (identity, youtube_id)
            current = candidates.get(key)
            if current is None or abs(info.file_size - args.target_track_bytes) < abs(
                current.file_size - args.target_track_bytes
            ):
                candidates[key] = info

        rows: list[dict[str, Any]] = []
        skipped_short_identities: list[dict[str, Any]] = []
        for speaker_index, identity in enumerate(selected_identities, start=1):
            row_start = len(rows)
            speaker_candidates = sorted(
                (
                    (youtube_id, info)
                    for (speaker_id, youtube_id), info in candidates.items()
                    if speaker_id == identity
                ),
                key=lambda item: item[0],
            )
            rng.shuffle(speaker_candidates)
            accepted = 0
            for youtube_id, info in speaker_candidates:
                text = archive.read(info).decode("utf-8", errors="replace")
                try:
                    track = parse_track(text)
                except ValueError:
                    continue
                duration = track["frame_count"] / args.fps
                if not args.min_seconds <= duration <= args.max_seconds:
                    continue

                _, _, utterance_id = archive_parts(info.filename)  # type: ignore[misc]
                track_path = tracks_root / identity / youtube_id / f"{utterance_id}.txt"
                track_path.parent.mkdir(parents=True, exist_ok=True)
                track_path.write_text(text, encoding="utf-8", newline="\n")

                start_sec = track["start_frame"] / args.fps
                end_sec = (track["end_frame"] + 1) / args.fps
                clip_relpath = (
                    Path("raw_clips") / identity / youtube_id / f"{utterance_id}.mp4"
                )
                rows.append(
                    {
                        "speaker_id": identity,
                        "youtube_id": youtube_id,
                        "utterance_id": utterance_id,
                        "source_url": f"https://www.youtube.com/watch?v={youtube_id}",
                        "start_frame": track["start_frame"],
                        "end_frame": track["end_frame"],
                        "frame_count": track["frame_count"],
                        "start_sec": round(start_sec, 6),
                        "end_sec": round(end_sec, 6),
                        "duration_sec": round(end_sec - start_sec, 6),
                        "track_relpath": str(track_path.relative_to(output_root)),
                        "clip_relpath": str(clip_relpath),
                    }
                )
                accepted += 1
                if accepted >= args.videos_per_speaker:
                    break
            if accepted < args.videos_per_speaker:
                del rows[row_start:]
                skipped_short_identities.append(
                    {
                        "speaker_id": identity,
                        "accepted_clips": accepted,
                        "required_clips": args.videos_per_speaker,
                    }
                )
                print(
                    f"\nSkip {identity}: only {accepted}/"
                    f"{args.videos_per_speaker} clips passed duration filtering",
                    flush=True,
                )
                continue
            print(
                f"\rSelected speakers: {speaker_index:3d}/{len(selected_identities)}",
                end="",
                flush=True,
            )

    rows.sort(key=lambda row: (row["speaker_id"], row["youtube_id"], row["utterance_id"]))
    write_jsonl(manifest_path, rows)
    summary = {
        "dataset": "VoxCeleb2 dev pilot",
        "seed": args.seed,
        "fps": args.fps,
        "speaker_count": len({row["speaker_id"] for row in rows}),
        "clip_count": len(rows),
        "videos_per_speaker": args.videos_per_speaker,
        "skipped_identity_count": len(skipped_short_identities),
        "skipped_identities": skipped_short_identities,
        "selected_duration_hours": round(
            sum(row["duration_sec"] for row in rows) / 3600.0, 4
        ),
        "manifest": str(manifest_path),
    }
    summary_path = manifest_path.with_name("pilot_selection_summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print()
    print(json.dumps(summary, indent=2), flush=True)


def probe_duration(path: Path) -> float:
    result = run_command(
        [
            require_tool("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        quiet=True,
    )
    if result.returncode != 0:
        return 0.0
    try:
        return float(result.stdout.strip())
    except (TypeError, ValueError):
        return 0.0


def append_status(path: Path, row: dict[str, Any]) -> None:
    with STATUS_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def download_one(
    row: dict[str, Any],
    *,
    output_root: Path,
    status_path: Path,
    cookies_from_browser: str | None,
    format_selector: str,
) -> dict[str, Any]:
    final_path = output_root / row["clip_relpath"]
    final_path.parent.mkdir(parents=True, exist_ok=True)
    expected_duration = float(row["duration_sec"])
    existing_duration = probe_duration(final_path) if final_path.exists() else 0.0
    if existing_duration >= max(1.0, expected_duration * 0.8):
        result = {
            "status": "skipped_existing",
            "speaker_id": row["speaker_id"],
            "youtube_id": row["youtube_id"],
            "utterance_id": row["utterance_id"],
            "clip": str(final_path),
            "duration_sec": round(existing_duration, 3),
            "timestamp": time.time(),
        }
        append_status(status_path, result)
        return result

    with tempfile.TemporaryDirectory(prefix="vox2_", dir=str(output_root / "tmp")) as tmp:
        temp_root = Path(tmp)
        output_template = str(temp_root / "source.%(ext)s")
        section = f"*{row['start_sec']}-{row['end_sec']}"
        command = [
            require_tool("yt-dlp"),
            "--no-playlist",
            "--no-progress",
            "--newline",
            "--retries",
            "10",
            "--fragment-retries",
            "10",
            "--socket-timeout",
            "30",
            "--concurrent-fragments",
            "4",
            "--js-runtimes",
            "node",
            "--remote-components",
            "ejs:github",
            "--download-sections",
            section,
            "--force-keyframes-at-cuts",
            "--merge-output-format",
            "mp4",
            "-f",
            format_selector,
            "-o",
            output_template,
        ]
        if cookies_from_browser:
            command.extend(["--cookies-from-browser", cookies_from_browser])
        command.append(row["source_url"])
        yt_result = run_command(command)
        source_files = [
            path
            for path in temp_root.glob("source.*")
            if path.suffix not in {".part", ".ytdl", ".json"}
        ]
        if yt_result.returncode != 0 or not source_files:
            message = (yt_result.stdout or "yt-dlp produced no media file")[-2000:]
            result = {
                "status": "download_failed",
                "speaker_id": row["speaker_id"],
                "youtube_id": row["youtube_id"],
                "utterance_id": row["utterance_id"],
                "error": message,
                "timestamp": time.time(),
            }
            append_status(status_path, result)
            return result

        source_path = max(source_files, key=lambda path: path.stat().st_size)
        temporary_final = final_path.with_suffix(".pending.mp4")
        ffmpeg_command = [
            require_tool("ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_path),
            "-vf",
            "fps=25",
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(temporary_final),
        ]
        ffmpeg_result = run_command(ffmpeg_command)
        duration = probe_duration(temporary_final) if temporary_final.exists() else 0.0
        if ffmpeg_result.returncode != 0 or duration < max(1.0, expected_duration * 0.7):
            temporary_final.unlink(missing_ok=True)
            message = (ffmpeg_result.stdout or "normalized clip is too short")[-2000:]
            result = {
                "status": "normalize_failed",
                "speaker_id": row["speaker_id"],
                "youtube_id": row["youtube_id"],
                "utterance_id": row["utterance_id"],
                "error": message,
                "duration_sec": round(duration, 3),
                "timestamp": time.time(),
            }
            append_status(status_path, result)
            return result

        temporary_final.replace(final_path)
        result = {
            "status": "downloaded",
            "speaker_id": row["speaker_id"],
            "youtube_id": row["youtube_id"],
            "utterance_id": row["utterance_id"],
            "clip": str(final_path),
            "duration_sec": round(duration, 3),
            "bytes": final_path.stat().st_size,
            "timestamp": time.time(),
        }
        append_status(status_path, result)
        return result


def download_manifest(args: argparse.Namespace) -> None:
    require_tool("yt-dlp")
    require_tool("ffmpeg")
    require_tool("ffprobe")
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "tmp").mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest).resolve()
    status_path = Path(args.status_log).resolve()
    rows = read_jsonl(manifest_path)
    if args.limit:
        rows = rows[: args.limit]

    print(
        f"Downloading {len(rows)} clips with {args.workers} workers to {output_root}",
        flush=True,
    )
    counts: dict[str, int] = defaultdict(int)
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                download_one,
                row,
                output_root=output_root,
                status_path=status_path,
                cookies_from_browser=args.cookies_from_browser,
                format_selector=args.format,
            )
            for row in rows
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            completed += 1
            counts[result["status"]] += 1
            print(
                f"[{completed:4d}/{len(rows)}] {result['status']:<18} "
                f"{result['speaker_id']}/{result['youtube_id']}/"
                f"{result['utterance_id']}",
                flush=True,
            )

    successful_paths = [
        output_root / row["clip_relpath"]
        for row in rows
        if (output_root / row["clip_relpath"]).is_file()
    ]
    summary = {
        "requested_clips": len(rows),
        "available_clips": len(successful_paths),
        "available_speakers": len(
            {
                row["speaker_id"]
                for row in rows
                if (output_root / row["clip_relpath"]).is_file()
            }
        ),
        "bytes": sum(path.stat().st_size for path in successful_paths),
        "status_counts_this_run": dict(sorted(counts.items())),
        "manifest": str(manifest_path),
        "status_log": str(status_path),
    }
    summary_path = status_path.with_name("download_summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and download a reproducible VoxCeleb2 video pilot."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare", help="Select speakers and clips from the official dev metadata ZIP."
    )
    prepare.add_argument("--metadata-zip", required=True)
    prepare.add_argument("--output-root", required=True)
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--speakers", type=int, default=100)
    prepare.add_argument("--videos-per-speaker", type=int, default=5)
    prepare.add_argument("--seed", type=int, default=325)
    prepare.add_argument("--fps", type=float, default=25.0)
    prepare.add_argument("--min-seconds", type=float, default=3.0)
    prepare.add_argument("--max-seconds", type=float, default=12.0)
    prepare.add_argument("--target-track-bytes", type=int, default=6500)
    prepare.set_defaults(func=prepare_manifest)

    download = subparsers.add_parser(
        "download", help="Download selected YouTube sections and normalize to CFR 25 fps."
    )
    download.add_argument("--manifest", required=True)
    download.add_argument("--output-root", required=True)
    download.add_argument("--status-log", required=True)
    download.add_argument("--workers", type=int, default=6)
    download.add_argument("--limit", type=int)
    download.add_argument("--cookies-from-browser")
    download.add_argument(
        "--format",
        default="bv*[height<=720]+ba/b[height<=720]",
        help="yt-dlp format selector.",
    )
    download.set_defaults(func=download_manifest)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("Interrupted. Existing clips and the append-only status log are preserved.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
