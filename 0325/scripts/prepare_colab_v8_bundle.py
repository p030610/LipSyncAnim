from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator


COMPACT_FILES = (
    "geometry81.npy",
    "pose6.npy",
    "mouth_projection63.npy",
    "lip_landmarks_roi.npy",
    "_COMPLETE.json",
)


@dataclass(frozen=True)
class BundleFile:
    source: Path
    archive_path: PurePosixPath


class TarShardWriter:
    def __init__(self, output_dir: Path, max_source_bytes: int) -> None:
        self.output_dir = output_dir
        self.max_source_bytes = max_source_bytes
        self.shards: list[dict[str, object]] = []
        self._tar: tarfile.TarFile | None = None
        self._path: Path | None = None
        self._source_bytes = 0
        self._file_count = 0

    def _open(self) -> None:
        index = len(self.shards)
        self._path = self.output_dir / f"hdtf_v8_data_{index:03d}.tar"
        self._tar = tarfile.open(self._path, mode="w", format=tarfile.PAX_FORMAT)
        self._source_bytes = 0
        self._file_count = 0

    def _close(self) -> None:
        if self._tar is None or self._path is None:
            return
        self._tar.close()
        self.shards.append(
            {
                "name": self._path.name,
                "archive_bytes": self._path.stat().st_size,
                "source_bytes": self._source_bytes,
                "file_count": self._file_count,
            }
        )
        self._tar = None
        self._path = None

    def add(self, item: BundleFile) -> None:
        size = item.source.stat().st_size
        if self._tar is None:
            self._open()
        elif self._file_count and self._source_bytes + size > self.max_source_bytes:
            self._close()
            self._open()
        assert self._tar is not None
        with item.source.open("rb") as handle:
            info = self._tar.gettarinfo(
                str(item.source),
                arcname=item.archive_path.as_posix(),
            )
            self._tar.addfile(info, handle)
        self._source_bytes += size
        self._file_count += 1

    def close(self) -> list[dict[str, object]]:
        self._close()
        return self.shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Package the current V8 code and the compact HDTF train/val inputs "
            "into Drive-friendly tar shards."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_EC2_Restore\LipSyncAnim"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\LipSyncAnim_ColabBundle\v8_frontal2d_v2"),
    )
    parser.add_argument("--shard-size-gib", type=float, default=2.0)
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=Path(
            "0325/runs/"
            "pose_aware_roi_generator_v8_hdtf_frontal2d_v2/"
            "checkpoint_last.pth"
        ),
    )
    parser.add_argument("--no-resume-checkpoint", action="store_true")
    parser.add_argument("--sha256", action="store_true")
    return parser.parse_args()


def load_train_val_clips(split_path: Path) -> list[str]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    clips = {
        str(clip_id)
        for split_name in ("train", "val")
        for clip_id in payload.get(split_name, [])
    }
    if not clips:
        raise RuntimeError(f"No train/val clips found in {split_path}")
    return sorted(clips)


def feature_index(root: Path, suffix: str) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in root.rglob(f"*{suffix}"):
        clip_id = path.name[: -len(suffix)]
        index[clip_id] = path
    return index


def relative_bundle_path(root_name: str, root: Path, path: Path) -> PurePosixPath:
    return PurePosixPath(root_name, *path.relative_to(root).parts)


def iter_data_files(data_root: Path, clip_ids: list[str]) -> Iterator[BundleFile]:
    processed = data_root / "processed"
    image_root = processed / "Image"
    marker_root = processed / "roi_metadata"
    compact_root = processed / "roi_metadata_frontal2d_v2"
    feature_root = processed / "features_layer6"
    speed_root = processed / "features_layer6_speed"
    split_path = data_root / "splits" / "hdtf_identity_split_v1.json"

    yield BundleFile(
        split_path,
        PurePosixPath("HDTF/splits/hdtf_identity_split_v1.json"),
    )
    feature_paths = feature_index(feature_root, "_c.npy")
    speed_paths = feature_index(speed_root, "_speed.npz")

    for clip_id in clip_ids:
        identity = clip_id.rsplit("_", 1)[0]
        marker = marker_root / f"{identity}_roi" / clip_id / "_COMPLETE.json"
        if not marker.exists():
            raise FileNotFoundError(f"Missing ROI marker: {marker}")
        payload = json.loads(marker.read_text(encoding="utf-8"))
        frame_count = int(payload.get("frame_count", 0))
        if frame_count <= 0:
            raise ValueError(f"Invalid frame_count for {clip_id}: {frame_count}")

        yield BundleFile(
            marker,
            relative_bundle_path("HDTF/processed/roi_metadata", marker_root, marker),
        )
        compact_dir = compact_root / f"{identity}_roi" / clip_id
        for name in COMPACT_FILES:
            path = compact_dir / name
            if not path.exists():
                raise FileNotFoundError(f"Missing compact V8 metadata: {path}")
            yield BundleFile(
                path,
                relative_bundle_path(
                    "HDTF/processed/roi_metadata_frontal2d_v2",
                    compact_root,
                    path,
                ),
            )

        feature = feature_paths.get(clip_id)
        if feature is None:
            raise FileNotFoundError(f"Missing layer-6 feature for {clip_id}")
        yield BundleFile(
            feature,
            relative_bundle_path(
                "HDTF/processed/features_layer6",
                feature_root,
                feature,
            ),
        )
        speed = speed_paths.get(clip_id)
        if speed is not None:
            yield BundleFile(
                speed,
                relative_bundle_path(
                    "HDTF/processed/features_layer6_speed",
                    speed_root,
                    speed,
                ),
            )

        roi_dir = image_root / f"{identity}_roi"
        for frame_idx in range(frame_count):
            image = roi_dir / f"{clip_id}_f{frame_idx:06d}.jpg"
            if not image.exists():
                raise FileNotFoundError(f"Missing ROI image: {image}")
            yield BundleFile(
                image,
                relative_bundle_path(
                    "HDTF/processed/Image",
                    image_root,
                    image,
                ),
            )


def add_tree(
    archive: tarfile.TarFile,
    source_root: Path,
    archive_root: PurePosixPath,
) -> None:
    for path in sorted(source_root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in {".pyc", ".pyo"} or "__pycache__" in path.parts:
            continue
        archive.add(
            path,
            arcname=PurePosixPath(
                archive_root,
                *path.relative_to(source_root).parts,
            ).as_posix(),
            recursive=False,
        )


def create_code_archive(args: argparse.Namespace) -> dict[str, object]:
    repo_root = args.repo_root.resolve()
    output = args.out_dir / "lipsyncanim_v8_code.tar.gz"
    probe = (
        repo_root
        / "0325/runs/hdtf_geometry_image_probe_frontal2d_v2/checkpoint_best.pth"
    )
    if not probe.exists():
        raise FileNotFoundError(f"Missing geometry probe checkpoint: {probe}")
    with tarfile.open(output, mode="w:gz", compresslevel=6) as archive:
        add_tree(
            archive,
            repo_root / "0325/src",
            PurePosixPath("LipSyncAnim/0325/src"),
        )
        requirements = repo_root / "0325/requirements-hdtf.txt"
        if requirements.exists():
            archive.add(
                requirements,
                arcname="LipSyncAnim/0325/requirements-hdtf.txt",
            )
        archive.add(
            probe,
            arcname=(
                "LipSyncAnim/0325/runs/"
                "hdtf_geometry_image_probe_frontal2d_v2/checkpoint_best.pth"
            ),
        )
        if not args.no_resume_checkpoint:
            resume = args.resume_checkpoint
            if not resume.is_absolute():
                resume = repo_root / resume
            if resume.exists():
                resume_run_dir = resume.parent
                archive_run_dir = (
                    "LipSyncAnim/0325/runs/"
                    "pose_aware_roi_generator_v8_hdtf_frontal2d_v2"
                )
                archive.add(
                    resume,
                    arcname=(
                        f"{archive_run_dir}/checkpoint_local_last.pth"
                    ),
                )
                for name in ("history.json", "config.json"):
                    sidecar = resume_run_dir / name
                    if sidecar.exists():
                        archive.add(
                            sidecar,
                            arcname=f"{archive_run_dir}/{name}",
                        )
    return {
        "name": output.name,
        "archive_bytes": output.stat().st_size,
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.data_root / "splits/hdtf_identity_split_v1.json"
    clip_ids = load_train_val_clips(split_path)
    code_archive = create_code_archive(args)

    writer = TarShardWriter(
        args.out_dir,
        max_source_bytes=max(1, int(args.shard_size_gib * 1024**3)),
    )
    started = time.monotonic()
    file_count = 0
    source_bytes = 0
    try:
        for item in iter_data_files(args.data_root, clip_ids):
            size = item.source.stat().st_size
            writer.add(item)
            file_count += 1
            source_bytes += size
            if file_count % 50_000 == 0:
                elapsed = max(time.monotonic() - started, 1e-6)
                print(
                    f"files={file_count:,} source_gib={source_bytes / 1024**3:.2f} "
                    f"rate={file_count / elapsed:.0f} files/s",
                    flush=True,
                )
    finally:
        shards = writer.close()

    archives = [code_archive, *shards]
    if args.sha256:
        for entry in archives:
            path = args.out_dir / str(entry["name"])
            entry["sha256"] = sha256(path)
            print(f"sha256 {path.name} {entry['sha256']}", flush=True)

    manifest = {
        "format": "lipsyncanim_colab_v8_bundle_v1",
        "created_unix": time.time(),
        "repo_root": str(args.repo_root.resolve()),
        "data_root": str(args.data_root.resolve()),
        "clip_count": len(clip_ids),
        "file_count": file_count,
        "source_bytes": source_bytes,
        "archives": archives,
        "colab_extract_root": "/content/v8_workspace",
    }
    manifest_path = args.out_dir / "bundle_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(
        f"bundle={args.out_dir} clips={len(clip_ids)} files={file_count:,} "
        f"source_gib={source_bytes / 1024**3:.2f} "
        f"archives={len(archives)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
