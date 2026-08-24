from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split large Colab bundle archives into browser-uploadable parts."
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(r"C:\LipSyncAnim_ColabBundle\v8_frontal2d_v2"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\LipSyncAnim_ColabUpload\v8_frontal2d_v2"),
    )
    parser.add_argument("--part-size-mib", type=int, default=1536)
    return parser.parse_args()


def split_file(
    source: Path,
    output_dir: Path,
    part_size: int,
) -> list[dict[str, int | str]]:
    parts: list[dict[str, int | str]] = []
    with source.open("rb") as reader:
        part_index = 0
        while True:
            chunk = reader.read(part_size)
            if not chunk:
                break
            name = f"{source.name}.part{part_index:03d}"
            path = output_dir / name
            path.write_bytes(chunk)
            parts.append({"name": name, "bytes": len(chunk)})
            part_index += 1
    return parts


def main() -> None:
    args = parse_args()
    bundle_dir = args.bundle_dir.resolve()
    output_dir = args.out_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shutil.copy2(manifest_path, output_dir / manifest_path.name)

    part_size = max(64, int(args.part_size_mib)) * 1024**2
    upload_archives: list[dict[str, object]] = []
    for index, row in enumerate(manifest["archives"], start=1):
        source = bundle_dir / str(row["name"])
        expected = int(row["archive_bytes"])
        if not source.exists() or source.stat().st_size != expected:
            raise RuntimeError(f"Missing or incomplete bundle archive: {source}")
        if expected <= part_size:
            destination = output_dir / source.name
            shutil.copy2(source, destination)
            parts = [{"name": source.name, "bytes": expected}]
            split = False
        else:
            parts = split_file(source, output_dir, part_size)
            if sum(int(part["bytes"]) for part in parts) != expected:
                raise RuntimeError(f"Split size mismatch: {source}")
            split = True
        upload_archives.append(
            {
                "name": source.name,
                "archive_bytes": expected,
                "split": split,
                "parts": parts,
            }
        )
        print(
            f"[{index}/{len(manifest['archives'])}] {source.name} "
            f"parts={len(parts)} size_gib={expected / 1024**3:.2f}",
            flush=True,
        )

    upload_manifest = {
        "format": "lipsyncanim_colab_upload_parts_v1",
        "bundle_manifest": "bundle_manifest.json",
        "part_size_bytes": part_size,
        "archives": upload_archives,
    }
    (output_dir / "upload_manifest.json").write_text(
        json.dumps(upload_manifest, indent=2),
        encoding="utf-8",
    )
    files = [path for path in output_dir.iterdir() if path.is_file()]
    total_bytes = sum(path.stat().st_size for path in files)
    print(
        f"upload_dir={output_dir} files={len(files)} "
        f"total_gib={total_bytes / 1024**3:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
