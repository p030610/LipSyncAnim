from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import requests
from remotezip import RemoteZip
from tqdm import tqdm


DEFAULT_ARCHIVE_URL = (
    "https://huggingface.co/datasets/NoahMartinezXiang/MEAD/"
    "resolve/main/MEAD.zip?download=true"
)
OFFICIAL_PROJECT_URL = "https://wywu.github.io/projects/MEAD/MEAD.html"
OFFICIAL_REPOSITORY_URL = "https://github.com/uniBruce/Mead"
OFFICIAL_TERMS_URL = (
    "https://raw.githubusercontent.com/uniBruce/Mead/master/"
    "Terms%20of%20Use_%20Mead.pdf"
)
IDENTITY_PATTERN = re.compile(r"/([MW]\d{3})_", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract only neutral MEAD clips from a range-readable ZIP."
    )
    parser.add_argument(
        "--output-root",
        default=r"D:\LipSyncAnim_MEAD_Neutral",
    )
    parser.add_argument("--archive-url", default=DEFAULT_ARCHIVE_URL)
    return parser.parse_args()


def download_terms(output_root: Path) -> None:
    target = output_root / "Terms_of_Use_MEAD.pdf"
    if target.exists() and target.stat().st_size > 0:
        return
    response = requests.get(OFFICIAL_TERMS_URL, timeout=60)
    response.raise_for_status()
    target.write_bytes(response.content)


def target_path(output_root: Path, archive_name: str) -> Path:
    parts = Path(archive_name).parts
    if parts and parts[0].lower() == "mead":
        parts = parts[1:]
    return output_root.joinpath(*parts)


def write_source_metadata(output_root: Path, archive_url: str) -> None:
    metadata = {
        "dataset": "MEAD neutral subset",
        "official_project": OFFICIAL_PROJECT_URL,
        "official_repository": OFFICIAL_REPOSITORY_URL,
        "mirror_archive": archive_url,
        "selection": "ZIP members whose path contains /Neutral/",
        "license_note": (
            "The official MEAD Terms of Use govern the dataset. The mirror's "
            "repository label does not replace the original dataset terms."
        ),
    }
    (output_root / "source.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    write_source_metadata(output_root, args.archive_url)
    download_terms(output_root)
    manifest_path = output_root / "manifest.jsonl"
    manifest_rows: dict[str, dict[str, object]] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            manifest_rows[str(row["path"])] = row

    with RemoteZip(args.archive_url) as archive:
        members = sorted(
            (
                info
                for info in archive.infolist()
                if not info.is_dir() and "/neutral/" in info.filename.lower()
            ),
            key=lambda info: info.filename,
        )
        if not members:
            raise RuntimeError("No /Neutral/ video members were found in the archive")

        with manifest_path.open("w", encoding="utf-8") as manifest:
            for info in tqdm(members, desc="MEAD neutral", unit="clip"):
                destination = target_path(output_root, info.filename)
                destination.parent.mkdir(parents=True, exist_ok=True)
                relative_path = destination.relative_to(output_root).as_posix()
                if destination.exists() and destination.stat().st_size == info.file_size:
                    existing = manifest_rows.get(relative_path)
                    if existing is None:
                        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
                        identity_match = IDENTITY_PATTERN.search("/" + info.filename)
                        existing = {
                            "path": relative_path,
                            "split": destination.relative_to(output_root).parts[0],
                            "identity": (
                                identity_match.group(1).upper()
                                if identity_match is not None
                                else ""
                            ),
                            "emotion": "neutral",
                            "bytes": info.file_size,
                            "sha256": digest,
                            "archive_member": info.filename,
                        }
                    manifest.write(json.dumps(existing) + "\n")
                    manifest.flush()
                    continue

                temporary = destination.with_suffix(destination.suffix + ".part")
                digest = hashlib.sha256()
                with archive.open(info) as source, temporary.open("wb") as sink:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        sink.write(chunk)
                        digest.update(chunk)
                if temporary.stat().st_size != info.file_size:
                    raise IOError(
                        f"Size mismatch for {info.filename}: "
                        f"{temporary.stat().st_size} != {info.file_size}"
                    )
                temporary.replace(destination)

                identity_match = IDENTITY_PATTERN.search("/" + info.filename)
                row = {
                    "path": relative_path,
                    "split": destination.relative_to(output_root).parts[0],
                    "identity": (
                        identity_match.group(1).upper()
                        if identity_match is not None
                        else ""
                    ),
                    "emotion": "neutral",
                    "bytes": info.file_size,
                    "sha256": digest.hexdigest(),
                    "archive_member": info.filename,
                }
                manifest.write(json.dumps(row) + "\n")
                manifest.flush()

    clips = list(output_root.glob("*/*/*.mp4"))
    print(f"download_complete clips={len(clips)} output={output_root}")


if __name__ == "__main__":
    main()
