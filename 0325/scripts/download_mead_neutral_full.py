from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any

import gdown
import requests
from huggingface_hub import get_token
from tqdm import tqdm


OFFICIAL_FOLDER_ID = "1GwXP-KpWOxOenOxITTsURJZQ_1pkd4-j"
OFFICIAL_PROJECT_URL = "https://wywu.github.io/projects/MEAD/MEAD.html"
OFFICIAL_REPOSITORY_URL = "https://github.com/uniBruce/Mead"
OFFICIAL_TERMS_URL = (
    "https://raw.githubusercontent.com/uniBruce/Mead/master/"
    "Terms%20of%20Use_%20Mead.pdf"
)
HF_REPO = "jordantencent/my_MEAD"
HF_TREE_URL = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main"
DRIVE_DOWNLOAD_URL = "https://drive.usercontent.google.com/download"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download the complete neutral subset from the official 48-identity "
            "MEAD Part0 release. Official archives mirrored on Hugging Face are "
            "preferred; missing archives fall back to resumable Drive ranges."
        )
    )
    parser.add_argument(
        "--output-root",
        default=r"D:\LipSyncAnim_MEAD_Neutral_Full",
    )
    parser.add_argument("--aria2c", default="aria2c")
    parser.add_argument("--hf-cli", default="hf")
    parser.add_argument(
        "--hf-backend",
        choices=("aria2", "xet"),
        default="aria2",
        help="Use disk-backed aria2 for large archives or Hugging Face Xet.",
    )
    parser.add_argument(
        "--hf-home",
        default="",
        help="Hugging Face/Xet cache root; defaults to <output-root>/.hf_home.",
    )
    parser.add_argument("--connections", type=int, default=16)
    parser.add_argument("--drive-workers", type=int, default=12)
    parser.add_argument("--drive-chunk-mib", type=int, default=1)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--actor", action="append", default=[])
    return parser.parse_args()


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def download_small_file(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    destination.write_bytes(response.content)


def range_size(file_id: str) -> int:
    response = requests.get(
        DRIVE_DOWNLOAD_URL,
        params={"id": file_id, "export": "download", "confirm": "t"},
        headers={"Range": "bytes=0-0"},
        stream=True,
        timeout=(30, 90),
    )
    try:
        if response.status_code != 206:
            raise RuntimeError(
                f"Drive size probe failed for {file_id}: HTTP {response.status_code}"
            )
        content_range = response.headers.get("Content-Range", "")
        match = re.search(r"/(\d+)$", content_range)
        if match is None:
            raise RuntimeError(f"Missing Drive Content-Range for {file_id}")
        return int(match.group(1))
    finally:
        response.close()


def official_catalog(cache_path: Path) -> list[dict[str, Any]]:
    if cache_path.exists():
        rows = json.loads(cache_path.read_text(encoding="utf-8"))
        if rows and all(int(row.get("size", 0)) > 0 for row in rows):
            return rows

    files = gdown.download_folder(
        id=OFFICIAL_FOLDER_ID,
        skip_download=True,
        quiet=True,
    )

    def inspect(item: Any) -> dict[str, Any]:
        path = str(item.path).replace("\\", "/")
        return {
            "id": item.id,
            "path": path,
            "actor": path.split("/", 1)[0],
            "size": range_size(item.id),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(inspect, files))
    rows.sort(key=lambda row: row["path"])
    atomic_json(cache_path, rows)
    return rows


def hf_catalog() -> list[dict[str, Any]]:
    response = requests.get(
        HF_TREE_URL,
        params={"recursive": "true", "limit": 1000},
        timeout=60,
    )
    response.raise_for_status()
    rows = []
    for item in response.json():
        path = str(item.get("path", ""))
        if not path.lower().endswith(".tar"):
            continue
        rows.append(
            {
                "path": path,
                "size": int(item.get("size", 0)),
                "sha256": str((item.get("lfs") or {}).get("oid", "")),
            }
        )
    return rows


def hf_download_url(mirror_path: str) -> str:
    quoted_path = requests.utils.quote(mirror_path, safe="/")
    resolver_url = (
        f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
        f"{quoted_path}?download=true"
    )
    token = get_token()
    if not token:
        return resolver_url
    response = requests.get(
        resolver_url,
        headers={"Authorization": f"Bearer {token}"},
        allow_redirects=False,
        stream=True,
        timeout=60,
    )
    try:
        response.raise_for_status()
        location = response.headers.get("Location")
        return requests.compat.urljoin(resolver_url, location) if location else resolver_url
    finally:
        response.close()


def archive_kind(path: str) -> str:
    name = PurePosixPath(path).name.lower()
    return "audio" if "audio" in name else "video"


def identity_tokens(actor: str) -> tuple[str, ...]:
    prefix = actor[0].lower()
    number = str(int(actor[1:]))
    return (actor.lower(), f"{prefix}{number}", f"{prefix}_{number}")


def mirror_score(actor: str, official_path: str, mirror_path: str) -> int:
    name = PurePosixPath(mirror_path).stem.lower()
    score = 0
    for token in identity_tokens(actor):
        if token in name:
            score += 20 + len(token)
    official_name = PurePosixPath(official_path).stem.lower()
    if official_name == name:
        score += 5
    return score


def attach_sources(
    official: list[dict[str, Any]], mirror: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for item in official:
        kind = archive_kind(item["path"])
        candidates = [
            candidate
            for candidate in mirror
            if candidate["size"] == item["size"]
            and archive_kind(candidate["path"]) == kind
        ]
        candidates.sort(
            key=lambda candidate: mirror_score(
                item["actor"], item["path"], candidate["path"]
            ),
            reverse=True,
        )
        row = dict(item)
        if candidates:
            selected = candidates[0]
            row.update(
                {
                    "source": "huggingface",
                    "mirror_path": selected["path"],
                    "sha256": selected["sha256"],
                }
            )
        else:
            row.update({"source": "google_drive", "sha256": ""})
        rows.append(row)
    return rows


def aria2_download(
    aria2c: str,
    url: str,
    destination: Path,
    expected_size: int,
    connections: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == expected_size:
        control = destination.with_suffix(destination.suffix + ".aria2")
        if not control.exists():
            return
    command = [
        aria2c,
        "--continue=true",
        "--auto-file-renaming=false",
        "--allow-overwrite=true",
        f"--max-connection-per-server={connections}",
        f"--split={connections}",
        "--min-split-size=4M",
        "--file-allocation=none",
        "--max-tries=0",
        "--retry-wait=5",
        "--connect-timeout=30",
        "--timeout=60",
        "--summary-interval=10",
        f"--dir={destination.parent}",
        f"--out={destination.name}",
        url,
    ]
    subprocess.run(command, check=True)
    if destination.stat().st_size != expected_size:
        raise IOError(
            f"Archive size mismatch: {destination.stat().st_size} != {expected_size}"
        )


def hf_download(
    hf_cli: str,
    hf_home: Path,
    mirror_path: str,
    destination: Path,
    expected_size: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    control = destination.with_suffix(destination.suffix + ".aria2")
    if (
        destination.exists()
        and destination.stat().st_size == expected_size
        and not control.exists()
    ):
        return

    local_dir = destination.parent.parent / "hf" / destination.name
    local_file = local_dir / Path(*PurePosixPath(mirror_path).parts)
    local_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["HF_HOME"] = str(hf_home)
    environment["HF_XET_HIGH_PERFORMANCE"] = "1"
    command = [
        hf_cli,
        "download",
        HF_REPO,
        mirror_path,
        "--repo-type",
        "dataset",
        "--local-dir",
        str(local_dir),
    ]
    subprocess.run(command, check=True, env=environment)
    if not local_file.exists() or local_file.stat().st_size != expected_size:
        actual = local_file.stat().st_size if local_file.exists() else -1
        raise IOError(f"Hugging Face size mismatch: {actual} != {expected_size}")

    # Keep any aria partial until the complete Xet download is available.
    destination.unlink(missing_ok=True)
    control.unlink(missing_ok=True)
    local_file.replace(destination)


def drive_range_download(
    item: dict[str, Any],
    destination: Path,
    workers: int,
    chunk_size: int,
) -> None:
    expected_size = int(item["size"])
    temporary = destination.with_suffix(destination.suffix + ".part")
    state_path = destination.with_suffix(destination.suffix + ".ranges.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size == expected_size:
        return
    chunk_count = (expected_size + chunk_size - 1) // chunk_size
    completed: set[int] = set()
    if state_path.exists() and temporary.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            int(state.get("size", -1)) == expected_size
            and int(state.get("chunk_size", -1)) == chunk_size
        ):
            completed = {int(value) for value in state.get("completed", [])}
    with temporary.open("ab") as stream:
        stream.truncate(expected_size)
    lock = threading.Lock()

    def fetch(index: int) -> tuple[int, int]:
        start = index * chunk_size
        end = min(expected_size, start + chunk_size) - 1
        length = end - start + 1
        params = {"id": item["id"], "export": "download", "confirm": "t"}
        for attempt in range(20):
            try:
                response = requests.get(
                    DRIVE_DOWNLOAD_URL,
                    params=params,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=(30, 180),
                )
                content_range = response.headers.get("Content-Range", "")
                valid = (
                    response.status_code == 206
                    and len(response.content) == length
                    and content_range.startswith(f"bytes {start}-{end}/")
                )
                if valid:
                    with lock, temporary.open("r+b", buffering=0) as stream:
                        stream.seek(start)
                        stream.write(response.content)
                    return index, length
            except requests.RequestException:
                pass
            time.sleep(min(60, 2 ** min(attempt, 6)))
        raise RuntimeError(f"Drive range {index}/{chunk_count} failed")

    pending = [index for index in range(chunk_count) if index not in completed]
    with tqdm(
        total=expected_size,
        initial=sum(
            min(chunk_size, expected_size - index * chunk_size)
            for index in completed
        ),
        unit="B",
        unit_scale=True,
        desc=destination.name,
    ) as progress:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fetch, index): index for index in pending}
            for future in concurrent.futures.as_completed(futures):
                index, length = future.result()
                completed.add(index)
                progress.update(length)
                atomic_json(
                    state_path,
                    {
                        "size": expected_size,
                        "chunk_size": chunk_size,
                        "completed": sorted(completed),
                    },
                )
    temporary.replace(destination)
    state_path.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def safe_member_path(name: str) -> Path:
    normalized = PurePosixPath(name.replace("\\", "/"))
    if normalized.is_absolute() or ".." in normalized.parts:
        raise ValueError(f"Unsafe tar member: {name}")
    return Path(*normalized.parts)


def is_neutral_member(name: str) -> bool:
    return "neutral" in {part.lower() for part in PurePosixPath(name).parts}


def extract_neutral(archive: Path, actor_root: Path) -> dict[str, int]:
    files = 0
    bytes_written = 0
    with tarfile.open(archive, mode="r:") as source:
        selected = [
            member
            for member in source
            if member.isfile() and is_neutral_member(member.name)
        ]
        if not selected:
            raise RuntimeError(f"No neutral files found in {archive}")
        for member in tqdm(selected, desc=f"extract {archive.name}", unit="file"):
            relative = safe_member_path(member.name)
            destination = actor_root / relative
            if destination.exists() and destination.stat().st_size == member.size:
                files += 1
                bytes_written += member.size
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".part")
            member_stream = source.extractfile(member)
            if member_stream is None:
                raise IOError(f"Unable to read {member.name} from {archive}")
            with member_stream, temporary.open("wb") as sink:
                shutil.copyfileobj(member_stream, sink, length=8 * 1024 * 1024)
            if temporary.stat().st_size != member.size:
                raise IOError(f"Extracted size mismatch for {member.name}")
            temporary.replace(destination)
            files += 1
            bytes_written += member.size
    return {"files": files, "bytes": bytes_written}


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    staging = root / ".staging" / "archives"
    state_root = root / ".state"
    data_root = root / "MEAD"
    hf_home = Path(args.hf_home) if args.hf_home else root / ".hf_home"
    for directory in (root, staging, state_root, data_root):
        directory.mkdir(parents=True, exist_ok=True)
    download_small_file(OFFICIAL_TERMS_URL, root / "Terms_of_Use_MEAD.pdf")

    official = official_catalog(root / "official_archive_catalog.json")
    full_catalog = attach_sources(official, hf_catalog())
    download_catalog_path = root / "download_catalog.json"
    if not download_catalog_path.exists():
        atomic_json(download_catalog_path, full_catalog)
    source_metadata = {
        "dataset": "MEAD Part0 complete neutral subset",
        "actors": sorted({row["actor"] for row in full_catalog}),
        "official_project": OFFICIAL_PROJECT_URL,
        "official_repository": OFFICIAL_REPOSITORY_URL,
        "official_drive_folder_id": OFFICIAL_FOLDER_ID,
        "primary_mirror": f"https://huggingface.co/datasets/{HF_REPO}",
        "selection": "All tar members with a path component equal to neutral",
        "license_note": "The official MEAD Terms of Use govern this dataset.",
    }
    source_path = root / "source.json"
    if not source_path.exists():
        atomic_json(source_path, source_metadata)
    catalog = full_catalog
    if args.actor:
        requested = {actor.upper() for actor in args.actor}
        catalog = [row for row in catalog if row["actor"].upper() in requested]
    catalog.sort(
        key=lambda row: (
            row["source"] != "huggingface",
            row["actor"],
            row["path"],
        )
    )

    print(
        f"archives={len(catalog)} actors={len(source_metadata['actors'])} "
        f"source_bytes={sum(int(row['size']) for row in catalog)}",
        flush=True,
    )
    for index, item in enumerate(catalog, start=1):
        actor = item["actor"]
        archive_name = PurePosixPath(item["path"]).name
        unique_name = f"{actor}__{archive_name}"
        archive = staging / unique_name
        marker = state_root / f"{unique_name}.done.json"
        if marker.exists():
            print(f"[{index}/{len(catalog)}] done {item['path']}", flush=True)
            continue
        print(
            f"[{index}/{len(catalog)}] {item['path']} source={item['source']} "
            f"size={int(item['size']) / 1e9:.3f}GB",
            flush=True,
        )
        if item["source"] == "huggingface":
            if args.hf_backend == "xet":
                hf_download(
                    args.hf_cli,
                    hf_home,
                    item["mirror_path"],
                    archive,
                    int(item["size"]),
                )
            else:
                url = hf_download_url(item["mirror_path"])
                aria2_download(
                    args.aria2c,
                    url,
                    archive,
                    int(item["size"]),
                    args.connections,
                )
            expected_hash = item.get("sha256", "")
            actual_hash = sha256(archive)
            if expected_hash and actual_hash != expected_hash:
                raise IOError(
                    f"SHA-256 mismatch for {item['path']}: "
                    f"{actual_hash} != {expected_hash}"
                )
        else:
            drive_range_download(
                item,
                archive,
                args.drive_workers,
                args.drive_chunk_mib * 1024 * 1024,
            )
            actual_hash = sha256(archive)

        extracted = extract_neutral(archive, data_root / actor)
        atomic_json(
            marker,
            {
                "official_path": item["path"],
                "source": item["source"],
                "archive_size": item["size"],
                "archive_sha256": actual_hash,
                "neutral_files": extracted["files"],
                "neutral_bytes": extracted["bytes"],
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
        if not args.keep_archives:
            archive.unlink()
            archive.with_suffix(archive.suffix + ".aria2").unlink(missing_ok=True)

    markers = list(state_root.glob("*.done.json"))
    print(
        f"download_complete archives={len(markers)} output={data_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
