from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


FIXED_TRAIN = (
    "AdamKinzinger0_0",
    "AdamSchiff_0",
    "AlexandriaOcasioCortez_0",
    "AndyKim_0",
    "BarackObama_0",
)
FIXED_VAL = (
    "AnnMarieBuerkle_0",
    "DanKildee1_0",
    "JohnKasich3_0",
    "MarkWarner_0",
    "MittRomney_0",
)
TRAIN_QUOTAS = {"RD": 17, "WDA": 17, "WRA": 16}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select a deterministic category-balanced HDTF 50-identity split."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl"),
    )
    parser.add_argument(
        "--qa-csv",
        type=Path,
        default=Path(
            r"D:\LipSyncAnim_HDTF\metadata\full_mediapipe_wav2vec_qa.csv"
        ),
    )
    parser.add_argument("--min-frames", type=int, default=300)
    parser.add_argument("--seed", type=int, default=325)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(r"0325\runs\lower_face_50_identity\split.json"),
    )
    return parser.parse_args()


def stable_order(seed: int, identity: str) -> str:
    return hashlib.sha256(f"{seed}:{identity}".encode("utf-8")).hexdigest()


def main() -> None:
    args = parse_args()
    manifest = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with args.qa_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        qa = {
            row["clip_id"]: row
            for row in csv.DictReader(handle)
            if row.get("clip_id")
        }
    by_clip = {row["clip_id"]: row for row in manifest}
    eligible = []
    for row in manifest:
        report = qa.get(row["clip_id"])
        if report is None or report.get("qa_pass") != "True":
            continue
        if int(report["frame_count"]) < args.min_frames:
            continue
        eligible.append((row, report))

    fixed_train_rows = [by_clip[clip] for clip in FIXED_TRAIN]
    fixed_val_rows = [by_clip[clip] for clip in FIXED_VAL]
    fixed_train_identities = {row["identity"] for row in fixed_train_rows}
    val_identities = {row["identity"] for row in fixed_val_rows}
    if fixed_train_identities & val_identities:
        raise ValueError("Fixed train and validation identities overlap")

    candidates: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for row, report in eligible:
        if row["identity"] in fixed_train_identities | val_identities:
            continue
        candidates[row["identity"]].append((row, report))

    best_by_identity = {}
    for identity, values in candidates.items():
        best_by_identity[identity] = min(
            values,
            key=lambda value: (
                -float(value[1]["detection_ratio"]),
                int(value[1]["max_missing_run"]),
                int(value[1]["warning_count"]),
                -int(value[1]["frame_count"]),
                value[0]["clip_id"],
            ),
        )[0]

    train_rows = list(fixed_train_rows)
    current = Counter(row["category"] for row in train_rows)
    for category, quota in TRAIN_QUOTAS.items():
        needed = quota - current[category]
        pool = [
            row
            for identity, row in best_by_identity.items()
            if row["category"] == category
        ]
        pool.sort(key=lambda row: stable_order(args.seed, row["identity"]))
        if len(pool) < needed:
            raise RuntimeError(f"Only {len(pool)} candidates for {category}, need {needed}")
        train_rows.extend(pool[:needed])

    train_identities = [row["identity"] for row in train_rows]
    if len(train_rows) != 50 or len(set(train_identities)) != 50:
        raise RuntimeError("Training split is not exactly 50 unique identities")
    if set(train_identities) & val_identities:
        raise RuntimeError("Training and validation identities overlap")

    output = {
        "stage": "hdtf_lower_face_50_identity_split_v1",
        "seed": args.seed,
        "min_frames": args.min_frames,
        "train_count": len(train_rows),
        "validation_count": len(fixed_val_rows),
        "train_category_counts": dict(Counter(row["category"] for row in train_rows)),
        "validation_category_counts": dict(
            Counter(row["category"] for row in fixed_val_rows)
        ),
        "train_clips": [row["clip_id"] for row in train_rows],
        "validation_clips": [row["clip_id"] for row in fixed_val_rows],
        "train_identities": train_identities,
        "validation_identities": [row["identity"] for row in fixed_val_rows],
        "train_records": train_rows,
        "validation_records": fixed_val_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
