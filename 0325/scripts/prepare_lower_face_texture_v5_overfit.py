from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a same-clip train/validation manifest for the V5.4 overfit gate."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"C:\LipSyncAnim_LowerFace_V5_Train\manifest_v5.jsonl"),
    )
    parser.add_argument("--clip-id", default="DeanHeller_0")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("0325/runs/lower_face_texture_v5_overfit_deanheller/manifest.jsonl"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matches = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("clip_id") == args.clip_id:
            matches.append(row)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one row for clip {args.clip_id!r}, found {len(matches)}"
        )
    source = matches[0]
    if source.get("source_pairing_v5") != "same_frame_reconstruction":
        raise ValueError("V5.4 requires same_frame_reconstruction supervision")
    rows = []
    for split in ("train", "val"):
        row = dict(source)
        row["split"] = split
        row["v5_overfit_role"] = "same_clip_memorization_gate"
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "clip_id": source["clip_id"],
                "identity": source["identity"],
                "domain": source["domain"],
                "frames": int(source["frame_count"]),
                "pairing": source["source_pairing_v5"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
