from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the isolated 50-identity lower-face dataset.")
    parser.add_argument("--split", type=Path, default=Path(r"0325\runs\lower_face_50_identity\split.json"))
    parser.add_argument("--contract-summary", type=Path, default=Path(r"0325\runs\lower_face_50_identity\lower_face_contract_summary.json"))
    parser.add_argument("--prosody-summary", type=Path, default=Path(r"0325\runs\lower_face_50_identity\prosody_summary.json"))
    parser.add_argument("--motion-summary", type=Path, default=Path(r"0325\runs\lower_face_motion_probe_v11_50\summary.json"))
    parser.add_argument("--lower-face-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v11_50"))
    parser.add_argument("--prosody-root", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\prosody50_v11_50"))
    parser.add_argument("--out", type=Path, default=Path(r"0325\runs\lower_face_50_identity\data_qa.json"))
    return parser.parse_args()


def finite_file(path: Path, expected_frames: int) -> bool:
    values = np.load(path)
    return len(values) >= expected_frames and bool(np.isfinite(values).all())


def main() -> None:
    args = parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    contract = json.loads(args.contract_summary.read_text(encoding="utf-8"))
    prosody = json.loads(args.prosody_summary.read_text(encoding="utf-8"))
    motion = json.loads(args.motion_summary.read_text(encoding="utf-8"))
    train = list(split["train_clips"])
    validation = list(split["validation_clips"])
    clips = train + validation
    reports = []
    for clip in clips:
        root = args.lower_face_root / clip
        state_path = root / "lower_face_motion_state_v1.npz"
        state = np.load(state_path)
        state_lengths = {
            key: int(len(state[key]))
            for key in (
                "lip_geometry81",
                "articulation_anchor_delta3",
                "chin_delta3",
                "jaw_opening_delta",
                "regional_pca_coefficients",
            )
        }
        reports.append(
            {
                "clip_id": clip,
                "complete": (root / "_COMPLETE.json").exists(),
                "state_lengths": state_lengths,
                "state_finite": all(
                    bool(np.isfinite(state[key]).all()) for key in state_lengths
                ),
                "prosody_valid": finite_file(
                    args.prosody_root / f"{clip}_prosody.npy", 599
                ),
            }
        )
    gate = {
        "exactly_50_unique_train_identities": len(train) == 50
        and len(set(split["train_identities"])) == 50,
        "identity_disjoint": not (
            set(split["train_identities"]) & set(split["validation_identities"])
        ),
        "balanced_train_categories": split["train_category_counts"]
        == {"RD": 17, "WDA": 17, "WRA": 16},
        "all_contracts_complete": all(row["complete"] for row in reports),
        "all_states_300_frames": all(
            set(row["state_lengths"].values()) == {300} for row in reports
        ),
        "all_states_finite": all(row["state_finite"] for row in reports),
        "all_prosody_valid": all(row["prosody_valid"] for row in reports),
        "projection_contract_passed": bool(
            contract["gate"]["mean_reprojection_below_0_5px"]
            and contract["gate"]["full_landmark_crop_coverage"]
        ),
        "prosody_contract_passed": bool(
            prosody["all_cover_requested_video_frames"]
        ),
        "pca_contract_passed": bool(
            motion["gate"]["pca_beats_zero_all_clips"]
            and motion["gate"]["pca_beats_geometry81_all_clips"]
            and motion["pca_explained_variance"] >= 0.99
        ),
    }
    output = {
        "stage": "lower_face_50_identity_data_qa_v1",
        "train_clips": len(train),
        "validation_clips": len(validation),
        "train_frames": int(motion["train_frames"]),
        "validation_frames": int(motion["validation_frames"]),
        "pca_explained_variance": float(motion["pca_explained_variance"]),
        "gate": gate,
        "all_passed": all(gate.values()),
        "clips": reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    if not output["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
