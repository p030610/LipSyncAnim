# /// script
# requires-python = ">=3.10"
# dependencies = ["pydantic"]
# ///
# How to run: uv run 0325/scripts/build_lower_face_lnet_v1_index.py --help

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "0325" / "src"))

from lower_face_generator_v2.catalog_lnet_v1 import CatalogBuildConfig, build_clip_catalog  # noqa: E402
from lower_face_generator_v2.sampler_lnet_v1 import (  # noqa: E402
    BalancedCatalogSampler,
    SamplerConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and audit the immutable L-Net V1 clip catalog."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-stride-seconds", type=float, required=True)
    parser.add_argument("--reference-temporal-radius", type=int, default=8)
    parser.add_argument("--seed", type=int, default=523)
    parser.add_argument("--audit-samples", type=int, default=4096)
    parser.add_argument("--audit-report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    catalog = build_clip_catalog(CatalogBuildConfig(
        manifest=args.manifest,
        output=args.output,
        feature_stride_seconds=args.feature_stride_seconds,
        reference_temporal_radius=args.reference_temporal_radius,
    ))
    split_counts = Counter(row.split for row in catalog.clips)
    identity_splits: dict[str, set[str]] = {}
    for row in catalog.clips:
        identity_splits.setdefault(row.identity, set()).add(row.split)
    leakage = sorted(identity for identity, splits in identity_splits.items() if len(splits) > 1)
    frame_sampler = BalancedCatalogSampler(
        catalog,
        SamplerConfig(
            split="train", seed=args.seed, stage="M3", epoch=0,
            sample_count=args.audit_samples,
        ),
    )
    direct = [frame_sampler.token_at(offset) for offset in range(len(frame_sampler))]
    worker_two = sorted(
        (
            (offset, frame_sampler.token_at(offset).sample_id)
            for worker in range(2)
            for offset in range(worker, len(frame_sampler), 2)
        ),
        key=lambda item: item[0],
    )
    temporal_sampler = BalancedCatalogSampler(
        catalog,
        SamplerConfig(
            split="train", seed=args.seed, stage="M4", epoch=0,
            sample_count=min(args.audit_samples, 1024),
        ),
    )
    temporal = [temporal_sampler.token_at(offset) for offset in range(len(temporal_sampler))]
    domain_counts = Counter(token.domain for token in direct)
    domain_delta = max(domain_counts.values()) - min(domain_counts.values())
    balanced = len(domain_counts) == 2 and domain_delta <= args.audit_samples // 10
    external_ids = {row.clip_id for row in catalog.clips if row.split != "train"}
    replay = [token.sample_id for token in direct] == [sample_id for _, sample_id in worker_two]
    window_interior = any(
        token.sequence_start not in {0, next(row.frame_count - 16 for row in catalog.clips if row.clip_id == token.clip_id)}
        for token in temporal
    )
    limited_audio_rows = [
        row for row in catalog.clips if row.audio_center_valid_frames != row.valid_frames
    ]
    result = {
        "version": catalog.version,
        "index": str(args.output.resolve()),
        "catalog_sha256": catalog.catalog_sha256,
        "clip_count": len(catalog.clips),
        "frame_count": sum(row.frame_count for row in catalog.clips),
        "splits": {name: split_counts[name] for name in ("train", "val", "test")},
        "domains": sorted({row.domain for row in catalog.clips}),
        "identity_leakage_count": len(leakage),
        "audio_capability": {
            "version": catalog.audio_capability_version,
            "formula": catalog.audio_capability_formula,
            "implementation_sha256": catalog.audio_capability_implementation_sha256,
            "dependency_sha256": catalog.audio_capability_dependency_sha256,
            "limited_clip_count": len(limited_audio_rows),
            "limited_rows": [
                {
                    "clip_id": row.clip_id,
                    "visual": row.valid_frames.model_dump(mode="json"),
                    "center": row.audio_center_valid_frames.model_dump(mode="json"),
                    "authority_window": row.audio_authority_window_valid_frames.model_dump(mode="json"),
                    "authority_sequence16_starts": [
                        item.model_dump(mode="json")
                        for item in row.audio_authority_sequence16_starts
                    ],
                    "audio_shape": list(row.audio_features.shape),
                    "audio_sha256": row.audio_features.sha256,
                    "audio_stat_sha256": row.audio_features.stat_sha256,
                }
                for row in limited_audio_rows
            ],
        },
        "sampler": {
            "samples": len(direct),
            "domain_counts": dict(sorted(domain_counts.items())),
            "balanced_fixture_pass": balanced,
            "worker_count_0_vs_2_match": replay,
            "task_coverage": sorted({token.task for token in direct}),
            "sequence_window_interior": window_interior,
            "train_excludes_val_test": all(token.clip_id not in external_ids for token in direct),
            "first_sample_ids": [token.sample_id for token in direct[:8]],
        },
    }
    if args.audit_report is not None:
        args.audit_report.parent.mkdir(parents=True, exist_ok=True)
        args.audit_report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(result, sort_keys=True)
    )
    return 0 if not leakage and balanced and replay and window_interior else 1


if __name__ == "__main__":
    raise SystemExit(main())
