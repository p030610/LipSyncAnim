from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lower_face_generator_v2.catalog_lnet_v1 import load_clip_catalog  # noqa: E402
from lower_face_generator_v2.checkpoint_lnet_v1 import file_sha256  # noqa: E402
from lower_face_generator_v2.geometry_probe import LowerFaceGeometryProbeV2  # noqa: E402
from lower_face_generator_v2.geometry_probe_checkpoint import (  # noqa: E402
    load_geometry_probe_checkpoint,
    save_geometry_probe_checkpoint,
)
from lower_face_generator_v2.geometry_probe_data import (  # noqa: E402
    GeometryProbeV5Dataset,
    IdentityBalancedTrainSampler,
    fixed_validation_indices,
)
from lower_face_generator_v2.geometry_probe_qualification import qualify_geometry_probe  # noqa: E402
from lower_face_generator_v2.geometry_probe_training import (  # noqa: E402
    canonical_sha256,
    cohort_sha256,
    evaluate_geometry_probe,
    train_geometry_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and qualify the safe production lower-face geometry probe.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--samples-per-epoch", type=int, default=60000)
    parser.add_argument("--val-samples-per-domain", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def _loader(dataset, *, batch_size: int, workers: int, sampler=None) -> DataLoader:
    options = {"batch_size": batch_size, "num_workers": workers, "pin_memory": torch.cuda.is_available()}
    if workers > 0:
        options.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, sampler=sampler, shuffle=False, drop_last=False, **options)


def _code_sha256() -> str:
    paths = (
        Path(__file__), SRC_ROOT / "lower_face_generator_v2/geometry_probe.py",
        SRC_ROOT / "lower_face_generator_v2/geometry_probe_checkpoint.py",
        SRC_ROOT / "lower_face_generator_v2/geometry_probe_data.py",
        SRC_ROOT / "lower_face_generator_v2/geometry_probe_qualification.py",
        SRC_ROOT / "lower_face_generator_v2/geometry_probe_training.py",
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_json(path: Path, payload) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_clip_catalog(args.manifest, args.catalog)
    train_dataset = GeometryProbeV5Dataset(args.manifest, catalog, "train")
    val_dataset = GeometryProbeV5Dataset(args.manifest, catalog, "val")
    val_indices = fixed_validation_indices(val_dataset, args.val_samples_per_domain, args.seed)
    val_ids = [val_dataset.sample_id(index) for index in val_indices]
    cohort_hash = cohort_sha256(val_ids)
    config_payload = {
        "architecture_id": LowerFaceGeometryProbeV2.architecture_version,
        "base_channels": args.base_channels, "batch_size": args.batch_size, "epochs": args.epochs,
        "learning_rate": args.learning_rate, "samples_per_epoch": args.samples_per_epoch,
        "seed": args.seed, "val_samples_per_domain": args.val_samples_per_domain,
    }
    config_hash = canonical_sha256(config_payload)
    provenance = {
        "manifest_path": str(args.manifest.resolve()), "manifest_sha256": file_sha256(args.manifest),
        "catalog_path": str(args.catalog.resolve()), "catalog_file_sha256": file_sha256(args.catalog),
        "catalog_sha256": catalog.catalog_sha256, "cohort_sha256": cohort_hash,
        "config_sha256": config_hash, "code_sha256": _code_sha256(),
        "train_clips": len(train_dataset.clips), "train_frames": len(train_dataset),
        "val_clips": len(val_dataset.clips), "val_frames_selected": len(val_indices),
        "opened_data_splits": ["train", "val"], "test_data_opened": False,
    }
    _write_json(args.output_dir / "config.json", {"config": config_payload, "provenance": provenance})
    _write_json(args.output_dir / "fixed_val_cohort.json", {"sha256": cohort_hash, "sample_ids": val_ids})
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    model = LowerFaceGeometryProbeV2(args.base_channels).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.99), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sampler = IdentityBalancedTrainSampler(train_dataset, args.samples_per_epoch, args.seed)
    train_loader = _loader(train_dataset, batch_size=args.batch_size, workers=args.num_workers, sampler=sampler)
    val_loader = _loader(Subset(val_dataset, val_indices), batch_size=args.batch_size, workers=args.num_workers)
    best_point_error = float("inf")
    best_saved = None
    history: list[dict] = []
    started = time.perf_counter()
    print(json.dumps({"event": "geometry_probe.start", "device": str(device), **provenance}), flush=True)
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        train_metrics = train_geometry_epoch(model, train_loader, optimizer, scaler, device, amp)
        validation = evaluate_geometry_probe(model, val_loader, device, amp)
        qualification = qualify_geometry_probe(validation)
        point_error = sum(metric.mean_point_error_px for metric in validation) / len(validation)
        history.append({
            "epoch": epoch,
            "train": {"total_loss": train_metrics.total_loss, "point_loss": train_metrics.point_loss,
                      "teeth_loss": train_metrics.teeth_loss, "optimizer_steps": train_metrics.optimizer_steps},
            "validation": qualification.as_dict(),
        })
        _write_json(args.output_dir / "history.json", history)
        _write_json(args.output_dir / "evaluation.json", {
            **qualification.as_dict(), "epoch": epoch, "cohort_sha256": cohort_hash, "test_data_opened": False,
        })
        print(json.dumps({"event": "geometry_probe.validation", "epoch": epoch, **qualification.as_dict()}), flush=True)
        if qualification.qualified and point_error < best_point_error:
            best_point_error = point_error
            best_saved = save_geometry_probe_checkpoint(
                args.output_dir / "lower_face_geometry_probe_v2.pth", model=model, epoch=epoch, metrics=validation,
                manifest_sha256=provenance["manifest_sha256"], catalog_sha256=provenance["catalog_file_sha256"],
                cohort_sha256=cohort_hash, config_sha256=config_hash, code_sha256=provenance["code_sha256"],
            )
    elapsed = time.perf_counter() - started
    if best_saved is None:
        _write_json(args.output_dir / "FAILED_QUALIFICATION.json", {
            "qualified": False, "elapsed_seconds": elapsed, "last_validation": history[-1]["validation"],
        })
        print(json.dumps({"event": "geometry_probe.failed_qualification", "elapsed_seconds": elapsed}), flush=True)
        return 2
    verified = load_geometry_probe_checkpoint(
        best_saved.checkpoint, expected_sha256=best_saved.checkpoint_sha256,
        expected_architecture_id=LowerFaceGeometryProbeV2.architecture_version,
        expected_manifest_sha256=provenance["manifest_sha256"],
        expected_catalog_sha256=provenance["catalog_file_sha256"],
        expected_cohort_sha256=cohort_hash,
        expected_config_sha256=config_hash,
        expected_code_sha256=provenance["code_sha256"],
    )
    _write_json(args.output_dir / "qualification.json", {
        "qualified": True, "checkpoint": str(best_saved.checkpoint),
        "checkpoint_sha256": best_saved.checkpoint_sha256, "sidecar": str(best_saved.sidecar),
        "strict_loader_verified": verified.architecture_version == LowerFaceGeometryProbeV2.architecture_version,
        "elapsed_seconds": elapsed, "throughput_samples_per_second": args.epochs * args.samples_per_epoch / elapsed,
        "device": str(device), "provenance": provenance,
    })
    print(json.dumps({"event": "geometry_probe.qualified", "elapsed_seconds": elapsed}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
