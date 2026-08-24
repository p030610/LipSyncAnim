from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
for path in (SRC_ROOT, Path(__file__).parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lower_face_generator_v2 import (  # noqa: E402
    COORDINATE_CONTRACT_VERSION,
    CachedTextureDatasetV4,
    DomainIdentityBalancedStructureSamplerV4,
    LowerFaceAuthorityV4H,
    LowerFaceAuthorityV4HConfig,
    LowerFaceGeometryProbeV2,
)
from lower_face_generator_v2.causal_controls import (  # noqa: E402
    articulation_observables,
    intervene_geometry,
)
from render_lower_face_v4_r5_alignment import load_detail_model, load_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R7B jaw/teeth causal-authority repair.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--base-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_adversarial_v4g_epoch1_selected/checkpoint_best.pth")
    parser.add_argument("--probe-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_authority_v4h_pilot")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--samples-per-epoch", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=20)
    parser.add_argument("--residual-scale", type=float, default=0.10)
    parser.add_argument("--teeth-residual-scale", type=float, default=0.16)
    parser.add_argument("--learning-rate", type=float, default=7e-5)
    parser.add_argument("--authority-weight", type=float, default=0.50)
    parser.add_argument("--teeth-authority-multiplier", type=float, default=2.0)
    parser.add_argument("--response-match-weight", type=float, default=0.5)
    parser.add_argument("--leakage-weight", type=float, default=0.10)
    parser.add_argument("--preservation-weight", type=float, default=0.50)
    parser.add_argument("--val-samples-per-domain", type=int, default=4)
    parser.add_argument("--seed", type=int, default=741)
    return parser.parse_args()


def load_probe(path: Path, device: torch.device) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False).to(device)


def move(raw: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in raw.items()
    }


def inputs(batch: dict, geometry81=None, target_points_px=None) -> dict:
    return {
        "source_rgb": batch["source_rgb"],
        "source_masked": batch["source_masked"],
        "references_rgb": batch["references_rgb"],
        "target_points_px": batch["target_points_px"] if target_points_px is None else target_points_px,
        "reference_points_px": batch["reference_points_px"],
        "geometry81": batch["geometry81"] if geometry81 is None else geometry81,
    }


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum() / (mask.sum() * value.shape[1]).clamp_min(1.0)


def counterfactual_pair(batch: dict, control: str) -> tuple[dict, dict]:
    low_geometry, low_points = intervene_geometry(
        batch["geometry81"], batch["target_points_px"], control, -1.0
    )
    high_geometry, high_points = intervene_geometry(
        batch["geometry81"], batch["target_points_px"], control, 1.0
    )
    if control == "teeth":
        low_geometry[..., 80] = 0.0
        high_geometry[..., 80] = 1.0
    return (
        inputs(batch, low_geometry, low_points),
        inputs(batch, high_geometry, high_points),
    )


def authority_loss(
    probe: LowerFaceGeometryProbeV2,
    low_prediction: dict,
    high_prediction: dict,
    low_inputs: dict,
    high_inputs: dict,
    control: str,
    response_match_weight: float,
    leakage_weight: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    scale = low_prediction["output"].new_tensor([319.0, 255.0])
    low_probe = probe(low_prediction["output"])
    high_probe = probe(high_prediction["output"])
    low_points = low_probe["points_normalized"].float() * scale
    high_points = high_probe["points_normalized"].float() * scale
    target_low = articulation_observables(
        low_inputs["target_points_px"], low_inputs["geometry81"][..., 80:81]
    )
    target_high = articulation_observables(
        high_inputs["target_points_px"], high_inputs["geometry81"][..., 80:81]
    )
    observed_low = articulation_observables(low_points, low_probe["teeth_score"].float())
    observed_high = articulation_observables(high_points, high_probe["teeth_score"].float())
    observable = "jaw_center_y" if control == "jaw_open" else "teeth_score"
    requested = (target_high[observable] - target_low[observable]).clamp_min(1e-4)
    observed = observed_high[observable] - observed_low[observable]
    gain = observed / requested
    desired_gain = 0.50 if control == "jaw_open" else 0.65
    minimum_gain = 0.15 if control == "jaw_open" else 0.20
    direction = F.relu(minimum_gain - gain).mean()
    response = F.smooth_l1_loss(gain, torch.full_like(gain, desired_gain))
    if control == "jaw_open":
        leakage = (observed_high["teeth_score"] - observed_low["teeth_score"]).abs().mean()
    else:
        leakage = (high_points - low_points).norm(dim=-1).mean() / 8.0
    total = direction + response_match_weight * response + leakage_weight * leakage
    return total, {
        "authority": total.detach(),
        "direction": direction.detach(),
        "response": response.detach(),
        "leakage": leakage.detach(),
        "gain": gain.mean().detach(),
        "observed_span": observed.mean().detach(),
        "requested_span": requested.mean().detach(),
    }


def validation_indices(dataset: CachedTextureDatasetV4, count: int) -> list[int]:
    selected: list[int] = []
    for domain in ("hdtf", "voxceleb2"):
        values = [
            index for index, (clip_index, _, _) in enumerate(dataset.records)
            if str(dataset.rows[clip_index]["domain"]) == domain
        ]
        if values:
            positions = np.linspace(0, len(values) - 1, min(count, len(values))).round().astype(int)
            selected.extend(values[position] for position in positions)
    return selected


@torch.no_grad()
def evaluate(model, probe, dataset, indices, device) -> dict:
    model.eval()
    values = defaultdict(lambda: defaultdict(list))
    scale = torch.tensor([319.0, 255.0], device=device)
    for index in tqdm(indices, desc="r7b_val", leave=False):
        sample = dataset[index]
        batch = move({
            key: value[None] if torch.is_tensor(value) else [value]
            for key, value in sample.items()
        }, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            normal = model(**inputs(batch))
        domain = str(sample["domain"])
        edit = batch["edit_mask"]
        candidate_mse = masked_mean((normal["output"] - batch["target_rgb"]).square(), edit)
        base_mse = masked_mean((normal["base_output"] - batch["target_rgb"]).square(), edit)
        values[domain]["candidate_mse"].append(float(candidate_mse))
        values[domain]["base_mse"].append(float(base_mse))
        for control in ("jaw_open", "teeth"):
            low_inputs, high_inputs = counterfactual_pair(batch, control)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                low = model(**low_inputs)
                high = model(**high_inputs)
                low_probe = probe(low["output"])
                high_probe = probe(high["output"])
            low_points = low_probe["points_normalized"].float() * scale
            high_points = high_probe["points_normalized"].float() * scale
            low_observed = articulation_observables(low_points, low_probe["teeth_score"].float())
            high_observed = articulation_observables(high_points, high_probe["teeth_score"].float())
            low_target = articulation_observables(
                low_inputs["target_points_px"], low_inputs["geometry81"][..., 80:81]
            )
            high_target = articulation_observables(
                high_inputs["target_points_px"], high_inputs["geometry81"][..., 80:81]
            )
            observable = "jaw_center_y" if control == "jaw_open" else "teeth_score"
            observed = high_observed[observable] - low_observed[observable]
            requested = (high_target[observable] - low_target[observable]).clamp_min(1e-4)
            values[domain][f"{control}_gain"].append(float((observed / requested).mean()))
            values[domain][f"{control}_positive"].append(float((observed > 0).float().mean()))
    domains = {}
    for domain, metrics in values.items():
        row = {name: float(np.mean(value)) for name, value in metrics.items()}
        row["candidate_psnr"] = -10 * math.log10(max(row.pop("candidate_mse"), 1e-12))
        row["base_psnr"] = -10 * math.log10(max(row.pop("base_mse"), 1e-12))
        domains[domain] = row
    gate = {
        "psnr_regression_below_0_2db": all(
            row["candidate_psnr"] >= row["base_psnr"] - 0.2 for row in domains.values()
        ),
        "jaw_positive_both_domains": all(
            row["jaw_open_gain"] >= 0.10 and row["jaw_open_positive"] >= 0.75
            for row in domains.values()
        ),
        "teeth_positive_both_domains": all(
            row["teeth_gain"] >= 0.08 and row["teeth_positive"] >= 0.75
            for row in domains.values()
        ),
    }
    return {"domains": domains, "gate": {**gate, "passed": all(gate.values())}}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R7B training requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    texture = load_model(args.texture_checkpoint, device)
    base_model = load_detail_model(args.base_checkpoint, texture, device)
    config = LowerFaceAuthorityV4HConfig(
        args.base_channels, args.residual_scale, args.teeth_residual_scale
    )
    model = LowerFaceAuthorityV4H(base_model, config).to(device, memory_format=torch.channels_last)
    probe = load_probe(args.probe_checkpoint, device)
    train_dataset = CachedTextureDatasetV4(args.index, args.split, "train", args.cache, seed=args.seed)
    val_dataset = CachedTextureDatasetV4(args.index, args.split, "val", args.cache, seed=args.seed + 1)
    sampler = DomainIdentityBalancedStructureSamplerV4(
        train_dataset, args.samples_per_epoch, args.seed
    )
    loader = DataLoader(
        train_dataset, sampler=sampler, batch_size=args.batch_size, drop_last=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_indices = validation_indices(val_dataset, args.val_samples_per_domain)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=args.learning_rate, weight_decay=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    history, best_score, global_step = [], -float("inf"), 0
    print(
        f"device=cuda stage=R7B trainable={sum(p.numel() for p in parameters):,} "
        f"samples={args.samples_per_epoch:,} counterfactuals=jaw+teeth_alternating",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        running = defaultdict(float)
        progress = tqdm(loader, desc=f"r7b_train {epoch:02d}/{args.epochs}")
        for step, raw in enumerate(progress, 1):
            global_step += 1
            batch = move(raw, device)
            control = "jaw_open" if global_step % 2 else "teeth"
            low_inputs, high_inputs = counterfactual_pair(batch, control)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(**inputs(batch))
                low_prediction = model(**low_inputs)
                high_prediction = model(**high_inputs)
                reconstruction = masked_mean(
                    torch.sqrt((prediction["output"] - batch["target_rgb"]).square() + 1e-6),
                    batch["edit_mask"],
                )
                preservation = masked_mean(
                    (prediction["output"] - prediction["base_output"]).abs(),
                    batch["edit_mask"],
                )
                causal, causal_metrics = authority_loss(
                    probe, low_prediction, high_prediction, low_inputs, high_inputs,
                    control, args.response_match_weight, args.leakage_weight,
                )
                control_multiplier = args.teeth_authority_multiplier if control == "teeth" else 1.0
                loss = (
                    reconstruction
                    + args.preservation_weight * preservation
                    + args.authority_weight * control_multiplier * causal
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            scaler.step(optimizer)
            scaler.update()
            for name, value in {
                "loss": loss, "reconstruction": reconstruction, "preservation": preservation,
                **causal_metrics,
            }.items():
                running[f"{control}_{name}" if name in causal_metrics else name] += float(value.detach())
            progress.set_postfix(loss=f"{running['loss']/step:.4f}", control=control)

        report = evaluate(model, probe, val_dataset, val_indices, device)
        report["epoch"] = epoch
        report["train"] = {name: value / max(len(loader), 1) for name, value in running.items()}
        history.append(report)
        score = float(np.mean([
            row["candidate_psnr"] + 2.0 * row["jaw_open_gain"] + 2.0 * row["teeth_gain"]
            for row in report["domains"].values()
        ]))
        state = {
            "architecture": model.architecture_version,
            "coordinate_contract_version": COORDINATE_CONTRACT_VERSION,
            "authority_config": vars(config),
            "config": vars(args),
            "base_checkpoint": str(args.base_checkpoint),
            "epoch": epoch,
            "global_step": global_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "metrics": report,
            "best_score": max(best_score, score),
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        torch.save(state, args.output_dir / f"checkpoint_epoch_{epoch:03d}.pth")
        if report["gate"]["passed"] and score > best_score:
            best_score = score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(
            json.dumps(history, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)

    summary = {
        "stage": "lower_face_authority_v4h_r7b",
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "best_checkpoint": str(args.output_dir / "checkpoint_best.pth")
        if (args.output_dir / "checkpoint_best.pth").is_file() else None,
        "last_metrics": history[-1],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
