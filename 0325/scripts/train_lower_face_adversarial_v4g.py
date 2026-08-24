from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

from lower_face_generator_v2 import (  # noqa: E402
    COORDINATE_CONTRACT_VERSION,
    CachedTextureDatasetV4,
    DomainIdentityBalancedStructureSamplerV4,
    GeometryConditionedPatchDiscriminatorV4G,
    LowerFaceIdentityDetailV4E,
    LowerFaceIdentityDetailV4EConfig,
    LowerFaceJointDetailV4F,
    LowerFaceJointDetailV4FConfig,
    deterministic_structure_validation_indices_v4,
    build_geometry_conditioned_discriminator_input,
    lower_face_identity_detail_v4e_loss,
    masked_feature_matching_loss,
    masked_patch_generator_loss,
    masked_patch_hinge_discriminator_loss,
)
from train_lower_face_identity_detail_v4e import (  # noqa: E402
    evaluate,
    inputs,
    load_probe,
    load_texture,
    masked_mean,
    move,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R6C geometry-conditioned lower-face adversarial pilot.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--r6a-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_identity_detail_v4e_pilot/checkpoint_best.pth")
    parser.add_argument("--r6b-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_joint_detail_v4f_pilot/checkpoint_best.pth")
    parser.add_argument("--probe-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_adversarial_v4g_pilot")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--samples-per-epoch", type=int, default=5000)
    parser.add_argument("--val-samples-per-identity", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--generator-learning-rate", type=float, default=5e-5)
    parser.add_argument("--pretrained-learning-rate", type=float, default=1e-5)
    parser.add_argument("--discriminator-learning-rate", type=float, default=1e-4)
    parser.add_argument("--adversarial-weight", type=float, default=0.01)
    parser.add_argument("--feature-matching-weight", type=float, default=0.08)
    parser.add_argument("--perceptual-weight", type=float, default=0.03)
    parser.add_argument("--perceptual-every", type=int, default=4)
    parser.add_argument("--discriminator-warmup-steps", type=int, default=100)
    parser.add_argument("--rank-every", type=int, default=4)
    parser.add_argument("--rank-weight", type=float, default=0.10)
    parser.add_argument("--rank-margin", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=719)
    return parser.parse_args()


def load_models(args: argparse.Namespace):
    r6a_state = torch.load(args.r6a_checkpoint, map_location="cpu", weights_only=False)
    detail_config = LowerFaceIdentityDetailV4EConfig(**r6a_state["config"])
    baseline = LowerFaceIdentityDetailV4E(load_texture(args.texture_checkpoint), detail_config)
    baseline.load_state_dict(r6a_state["model"])
    baseline = baseline.cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)

    r6b_state = torch.load(args.r6b_checkpoint, map_location="cpu", weights_only=False)
    detail = LowerFaceIdentityDetailV4E(load_texture(args.texture_checkpoint), detail_config)
    generator = LowerFaceJointDetailV4F(
        detail, LowerFaceJointDetailV4FConfig(**r6b_state["joint_config"])
    )
    generator.load_state_dict(r6b_state["model"])
    return generator.cuda().to(memory_format=torch.channels_last), baseline


def set_grad(module: torch.nn.Module, enabled: bool) -> None:
    module.requires_grad_(enabled)


def discriminator_inputs(prediction, batch, rgb):
    return build_geometry_conditioned_discriminator_input(
        rgb, batch["source_masked"], prediction["structure"]
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("R6C training requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = CachedTextureDatasetV4(args.index, args.split, "train", args.cache, seed=args.seed)
    val_dataset = CachedTextureDatasetV4(args.index, args.split, "val", args.cache, seed=args.seed + 1)
    sampler = DomainIdentityBalancedStructureSamplerV4(train_dataset, args.samples_per_epoch, args.seed)
    val_indices = deterministic_structure_validation_indices_v4(val_dataset, args.val_samples_per_identity)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_dataset, sampler=sampler, drop_last=True, **options)
    val_loader = DataLoader(Subset(val_dataset, val_indices), shuffle=False, **options)

    generator, baseline = load_models(args)
    probe = load_probe(args.probe_checkpoint)
    lip_disc = GeometryConditionedPatchDiscriminatorV4G().cuda().to(memory_format=torch.channels_last)
    skin_disc = GeometryConditionedPatchDiscriminatorV4G().cuda().to(memory_format=torch.channels_last)
    generator_parameters = [parameter for parameter in generator.parameters() if parameter.requires_grad]
    g_optimizer = AdamW(
        generator.parameter_groups(args.generator_learning_rate, args.pretrained_learning_rate),
        weight_decay=1e-4, fused=True,
    )
    d_parameters = list(lip_disc.parameters()) + list(skin_disc.parameters())
    d_optimizer = AdamW(d_parameters, lr=args.discriminator_learning_rate, betas=(0.0, 0.99), fused=True)
    g_scaler = torch.amp.GradScaler("cuda")
    d_scaler = torch.amp.GradScaler("cuda")
    perceptual = lpips.LPIPS(net="alex", verbose=False).cuda().eval().requires_grad_(False)
    history, best_score, global_step, start_epoch = [], -float("inf"), 0, 0
    if args.resume is not None:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        if resume.get("architecture") != "lower_face_adversarial_v4g":
            raise ValueError(f"Not an R6C checkpoint: {args.resume}")
        if resume.get("coordinate_contract_version") != COORDINATE_CONTRACT_VERSION:
            raise ValueError(f"Incompatible coordinate contract: {args.resume}")
        generator.load_state_dict(resume["model"])
        lip_disc.load_state_dict(resume["lip_discriminator"])
        skin_disc.load_state_dict(resume["skin_discriminator"])
        if resume.get("generator_optimizer") is not None:
            g_optimizer.load_state_dict(resume["generator_optimizer"])
        if resume.get("discriminator_optimizer") is not None:
            d_optimizer.load_state_dict(resume["discriminator_optimizer"])
        if resume.get("generator_scaler") is not None:
            g_scaler.load_state_dict(resume["generator_scaler"])
        if resume.get("discriminator_scaler") is not None:
            d_scaler.load_state_dict(resume["discriminator_scaler"])
        start_epoch = int(resume["epoch"])
        global_step = int(resume.get("global_step", 0))
        if global_step == 0:
            previous_samples = int(resume.get("config", {}).get("samples_per_epoch", 0))
            previous_batch = int(resume.get("config", {}).get("batch_size", args.batch_size))
            global_step = start_epoch * max(previous_samples // max(previous_batch, 1), 1)
        print(
            f"resumed={args.resume} start_epoch={start_epoch} global_step={global_step} "
            "optimizer_and_discriminators=true",
            flush=True,
        )
    print(
        f"device=cuda architecture=lower_face_adversarial_v4g trainable_generator={sum(p.numel() for p in generator_parameters):,} "
        f"discriminators={sum(p.numel() for p in d_parameters):,} samples_per_epoch={args.samples_per_epoch:,}",
        flush=True,
    )

    for epoch in range(start_epoch + 1, args.epochs + 1):
        sampler.set_epoch(epoch)
        generator.train()
        lip_disc.train()
        skin_disc.train()
        running = defaultdict(float)
        progress = tqdm(train_loader, desc=f"r6c_train {epoch:02d}/{args.epochs}")
        for step, raw in enumerate(progress, 1):
            global_step += 1
            batch = move(raw)
            lip_mask = batch["lip_oral_mask"]
            skin_mask = batch["edit_mask"] * (1.0 - lip_mask)
            gan_active = global_step > args.discriminator_warmup_steps

            if gan_active:
                d_optimizer.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    detached_prediction = generator(**inputs(batch))
                with torch.autocast("cuda", dtype=torch.float16):
                    real_input = discriminator_inputs(detached_prediction, batch, batch["target_rgb"])
                    fake_input = discriminator_inputs(detached_prediction, batch, detached_prediction["output"].detach())
                    lip_real, _ = lip_disc(real_input)
                    lip_fake, _ = lip_disc(fake_input)
                    skin_real, _ = skin_disc(real_input)
                    skin_fake, _ = skin_disc(fake_input)
                    d_loss = 0.5 * (
                        masked_patch_hinge_discriminator_loss(lip_real, lip_fake, lip_mask)
                        + masked_patch_hinge_discriminator_loss(skin_real, skin_fake, skin_mask)
                    )
                d_scaler.scale(d_loss).backward()
                d_scaler.unscale_(d_optimizer)
                torch.nn.utils.clip_grad_norm_(d_parameters, 1.0)
                d_scaler.step(d_optimizer)
                d_scaler.update()
            else:
                d_loss = batch["target_rgb"].new_zeros(())

            set_grad(lip_disc, False)
            set_grad(skin_disc, False)
            g_optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = generator(**inputs(batch))
                loss, metrics = lower_face_identity_detail_v4e_loss(prediction, batch)
                perceptual_loss = loss.new_zeros(())
                if global_step % max(args.perceptual_every, 1) == 0:
                    edit = batch["edit_mask"]
                    isolated = prediction["output"] * edit + batch["target_rgb"] * (1.0 - edit)
                    perceptual_loss = perceptual(
                        isolated.float() * 2 - 1, batch["target_rgb"].float() * 2 - 1
                    ).mean()
                    loss = loss + args.perceptual_weight * perceptual_loss

                adversarial = loss.new_zeros(())
                feature_matching = loss.new_zeros(())
                if gan_active:
                    fake_input = discriminator_inputs(prediction, batch, prediction["output"])
                    real_input = discriminator_inputs(prediction, batch, batch["target_rgb"])
                    lip_fake, lip_fake_features = lip_disc(fake_input)
                    skin_fake, skin_fake_features = skin_disc(fake_input)
                    with torch.no_grad():
                        _, lip_real_features = lip_disc(real_input)
                        _, skin_real_features = skin_disc(real_input)
                    adversarial = 0.5 * (
                        masked_patch_generator_loss(lip_fake, lip_mask)
                        + masked_patch_generator_loss(skin_fake, skin_mask)
                    )
                    feature_matching = 0.5 * (
                        masked_feature_matching_loss(lip_real_features, lip_fake_features, lip_mask)
                        + masked_feature_matching_loss(skin_real_features, skin_fake_features, skin_mask)
                    )
                    loss = loss + args.adversarial_weight * adversarial + args.feature_matching_weight * feature_matching

                rank = loss.new_zeros(())
                if args.rank_every > 0 and global_step % args.rank_every == 0:
                    permutation = torch.roll(torch.arange(len(batch["target_rgb"]), device="cuda"), 1)
                    wrong_inputs = inputs(batch)
                    wrong_inputs["target_points_px"] = batch["target_points_px"][permutation]
                    wrong_inputs["geometry81"] = batch["geometry81"][permutation]
                    wrong = generator(**wrong_inputs)
                    correct_error = masked_mean((prediction["output"] - batch["target_rgb"]).abs(), batch["edit_mask"])
                    union = torch.maximum(batch["edit_mask"], wrong["alpha"].detach())
                    wrong_error = masked_mean((wrong["output"] - batch["target_rgb"]).abs(), union)
                    rank = F.relu(args.rank_margin + correct_error - wrong_error).mean()
                    loss = loss + args.rank_weight * rank

            g_scaler.scale(loss).backward()
            g_scaler.unscale_(g_optimizer)
            torch.nn.utils.clip_grad_norm_(generator_parameters, 5.0)
            g_scaler.step(g_optimizer)
            g_scaler.update()
            set_grad(lip_disc, True)
            set_grad(skin_disc, True)

            for name, value in metrics.items():
                running[name] += float(value)
            for name, value in {
                "d": d_loss, "adversarial": adversarial, "feature_matching": feature_matching,
                "perceptual": perceptual_loss, "rank": rank,
            }.items():
                running[name] += float(value.detach())
            progress.set_postfix(loss=f"{running['total']/step:.4f}", d=f"{running['d']/step:.3f}")

        report = evaluate(generator, probe, val_loader, args.output_dir, epoch, baseline)
        report["gate"]["detail_error_within_1e_4"] = all(
            row["refined_detail_error"] <= row["base_detail_error"] + 1e-4
            for row in report["domains"].values()
        )
        report["gate"]["passed"] = all(
            value for name, value in report["gate"].items()
            if name not in {"detail_error_improves", "passed"}
        )
        report["train"] = {name: value / max(len(train_loader), 1) for name, value in running.items()}
        history.append(report)
        # Sharpness is a first-class selection criterion, while geometry
        # regressions beyond the accepted tolerance are explicitly penalized.
        score = float(np.mean([
            row["refined_edit_psnr"]
            + 8.0 * (row["refined_hf_energy_ratio"] - row["base_hf_energy_ratio"])
            - 2000.0 * max(0.0, row["refined_detail_error"] - row["base_detail_error"])
            - 2.0 * max(0.0, row["refined_geometry_error_px"] - row["base_geometry_error_px"])
            for row in report["domains"].values()
        ]))
        state = {
            "architecture": "lower_face_adversarial_v4g",
            "generator_architecture": generator.architecture_version,
            "coordinate_contract_version": COORDINATE_CONTRACT_VERSION,
            "config": vars(args), "epoch": epoch, "model": generator.state_dict(),
            "lip_discriminator": lip_disc.state_dict(), "skin_discriminator": skin_disc.state_dict(),
            "generator_optimizer": g_optimizer.state_dict(), "discriminator_optimizer": d_optimizer.state_dict(),
            "generator_scaler": g_scaler.state_dict(), "discriminator_scaler": d_scaler.state_dict(),
            "global_step": global_step,
            "metrics": report, "r6b_checkpoint": str(args.r6b_checkpoint), "best_score": max(best_score, score),
        }
        torch.save(state, args.output_dir / "checkpoint_last.pth")
        torch.save(state, args.output_dir / f"checkpoint_epoch_{epoch:03d}.pth")
        if report["gate"]["passed"] and score > best_score:
            best_score = score
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
        decision = {
            "epoch": epoch,
            "full_split": str(args.split),
            "samples_seen_this_block": args.samples_per_epoch,
            "gate": report["gate"],
            "decision": "continue" if report["gate"]["passed"] else "stop",
        }
        (args.output_dir / "block_decision.json").write_text(
            json.dumps(decision, indent=2) + "\n", encoding="utf-8"
        )
        if not report["gate"]["passed"]:
            print("controlled_early_stop=true", flush=True)
            break

    best_path = args.output_dir / "checkpoint_best.pth"
    best = torch.load(
        best_path if best_path.is_file() else args.output_dir / "checkpoint_last.pth",
        map_location="cpu", weights_only=False,
    )
    summary = {
        "stage": "lower_face_adversarial_v4g", "best_epoch": best["epoch"],
        "trainable_generator_parameters": sum(p.numel() for p in generator_parameters),
        "discriminator_parameters": sum(p.numel() for p in d_parameters),
        "best_metrics": best["metrics"],
        "accepted_checkpoint": str(best_path) if best_path.is_file() else None,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
