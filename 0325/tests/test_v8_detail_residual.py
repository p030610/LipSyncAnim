from __future__ import annotations

from pathlib import Path

import torch

from pose_aware_roi_generator.model_v8_detail_residual import (
    DetailResidualConfig,
    V8LipDetailResidualHead,
    load_detail_head,
)
from pose_aware_roi_generator.train_v8_detail_residual import (
    TrainV8DetailConfig,
    build_residual_disc_input,
    residual_cosine_loss,
    residual_pearson_correlation,
)


def make_inputs(size: int = 64) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(71)
    base = torch.rand(2, 3, size, size)
    synthesis = torch.rand_like(base)
    masked = torch.rand_like(base)
    lip = torch.zeros(2, 1, size, size)
    inner = torch.zeros_like(lip)
    lip[:, :, 25:40, 18:46] = 1.0
    inner[:, :, 30:36, 24:40] = 1.0
    return base, synthesis, masked, lip, inner


def test_zero_initialized_detail_head_is_exact_identity() -> None:
    head = V8LipDetailResidualHead(
        DetailResidualConfig(channels=8, blocks=1)
    )
    base, synthesis, masked, lip, inner = make_inputs()

    out = head(base, synthesis, masked, lip, inner)

    assert torch.equal(out["rgb"], base)
    assert torch.count_nonzero(out["detail_residual"]) == 0


def test_detail_residual_is_exactly_zero_outside_support() -> None:
    head = V8LipDetailResidualHead(
        DetailResidualConfig(channels=8, blocks=1)
    )
    with torch.no_grad():
        head.output.weight[:3].normal_(mean=0.0, std=0.05)
    base, synthesis, masked, lip, inner = make_inputs()

    out = head(base, synthesis, masked, lip, inner)
    outside = (out["detail_support"] == 0).expand_as(base)

    assert torch.equal(out["rgb"][outside], base[outside])
    assert torch.count_nonzero(out["detail_residual"][outside]) == 0


def test_detail_head_receives_gradient_without_base_tensor_gradient() -> None:
    head = V8LipDetailResidualHead(
        DetailResidualConfig(channels=8, blocks=1)
    )
    base, synthesis, masked, lip, inner = make_inputs()
    base.requires_grad_(False)

    out = head(base, synthesis, masked, lip, inner)
    target = torch.rand_like(base)
    torch.nn.functional.l1_loss(out["rgb"], target).backward()

    assert head.output.weight.grad is not None
    assert head.output.weight.grad.abs().sum() > 0
    assert base.grad is None


def test_detail_checkpoint_round_trip(tmp_path: Path) -> None:
    config = DetailResidualConfig(channels=8, blocks=1, residual_scale=0.08)
    head = V8LipDetailResidualHead(config).eval()
    checkpoint = tmp_path / "detail.pth"
    payload_config = {
        "detail_channels": config.channels,
        "detail_blocks": config.blocks,
        "detail_residual_scale": config.residual_scale,
        "detail_support_dilate": config.support_dilate,
        "detail_support_feather_kernel": config.support_feather_kernel,
        "detail_highpass_kernel": config.highpass_kernel,
        "detail_highpass_sigma": config.highpass_sigma,
    }
    torch.save(
        {"detail_head": head.state_dict(), "config": payload_config},
        checkpoint,
    )

    restored, restored_config = load_detail_head(
        str(checkpoint), torch.device("cpu")
    )
    inputs = make_inputs()

    assert restored_config == payload_config
    with torch.inference_mode():
        expected = head(*inputs)["rgb"]
        actual = restored(*inputs)["rgb"]
    assert torch.equal(actual, expected)


def test_inner_lip_edge_support_is_narrower_than_outer_lip_support() -> None:
    _, _, _, lip, inner = make_inputs()
    outer_head = V8LipDetailResidualHead(
        DetailResidualConfig(
            channels=8,
            blocks=1,
            support_mode="outer_lip",
            support_dilate=0,
            support_feather_kernel=1,
        )
    )
    narrow_head = V8LipDetailResidualHead(
        DetailResidualConfig(
            channels=8,
            blocks=1,
            support_mode="inner_lip_edge",
            lip_boundary_width=2,
            support_dilate=0,
            support_feather_kernel=1,
        )
    )

    outer = outer_head.support_mask(lip, inner)
    narrow = narrow_head.support_mask(lip, inner)

    assert narrow.sum() < outer.sum()
    assert torch.equal(narrow[:, :, 30:36, 24:40], inner[:, :, 30:36, 24:40])
    assert torch.count_nonzero(narrow[:, :, 25:27, 18:46]) > 0


def test_paired_residual_metrics_prefer_the_ideal_correction() -> None:
    torch.manual_seed(17)
    ideal = torch.randn(2, 3, 32, 32) * 0.02
    mask = torch.zeros(2, 1, 32, 32)
    mask[:, :, 8:24, 7:25] = 1.0
    unrelated = torch.randn_like(ideal) * 0.02

    assert residual_cosine_loss(ideal, ideal, mask) < 1e-6
    assert residual_cosine_loss(ideal, ideal, mask) < residual_cosine_loss(
        unrelated, ideal, mask
    )
    assert residual_pearson_correlation(ideal, ideal, mask) > 0.999
    assert residual_pearson_correlation(ideal, ideal, mask) > (
        residual_pearson_correlation(unrelated, ideal, mask) + 0.5
    )


def test_paired_residual_discriminator_input_is_cropped_five_channel_tensor() -> None:
    cfg = TrainV8DetailConfig(
        mouth_gan_crop_size=48,
        mouth_gan_crop_expansion=1.25,
        residual_disc_scale=20.0,
    )
    _, _, _, lip, inner = make_inputs()
    support = lip.clone()
    residual = torch.randn(2, 3, 64, 64) * 0.01

    discriminator_input = build_residual_disc_input(
        residual,
        support,
        lip,
        inner,
        cfg,
    )

    assert discriminator_input.shape == (2, 5, 48, 48)
    assert torch.isfinite(discriminator_input).all()
