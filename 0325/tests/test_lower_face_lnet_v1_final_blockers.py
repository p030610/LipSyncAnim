from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest
import torch

from lower_face_generator_v2.contract_lnet_v1 import (
    LNetV1ContractError,
    MASK_TOLERANCE,
    validate_model_batch,
)
from lower_face_generator_v2.lnet_v1 import LowerFaceLNetV1, LowerFaceLNetV1Config
from lower_face_generator_v2.trainer_lnet_v1 import CheckpointContractError

from test_lower_face_lnet_v1_model import _inputs
from test_lower_face_lnet_v1_training import trainer


class _SentinelReducer:
    def __init__(self, sentinel: Path) -> None:
        self.sentinel = sentinel

    def __reduce__(self) -> tuple:
        return Path.write_text, (self.sentinel, "executed", "utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_alpha_outside_exclusive_ownership_is_rejected_before_forward() -> None:
    # Given
    batch = _inputs()
    batch["alpha_target_mask"] = batch["alpha_target_mask"].clone()
    batch["alpha_target_mask"][0, 0, 0, 0] = 0.5

    with pytest.raises(LNetV1ContractError, match="alpha_target_mask.*ownership"):
        validate_model_batch(batch)


@pytest.mark.parametrize(
    "exterior_alpha",
    (
        pytest.param(1e-7, id="below-mask-tolerance"),
        pytest.param(
            torch.nextafter(torch.tensor(0.0), torch.tensor(1.0)).item(),
            id="smallest-positive-float32",
        ),
    ),
)
def test_any_positive_exterior_alpha_is_rejected_before_compositing(
    exterior_alpha: float,
) -> None:
    batch = _inputs()
    batch["alpha_target_mask"] = batch["alpha_target_mask"].clone()
    batch["alpha_target_mask"][0, 0, 0, 0] = exterior_alpha
    model = LowerFaceLNetV1(LowerFaceLNetV1Config(base_channels=4)).eval()

    def fail_if_compositing_starts(
        _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...]
    ) -> None:
        pytest.fail("compositing head reached for invalid exterior alpha")

    with model.direct_head.register_forward_pre_hook(fail_if_compositing_starts):
        with pytest.raises(LNetV1ContractError, match="alpha_target_mask.*ownership"):
            model(**batch)


def test_coordinated_fractional_masks_are_rejected_before_renderer() -> None:
    # Given
    batch = _inputs()
    for name in ("direct_rgb_ownership_mask", "edit_union_mask", "alpha_target_mask"):
        batch[name] = batch[name].clone()
        batch[name][0, 0, 0, 0] = 0.0005
    model = LowerFaceLNetV1(LowerFaceLNetV1Config(base_channels=4)).eval()
    direct_head_calls = 0

    def count_direct_head_calls(
        _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...]
    ) -> None:
        nonlocal direct_head_calls
        direct_head_calls += 1

    # When / Then
    with model.direct_head.register_forward_pre_hook(count_direct_head_calls):
        try:
            with torch.no_grad():
                prediction = model(**batch)
        except LNetV1ContractError as error:
            assert "effective edit support" in str(error)
        else:
            changed_protected_pixel = not torch.equal(
                prediction["final_output"][0, :, 0, 0], batch["source_rgb"][0, :, 0, 0]
            )
            pytest.fail(
                f"validation accepted hostile topology; renderer head calls={direct_head_calls}; "
                f"protected_pixel_changed={changed_protected_pixel}"
            )
    assert direct_head_calls == 0, (
        f"renderer head calls={direct_head_calls} for rejected hostile topology"
    )


@pytest.mark.parametrize(
    "fraction",
    (
        pytest.param(MASK_TOLERANCE / 2, id="below-mask-tolerance"),
        pytest.param(MASK_TOLERANCE, id="exactly-mask-tolerance"),
    ),
)
def test_coordinated_positive_masks_at_or_below_tolerance_reject_before_direct_head(
    fraction: float,
) -> None:
    # Given
    batch = _inputs()
    for name in ("direct_rgb_ownership_mask", "edit_union_mask", "alpha_target_mask"):
        batch[name] = batch[name].clone()
        batch[name][0, 0, 0, 0] = fraction
    model = LowerFaceLNetV1(LowerFaceLNetV1Config(base_channels=4)).eval()

    def fail_if_direct_head_starts(
        _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...]
    ) -> None:
        pytest.fail("direct RGB head reached for ineffective coordinated support")

    # When / Then
    with model.direct_head.register_forward_pre_hook(fail_if_direct_head_starts):
        with pytest.raises(LNetV1ContractError, match="effective edit support"):
            model(**batch)


def test_just_above_tolerance_support_is_valid_when_ownership_is_fully_assigned() -> None:
    # Given
    fraction = torch.nextafter(
        torch.tensor(MASK_TOLERANCE), torch.tensor(float("inf"))
    ).item()
    batch = _inputs()
    batch["edit_union_mask"] = batch["edit_union_mask"].clone()
    batch["alpha_target_mask"] = batch["alpha_target_mask"].clone()
    batch["direct_rgb_ownership_mask"] = batch["direct_rgb_ownership_mask"].clone()
    batch["edit_union_mask"][0, 0, 0, 0] = fraction
    batch["alpha_target_mask"][0, 0, 0, 0] = fraction
    batch["direct_rgb_ownership_mask"][0, 0, 0, 0] = 1

    # When
    parsed = validate_model_batch(batch)

    # Then
    assert parsed.edit_union_mask[0, 0, 0, 0].item() == fraction
    assert parsed.alpha_target_mask[0, 0, 0, 0].item() == fraction
    assert parsed.direct_rgb_ownership_mask[0, 0, 0, 0].item() == 1


def test_soft_alpha_and_soft_ownership_are_valid_when_partition_is_one() -> None:
    # Given
    batch = _inputs()
    for name in (
        "direct_rgb_ownership_mask",
        "safe_reference_skin_mask",
        "mouth_skin_transition_mask",
        "alpha_target_mask",
    ):
        batch[name] = batch[name].clone()
    batch["direct_rgb_ownership_mask"][0, 0, 150, 150] = 0.25
    batch["safe_reference_skin_mask"][0, 0, 150, 150] = 0.5
    batch["mouth_skin_transition_mask"][0, 0, 150, 150] = 0.25
    batch["alpha_target_mask"][0, 0, 150, 150] = 0.5

    # When
    parsed = validate_model_batch(batch)

    # Then
    partition = sum(
        parsed_mask[0, 0, 150, 150]
        for parsed_mask in (
            parsed.direct_rgb_ownership_mask,
            parsed.safe_reference_skin_mask,
            parsed.mouth_skin_transition_mask,
        )
    )
    assert partition.item() == 1
    assert parsed.alpha_target_mask[0, 0, 150, 150].item() == 0.5


def test_soft_alpha_inside_exclusive_ownership_is_valid() -> None:
    # Given
    batch = _inputs()
    batch["alpha_target_mask"] = batch["alpha_target_mask"].clone()
    batch["alpha_target_mask"][0, 0, 150, 150] = 0.5

    # When
    parsed = validate_model_batch(batch)

    # Then
    assert parsed.alpha_target_mask[0, 0, 150, 150].item() == 0.5


@pytest.mark.parametrize("invalid_rgb", (1.25, -0.25))
def test_out_of_range_source_rgb_is_rejected_before_rendering(invalid_rgb: float) -> None:
    # Given
    batch = _inputs()
    batch["source_rgb"] = batch["source_rgb"].clone()
    batch["source_rgb"][0, :, 0, 0] = invalid_rgb
    batch["source_masked"] = batch["source_rgb"] * (1 - batch["edit_union_mask"])
    model = LowerFaceLNetV1(LowerFaceLNetV1Config(base_channels=4)).eval()

    def fail_if_rendering_starts(
        _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...]
    ) -> None:
        pytest.fail("direct RGB head reached for non-normalized source_rgb")

    # When / Then
    with model.direct_head.register_forward_pre_hook(fail_if_rendering_starts):
        with pytest.raises(LNetV1ContractError, match=r"source_rgb must have values in \[0, 1\]"):
            model(**batch)


def test_normalized_boundaries_and_soft_alpha_preserve_protected_pixels() -> None:
    # Given
    batch = _inputs()
    batch["source_rgb"] = batch["source_rgb"].clone()
    batch["source_rgb"][0, :, 0, 0] = 0
    batch["source_rgb"][0, :, 120, 150] = 1
    batch["source_masked"] = batch["source_rgb"] * (1 - batch["edit_union_mask"])
    batch["alpha_target_mask"] = batch["alpha_target_mask"].clone()
    batch["alpha_target_mask"][0, 0, 150, 150] = 0.5
    model = LowerFaceLNetV1(LowerFaceLNetV1Config(base_channels=4)).eval()

    # When
    with torch.no_grad():
        prediction = model(**batch)

    # Then
    exterior = (prediction["alpha"] == 0).expand_as(prediction["final_output"])
    nose = batch["nose_exclusion_mask"].expand_as(prediction["final_output"]) > 0
    assert prediction["alpha"][0, 0, 150, 150].item() == 0.5
    assert torch.equal(prediction["final_output"][exterior], batch["source_rgb"][exterior])
    assert torch.equal(prediction["final_output"][nose], batch["source_rgb"][nose])


def test_malicious_checkpoint_reducer_is_rejected_without_execution(tmp_path: Path) -> None:
    # Given
    sentinel = tmp_path / "malicious-load-sentinel.txt"
    checkpoint = tmp_path / "malicious.pth"
    torch.save({"schema_version": "unsafe_legacy", "payload": _SentinelReducer(sentinel)}, checkpoint)
    target = trainer(tmp_path / "target")

    with pytest.raises(CheckpointContractError):
        target.load_checkpoint(checkpoint, expected_sha256=_sha256(checkpoint))
    assert not sentinel.exists()


def test_checkpoint_digest_mismatch_rejects_before_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"not a checkpoint")
    target = trainer(tmp_path / "target")
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("deserializer called"))

    with pytest.raises(CheckpointContractError, match="SHA-256 mismatch"):
        target.load_checkpoint(checkpoint, expected_sha256="0" * 64)


def test_checkpoint_load_requires_explicit_expected_digest(tmp_path: Path) -> None:
    # Given
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"not a checkpoint")
    target = trainer(tmp_path / "target")

    with pytest.raises(CheckpointContractError, match="expected SHA-256"):
        target.load_checkpoint(checkpoint)


def test_train_powershell_help_exits_zero_without_python_or_output(tmp_path: Path) -> None:
    # Given
    script = Path("0325/scripts/train_lower_face_lnet_v1.ps1").resolve()
    output = tmp_path / "must-not-exist"

    # When
    completed = subprocess.run(
        (
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-?",
            "-Manifest",
            str(tmp_path / "missing.jsonl"),
            "-OutputDir",
            str(output),
        ),
        check=False,
        capture_output=True,
        text=True,
    )

    # Then
    assert completed.returncode == 0
    assert "Usage:" in completed.stdout
    assert not output.exists()
