from pathlib import Path

import numpy as np
import torch

from lower_face_generator.audio_motion import MOTION_STATE_DIM
from lower_face_generator.audio_motion_dataset_v11 import (
    IdentityFactoredAudioMotionDataset,
    load_identity_template,
)
from lower_face_generator.audio_motion_v11 import (
    IdentityFactoredAudioMotionConfig,
    IdentityFactoredAudioMotionModel,
    identity_factored_audio_motion_loss,
)


def write_state(path: Path, frames: int) -> np.ndarray:
    rng = np.random.default_rng(325)
    geometry = rng.normal(size=(frames, 81)).astype(np.float32)
    geometry[:4] = 2.0
    anchor = rng.normal(size=(frames, 3)).astype(np.float32)
    chin = rng.normal(size=(frames, 3)).astype(np.float32)
    jaw = rng.normal(size=frames).astype(np.float32)
    pca = rng.normal(size=(frames, 32)).astype(np.float32)
    neutral = np.zeros(frames, dtype=bool)
    neutral[:4] = True
    np.savez(
        path,
        lip_geometry81=geometry,
        articulation_anchor_delta3=anchor,
        chin_delta3=chin,
        jaw_opening_delta=jaw,
        regional_pca_coefficients=pca,
        neutral_frames=neutral,
    )
    return np.concatenate(
        [geometry, anchor, chin, jaw[:, None], pca], axis=1
    ).astype(np.float32)


def test_identity_template_uses_neutral_frames(tmp_path: Path) -> None:
    path = tmp_path / "state.npz"
    state = write_state(path, 20)
    template = load_identity_template(path)
    np.testing.assert_allclose(template, np.median(state[:4], axis=0))


def test_identity_factored_dataset_reconstructs_state(tmp_path: Path) -> None:
    clip = "Example_0"
    wav_root = tmp_path / "wav"
    prosody_root = tmp_path / "prosody"
    lower_root = tmp_path / "lower" / clip
    wav_root.mkdir()
    prosody_root.mkdir()
    lower_root.mkdir(parents=True)
    wav = np.repeat(np.arange(40, dtype=np.float32)[:, None], 768, axis=1)
    prosody = np.repeat(np.arange(40, dtype=np.float32)[:, None], 4, axis=1)
    np.save(wav_root / f"{clip}_c.npy", wav)
    np.save(prosody_root / f"{clip}_prosody.npy", prosody)
    state = write_state(lower_root / "lower_face_motion_state_v1.npz", 20)
    dataset = IdentityFactoredAudioMotionDataset(
        [clip], wav_root, prosody_root, tmp_path / "lower", sequence_length=4
    )
    item = dataset[1]
    dynamic = item["target"].numpy() * dataset.dynamic_scale + dataset.dynamic_mean
    reconstructed = dynamic + item["identity_raw"].numpy()[None]
    np.testing.assert_allclose(reconstructed, state[1:5], atol=1e-5)
    np.testing.assert_array_equal(item["wav2vec"][:, 0].numpy(), [2, 4, 6, 8])


def test_identity_factored_model_and_consistency_loss() -> None:
    cfg = IdentityFactoredAudioMotionConfig(
        model_dim=64,
        conv_layers=2,
        transformer_layers=2,
        attention_heads=4,
        max_sequence_length=32,
    )
    model = IdentityFactoredAudioMotionModel(cfg)
    wav2vec = torch.randn(2, 16, 768)
    prosody = torch.randn(2, 16, 4)
    identity = torch.randn(2, MOTION_STATE_DIM)
    identity_raw = torch.randn(2, MOTION_STATE_DIM)
    target = torch.randn(2, 16, MOTION_STATE_DIM)
    output = model(wav2vec, prosody, identity)["dynamic120"]
    loss, parts = identity_factored_audio_motion_loss(
        output,
        target,
        torch.zeros(1, 1, MOTION_STATE_DIM),
        torch.ones(1, 1, MOTION_STATE_DIM),
        identity_raw,
        torch.randn(32, 159),
        torch.randn(159),
        chin_regional_index=5,
    )
    loss.backward()
    assert output.shape == target.shape
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())


def test_residual_only_model_does_not_use_identity_condition() -> None:
    cfg = IdentityFactoredAudioMotionConfig(
        model_dim=64,
        conv_layers=1,
        transformer_layers=1,
        attention_heads=4,
        max_sequence_length=16,
        use_identity_conditioning=False,
    )
    model = IdentityFactoredAudioMotionModel(cfg).eval()
    wav2vec = torch.randn(2, 8, 768)
    prosody = torch.randn(2, 8, 4)
    first = model(wav2vec, prosody, torch.zeros(2, MOTION_STATE_DIM))["dynamic120"]
    second = model(wav2vec, prosody, torch.randn(2, MOTION_STATE_DIM))["dynamic120"]
    torch.testing.assert_close(first, second)
