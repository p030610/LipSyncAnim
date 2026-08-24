from pathlib import Path

import numpy as np
import torch

from lower_face_generator.audio_motion import (
    MOTION_STATE_DIM,
    AudioMotionModelConfig,
    TemporalAudioMotionModel,
    audio_motion_loss,
)
from lower_face_generator.audio_motion_dataset import AudioMotionSequenceDataset


def test_temporal_audio_motion_forward_and_loss() -> None:
    cfg = AudioMotionModelConfig(
        model_dim=64,
        conv_layers=2,
        transformer_layers=2,
        attention_heads=4,
        max_sequence_length=32,
    )
    model = TemporalAudioMotionModel(cfg)
    wav2vec = torch.randn(2, 16, 768)
    prosody = torch.randn(2, 16, 4)
    target = torch.randn(2, 16, MOTION_STATE_DIM)
    output = model(wav2vec, prosody)["state120"]
    loss, parts = audio_motion_loss(
        output,
        target,
        torch.zeros(1, 1, MOTION_STATE_DIM),
        torch.ones(1, 1, MOTION_STATE_DIM),
        torch.randn(32, 159),
    )
    loss.backward()
    assert output.shape == target.shape
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())


def write_state(path: Path, frames: int) -> None:
    rng = np.random.default_rng(325)
    np.savez(
        path,
        lip_geometry81=rng.normal(size=(frames, 81)).astype(np.float32),
        articulation_anchor_delta3=rng.normal(size=(frames, 3)).astype(np.float32),
        chin_delta3=rng.normal(size=(frames, 3)).astype(np.float32),
        jaw_opening_delta=rng.normal(size=frames).astype(np.float32),
        regional_pca_coefficients=rng.normal(size=(frames, 32)).astype(np.float32),
    )


def test_sequence_dataset_uses_two_audio_frames_per_video_frame(tmp_path: Path) -> None:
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
    write_state(lower_root / "lower_face_motion_state_v1.npz", 20)
    dataset = AudioMotionSequenceDataset(
        [clip], wav_root, prosody_root, tmp_path / "lower", sequence_length=4
    )
    item = dataset[1]
    np.testing.assert_array_equal(item["wav2vec"][:, 0].numpy(), [2, 4, 6, 8])
    assert item["target"].shape == (4, 120)
