from __future__ import annotations

from pathlib import Path

import torch

from lower_face_generator_v2.sync_dataset_v4j import crop_latentsync_mel, resolve_clip_audio


def test_crop_latentsync_mel_uses_80hz_frame_timestamp() -> None:
    mel = torch.arange(80 * 200, dtype=torch.float32).reshape(80, 200)
    value = crop_latentsync_mel(mel, start_frame=25, fps=25.0)
    assert value.shape == (1, 80, 52)
    assert torch.equal(value[0, :, 0], mel[:, 80])


def test_crop_latentsync_mel_pads_outside_audio() -> None:
    mel = torch.zeros(80, 10)
    value = crop_latentsync_mel(mel, start_frame=-1, fps=25.0)
    assert value.shape == (1, 80, 52)
    assert torch.all(value[:, :, :3] == -4.0)
    assert torch.all(value[:, :, -39:] == -4.0)


def test_resolve_domain_audio_paths(tmp_path: Path) -> None:
    hdtf = tmp_path / "hdtf"
    vox = tmp_path / "vox"
    hdtf_path = hdtf / "Person_16khz" / "Person_0.wav"
    vox_path = vox / "ID00001_16khz" / "id00001_000000.wav"
    hdtf_path.parent.mkdir(parents=True)
    vox_path.parent.mkdir(parents=True)
    hdtf_path.touch()
    vox_path.touch()
    assert resolve_clip_audio(
        {"domain": "hdtf", "identity": "Person", "clip_id": "Person_0"},
        (hdtf,), vox,
    ) == hdtf_path
    assert resolve_clip_audio(
        {"domain": "voxceleb2", "identity": "id00001", "clip_id": "id00001_000000"},
        (hdtf,), vox,
    ) == vox_path
