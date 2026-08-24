from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .audio_windows import build_audio_windows_for_sequence
from .config import Config, load_config
from .models import TeethScalarRegressor
from .train_teeth_scalar import build_model

RUN_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an independent teeth scalar regressor on one audio feature file.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.exists():
        return path
    candidate = RUN_ROOT / path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(path)


def load_checkpoint_config(ckpt_path: Path, fallback_cfg: Config) -> tuple[dict[str, object], Config]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", fallback_cfg)
    if not isinstance(cfg, Config):
        cfg = fallback_cfg
    return ckpt, cfg


def main() -> None:
    args = parse_args()
    ckpt_path = resolve_path(args.checkpoint)
    cfg_path = resolve_path(args.config)
    audio_path = resolve_path(args.audio)
    fallback_cfg = load_config(cfg_path)
    ckpt, cfg = load_checkpoint_config(ckpt_path, fallback_cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: TeethScalarRegressor = build_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    audio_seq = np.load(audio_path).astype(np.float32)
    if audio_seq.ndim != 2 or audio_seq.shape[1] != cfg.data.feature_dim:
        raise ValueError(f"Unexpected audio feature shape for {audio_path}: {audio_seq.shape}")

    windows = build_audio_windows_for_sequence(audio_seq, cfg)
    tensor = torch.from_numpy(windows).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        score = outputs["score"].detach().cpu().numpy().astype(np.float32)

    run_dir = args.output_dir if args.output_dir.is_absolute() else RUN_ROOT / args.output_dir
    run_dir = run_dir / audio_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "pred_teeth_scalar.npy"
    np.save(out_path, score)

    print(f"checkpoint={ckpt_path}")
    print(f"audio={audio_path}")
    print(f"frames={score.shape[0]}")
    print(f"teeth_scalar_output={out_path}")
    print(f"teeth_min={float(score.min()):.6f} teeth_max={float(score.max()):.6f} teeth_mean={float(score.mean()):.6f}")


if __name__ == "__main__":
    main()
