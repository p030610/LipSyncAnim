import argparse
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import Wav2Vec2Model, Wav2Vec2Processor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "facebook/wav2vec2-base"
TARGET_SR = 16000
LAYER_INDEX = 6


def normalize_filename(filename: str) -> str:
    return re.sub(r"\d+", lambda m: str(int(m.group(0))), filename)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract wav2vec2-base layer6 features.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data/raw/audio",
        help="Directory containing speaker folders like P1_16khz, or used with --input-wav for a single file.",
    )
    parser.add_argument(
        "--feat-root",
        type=Path,
        default=PROJECT_ROOT / "data/processed/features_layer6",
        help="Output feature root.",
    )
    parser.add_argument(
        "--input-wav",
        type=Path,
        default=None,
        help="Optional single wav file to extract.",
    )
    parser.add_argument(
        "--output-npy",
        type=Path,
        default=None,
        help="Optional explicit output path for --input-wav mode.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only load model files from local HuggingFace cache.",
    )
    return parser.parse_args()


def load_model(local_files_only: bool) -> tuple[Wav2Vec2Processor, Wav2Vec2Model, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID, local_files_only=local_files_only)
    model = Wav2Vec2Model.from_pretrained(MODEL_ID, local_files_only=local_files_only)
    model.to(device)
    model.eval()
    return processor, model, device


def extract_feature(
    wav_path: Path,
    save_path: Path,
    processor: Wav2Vec2Processor,
    model: Wav2Vec2Model,
    device: torch.device,
) -> None:
    speech, sr = sf.read(wav_path)
    if sr != TARGET_SR:
        raise ValueError(f"Sample rate mismatch: {wav_path} ({sr} != {TARGET_SR})")
    if speech.ndim == 2:
        speech = speech.mean(axis=1)

    inputs = processor(speech, sampling_rate=sr, return_tensors="pt")
    with torch.no_grad():
        outputs = model(
            inputs.input_values.to(device),
            output_hidden_states=True,
            return_dict=True,
        )
        feat = outputs.hidden_states[LAYER_INDEX].squeeze(0).cpu().numpy().astype(np.float32)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path, feat)

    del speech, inputs, outputs, feat
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_single(
    wav_path: Path,
    output_npy: Path | None,
    feat_root: Path,
    processor: Wav2Vec2Processor,
    model: Wav2Vec2Model,
    device: torch.device,
) -> None:
    wav_path = wav_path if wav_path.is_absolute() else PROJECT_ROOT / wav_path
    if output_npy is None:
        save_path = feat_root / f"{normalize_filename(wav_path.stem)}_c.npy"
    else:
        save_path = output_npy if output_npy.is_absolute() else PROJECT_ROOT / output_npy
    extract_feature(wav_path, save_path, processor, model, device)
    print(f"Saved: {save_path}")


def run_batch(
    data_root: Path,
    feat_root: Path,
    processor: Wav2Vec2Processor,
    model: Wav2Vec2Model,
    device: torch.device,
) -> None:
    px_folders = sorted([d for d in data_root.iterdir() if d.is_dir() and d.name.startswith("P") and d.name.endswith("_16khz")])
    if not px_folders:
        print(f"Warning: no folders matching P*_16khz found in {data_root}")
        return

    for px_dir in px_folders:
        out_dir = feat_root / px_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_files = sorted(px_dir.glob("*.wav"))
        print(f"\n>>> Processing folder {px_dir.name}: {len(wav_files)} audio files")
        for wav_path in tqdm(wav_files, desc=f"Progress {px_dir.name}"):
            clean_name = normalize_filename(wav_path.stem)
            save_path = out_dir / f"{clean_name}_c.npy"
            try:
                extract_feature(wav_path, save_path, processor, model, device)
            except Exception as exc:
                print(f"Skipping {wav_path.name}: {exc}")


def main() -> None:
    args = parse_args()
    data_root = args.data_root if args.data_root.is_absolute() else PROJECT_ROOT / args.data_root
    feat_root = args.feat_root if args.feat_root.is_absolute() else PROJECT_ROOT / args.feat_root
    processor, model, device = load_model(local_files_only=args.local_files_only)

    if args.input_wav is not None:
        run_single(args.input_wav, args.output_npy, feat_root, processor, model, device)
        return

    run_batch(data_root, feat_root, processor, model, device)
    print(f"\n[Done] Layer-{LAYER_INDEX} features have been saved to: {feat_root}")


if __name__ == "__main__":
    main()
