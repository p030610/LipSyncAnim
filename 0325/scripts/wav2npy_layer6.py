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
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device. Use cpu when the display GPU is busy.",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=4.0,
        help="Process long audio in bounded chunks; 0 restores whole-file mode.",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=0.4,
        help="Context retained around each chunk core before feature stitching.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract features even when a valid [T, 768] NPY already exists.",
    )
    return parser.parse_args()


def load_model(
    local_files_only: bool,
    requested_device: str = "auto",
) -> tuple[Wav2Vec2Processor, Wav2Vec2Model, torch.device]:
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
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
    chunk_seconds: float = 4.0,
    overlap_seconds: float = 0.4,
) -> None:
    speech, sr = sf.read(wav_path)
    if sr != TARGET_SR:
        raise ValueError(f"Sample rate mismatch: {wav_path} ({sr} != {TARGET_SR})")
    if speech.ndim == 2:
        speech = speech.mean(axis=1)

    def infer_chunk(chunk: np.ndarray) -> np.ndarray:
        inputs = processor(chunk, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(
                inputs.input_values.to(device),
                output_hidden_states=True,
                return_dict=True,
            )
            feature = (
                outputs.hidden_states[LAYER_INDEX]
                .squeeze(0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        del inputs, outputs
        return feature

    chunk_samples = int(round(float(chunk_seconds) * sr))
    overlap_samples = int(round(float(overlap_seconds) * sr))
    if chunk_samples <= 0 or len(speech) <= chunk_samples:
        feat = infer_chunk(speech)
    else:
        if overlap_samples < 0 or overlap_samples * 2 >= chunk_samples:
            raise ValueError(
                "overlap_seconds must be non-negative and less than half "
                "of chunk_seconds"
            )
        core_samples = chunk_samples - 2 * overlap_samples
        stitched: list[np.ndarray] = []
        core_starts = range(0, len(speech), core_samples)
        for core_start in tqdm(
            core_starts,
            total=int(np.ceil(len(speech) / core_samples)),
            desc=f"wav2vec chunks {wav_path.name}",
            leave=False,
        ):
            core_end = min(core_start + core_samples, len(speech))
            input_start = max(0, core_start - overlap_samples)
            input_end = min(len(speech), core_end + overlap_samples)
            chunk_feature = infer_chunk(speech[input_start:input_end])
            # wav2vec2-base has a 400-sample receptive field and a 320-sample
            # output stride. Select by global feature-center positions so
            # overlap stitching preserves the original 50 Hz timeline.
            centers = (
                float(input_start)
                + 199.5
                + np.arange(len(chunk_feature), dtype=np.float64) * 320.0
            )
            keep = (centers >= float(core_start)) & (
                centers < float(core_end)
            )
            stitched.append(chunk_feature[keep])
        feat = np.concatenate(stitched, axis=0)
        expected_length = int(
            model._get_feat_extract_output_lengths(
                torch.tensor([len(speech)], dtype=torch.long)
            )[0]
        )
        if len(feat) > expected_length:
            feat = feat[:expected_length]
        elif len(feat) < expected_length:
            if len(feat) == 0:
                raise RuntimeError(f"No wav2vec features extracted from {wav_path}")
            feat = np.pad(
                feat,
                ((0, expected_length - len(feat)), (0, 0)),
                mode="edge",
            )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path, feat)

    del speech, feat
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_single(
    wav_path: Path,
    output_npy: Path | None,
    feat_root: Path,
    processor: Wav2Vec2Processor,
    model: Wav2Vec2Model,
    device: torch.device,
    chunk_seconds: float,
    overlap_seconds: float,
) -> None:
    wav_path = wav_path if wav_path.is_absolute() else PROJECT_ROOT / wav_path
    if output_npy is None:
        save_path = feat_root / f"{normalize_filename(wav_path.stem)}_c.npy"
    else:
        save_path = output_npy if output_npy.is_absolute() else PROJECT_ROOT / output_npy
    extract_feature(
        wav_path,
        save_path,
        processor,
        model,
        device,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
    )
    print(f"Saved: {save_path}")


def run_batch(
    data_root: Path,
    feat_root: Path,
    processor: Wav2Vec2Processor,
    model: Wav2Vec2Model,
    device: torch.device,
    chunk_seconds: float,
    overlap_seconds: float,
    overwrite: bool = False,
) -> None:
    speaker_folders = sorted(
        d for d in data_root.iterdir()
        if d.is_dir() and d.name.lower().endswith("_16khz")
    )
    if not speaker_folders:
        print(f"Warning: no folders matching *_16khz found in {data_root}")
        return

    extracted = 0
    skipped = 0
    failed = 0
    for speaker_dir in speaker_folders:
        out_dir = feat_root / speaker_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_files = sorted(speaker_dir.glob("*.wav"))
        print(f"\n>>> Processing folder {speaker_dir.name}: {len(wav_files)} audio files")
        for wav_path in tqdm(wav_files, desc=f"Progress {speaker_dir.name}"):
            clean_name = normalize_filename(wav_path.stem)
            save_path = out_dir / f"{clean_name}_c.npy"
            if save_path.exists() and not overwrite:
                try:
                    existing = np.load(save_path, mmap_mode="r")
                    if (
                        existing.ndim == 2
                        and existing.shape[0] > 0
                        and existing.shape[1] == 768
                        and existing.dtype == np.float32
                    ):
                        skipped += 1
                        continue
                except Exception:
                    pass
            try:
                extract_feature(
                    wav_path,
                    save_path,
                    processor,
                    model,
                    device,
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=overlap_seconds,
                )
                extracted += 1
            except Exception as exc:
                failed += 1
                print(f"Skipping {wav_path.name}: {exc}")
    print(
        f"\nFeature summary: extracted={extracted}, "
        f"skipped={skipped}, failed={failed}"
    )


def main() -> None:
    args = parse_args()
    data_root = args.data_root if args.data_root.is_absolute() else PROJECT_ROOT / args.data_root
    feat_root = args.feat_root if args.feat_root.is_absolute() else PROJECT_ROOT / args.feat_root
    processor, model, device = load_model(
        local_files_only=args.local_files_only,
        requested_device=args.device,
    )

    if args.input_wav is not None:
        run_single(
            args.input_wav,
            args.output_npy,
            feat_root,
            processor,
            model,
            device,
            args.chunk_seconds,
            args.overlap_seconds,
        )
        return

    run_batch(
        data_root,
        feat_root,
        processor,
        model,
        device,
        args.chunk_seconds,
        args.overlap_seconds,
        overwrite=args.overwrite,
    )
    print(f"\n[Done] Layer-{LAYER_INDEX} features have been saved to: {feat_root}")


if __name__ == "__main__":
    main()
