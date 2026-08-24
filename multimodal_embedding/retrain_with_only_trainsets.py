import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_embedding.roi_av_utils import clip_membership, load_or_create_clip_split


DEFAULT_SUFFIX = "with_only_trainsets"
ALL_STAGES = (
    "prepare_subset",
    "visual_teacher",
    "cross_modal",
    "roi_ae",
    "audio_to_geometry",
    "geometry_to_rgb",
)


@dataclass
class Config:
    split_path: Path = PROJECT_ROOT / "data/splits/roi_av_clip_split_v1.json"
    landmark_root: Path = PROJECT_ROOT / "data/processed/landmarks_final_fix"
    image_landmark_root: Path = PROJECT_ROOT / "data/processed/image_landmarks"
    suffix: str = DEFAULT_SUFFIX
    link_mode: str = "hardlink"
    stages: tuple[str, ...] = ALL_STAGES
    python_exe: Path = Path(sys.executable)
    logs_dir: Path = PROJECT_ROOT / "outputs/retrain_logs"
    visual_teacher_epochs: int = 500
    visual_teacher_batch_size: int = 2048
    visual_teacher_num_workers: int = 8
    visual_teacher_k: int = 64
    cross_modal_batch_size: int = 64
    roi_ae_batch_size: int = 128
    roi_ae_epochs: int = 80
    stage1_batch_size: int = 32
    stage1_epochs: int = 100
    stage1_sequence_length: int = 11
    stage2_batch_size: int = 24
    stage2_sequence_length: int = 5
    stage2_fit_fuser_epochs: int = 60
    stage2_joint_decoder_epochs: int = 20

    @property
    def train_only_landmark_root(self) -> Path:
        return PROJECT_ROOT / f"data/processed/landmarks_final_fix_{self.suffix}"

    @property
    def train_only_image_landmark_root(self) -> Path:
        return PROJECT_ROOT / f"data/processed/image_landmarks_{self.suffix}"

    @property
    def train_only_teacher_root(self) -> Path:
        return PROJECT_ROOT / f"data/processed/moco_landmark_out_teeth_overfit_k_64_{self.suffix}"

    @property
    def cross_modal_ckpt_dir(self) -> Path:
        return PROJECT_ROOT / f"checkpoints/collab_v23_viseme_teacher_{self.suffix}"

    @property
    def roi_ae_ckpt_dir(self) -> Path:
        return PROJECT_ROOT / f"checkpoints/roi_rgb_ae_v1_{self.suffix}"

    @property
    def roi_ae_preview_dir(self) -> Path:
        return PROJECT_ROOT / f"outputs/roi_rgb_ae_v1_{self.suffix}"

    @property
    def stage1_ckpt_dir(self) -> Path:
        return PROJECT_ROOT / f"checkpoints/audio_to_landmark_teeth_v2_temporal_{self.suffix}"

    @property
    def stage1_preview_dir(self) -> Path:
        return PROJECT_ROOT / f"outputs/audio_to_landmark_teeth_v2_temporal_{self.suffix}"

    @property
    def stage2_ckpt_dir(self) -> Path:
        return PROJECT_ROOT / f"checkpoints/landmark_ref_to_rgb_roi_v2_temporal_{self.suffix}"

    @property
    def stage2_preview_dir(self) -> Path:
        return PROJECT_ROOT / f"outputs/landmark_ref_to_rgb_roi_v2_temporal_{self.suffix}"


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Retrain the full multimodal pipeline using train-only sets and suffixed output folders.")
    parser.add_argument("--split-path", type=Path, default=Config.split_path)
    parser.add_argument("--landmark-root", type=Path, default=Config.landmark_root)
    parser.add_argument("--image-landmark-root", type=Path, default=Config.image_landmark_root)
    parser.add_argument("--suffix", type=str, default=Config.suffix)
    parser.add_argument("--link-mode", choices=["hardlink", "copy"], default=Config.link_mode)
    parser.add_argument("--stages", nargs="+", choices=ALL_STAGES, default=list(ALL_STAGES))
    parser.add_argument("--python-exe", type=Path, default=Path(sys.executable))
    parser.add_argument("--logs-dir", type=Path, default=Config.logs_dir)
    parser.add_argument("--visual-teacher-epochs", type=int, default=Config.visual_teacher_epochs)
    parser.add_argument("--visual-teacher-batch-size", type=int, default=Config.visual_teacher_batch_size)
    parser.add_argument("--visual-teacher-num-workers", type=int, default=Config.visual_teacher_num_workers)
    parser.add_argument("--visual-teacher-k", type=int, default=Config.visual_teacher_k)
    parser.add_argument("--cross-modal-batch-size", type=int, default=Config.cross_modal_batch_size)
    parser.add_argument("--roi-ae-batch-size", type=int, default=Config.roi_ae_batch_size)
    parser.add_argument("--roi-ae-epochs", type=int, default=Config.roi_ae_epochs)
    parser.add_argument("--stage1-batch-size", type=int, default=Config.stage1_batch_size)
    parser.add_argument("--stage1-epochs", type=int, default=Config.stage1_epochs)
    parser.add_argument("--stage1-sequence-length", type=int, default=Config.stage1_sequence_length)
    parser.add_argument("--stage2-batch-size", type=int, default=Config.stage2_batch_size)
    parser.add_argument("--stage2-sequence-length", type=int, default=Config.stage2_sequence_length)
    parser.add_argument("--stage2-fit-fuser-epochs", type=int, default=Config.stage2_fit_fuser_epochs)
    parser.add_argument("--stage2-joint-decoder-epochs", type=int, default=Config.stage2_joint_decoder_epochs)
    args = parser.parse_args()
    return Config(
        split_path=args.split_path,
        landmark_root=args.landmark_root,
        image_landmark_root=args.image_landmark_root,
        suffix=args.suffix,
        link_mode=args.link_mode,
        stages=tuple(args.stages),
        python_exe=args.python_exe,
        logs_dir=args.logs_dir,
        visual_teacher_epochs=args.visual_teacher_epochs,
        visual_teacher_batch_size=args.visual_teacher_batch_size,
        visual_teacher_num_workers=args.visual_teacher_num_workers,
        visual_teacher_k=args.visual_teacher_k,
        cross_modal_batch_size=args.cross_modal_batch_size,
        roi_ae_batch_size=args.roi_ae_batch_size,
        roi_ae_epochs=args.roi_ae_epochs,
        stage1_batch_size=args.stage1_batch_size,
        stage1_epochs=args.stage1_epochs,
        stage1_sequence_length=args.stage1_sequence_length,
        stage2_batch_size=args.stage2_batch_size,
        stage2_sequence_length=args.stage2_sequence_length,
        stage2_fit_fuser_epochs=args.stage2_fit_fuser_epochs,
        stage2_joint_decoder_epochs=args.stage2_joint_decoder_epochs,
    )


def ensure_not_exists(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing path: {path}")


def link_or_copy_file(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def iter_train_clip_dirs(source_root: Path, train_clips: Sequence[str]) -> Iterable[tuple[Path, Path]]:
    for clip in train_clips:
        src_dir = source_root / clip
        if src_dir.exists():
            yield src_dir, Path(clip)


def materialize_subset(source_root: Path, target_root: Path, train_clips: Sequence[str], link_mode: str) -> dict:
    if target_root.exists():
        summary_path = target_root / "_subset_summary.json"
        if summary_path.exists():
            return json.loads(summary_path.read_text(encoding="utf-8"))
        raise FileExistsError(f"Subset target already exists without summary metadata: {target_root}")
    total_files = 0
    found_dirs = 0
    missing_dirs = []
    for clip in train_clips:
        src_dir = source_root / clip
        if not src_dir.exists():
            missing_dirs.append(clip)
            continue
        found_dirs += 1
        for src_path in src_dir.rglob("*"):
            if not src_path.is_file():
                continue
            rel = src_path.relative_to(source_root)
            dst_path = target_root / rel
            link_or_copy_file(src_path, dst_path, link_mode)
            total_files += 1
    summary = {
        "source_root": str(source_root),
        "target_root": str(target_root),
        "link_mode": link_mode,
        "clip_count_requested": len(train_clips),
        "clip_dirs_found": found_dirs,
        "total_files": total_files,
        "missing_dirs": missing_dirs,
    }
    target_root.mkdir(parents=True, exist_ok=True)
    (target_root / "_subset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_subprocess(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] {' '.join(command)}")
    print(f"[log] {log_path}")
    with log_path.open("w", encoding="utf-8") as log_fp:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            text=True,
        )
        ret = process.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed with exit code {ret}. See log: {log_path}")


def run_visual_teacher(cfg: Config, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.train_only_teacher_root.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fp:
        log_fp.write(f"config={json.dumps(asdict(cfg), default=str, indent=2)}\n")
        log_fp.flush()
        image_embedding_dir = PROJECT_ROOT / "multimodal_embedding/image_embedding"
        if str(image_embedding_dir) not in sys.path:
            sys.path.insert(0, str(image_embedding_dir))
        from multimodal_embedding.image_embedding import cluster_landmark_moco_overfit as base

        mcfg = base.CFG()
        mcfg.npy_root = str(cfg.train_only_landmark_root)
        mcfg.img_root = str(cfg.train_only_image_landmark_root)
        mcfg.out_root = str(cfg.train_only_teacher_root)
        mcfg.epochs = int(cfg.visual_teacher_epochs)
        mcfg.batch_size = int(cfg.visual_teacher_batch_size)
        mcfg.num_workers = int(cfg.visual_teacher_num_workers)
        mcfg.k = int(cfg.visual_teacher_k)
        mcfg.input_dim = 81 if mcfg.use_teeth else 80

        old_stdout, old_stderr = sys.stdout, sys.stderr
        try:
            sys.stdout = log_fp
            sys.stderr = log_fp
            print("[run] visual teacher retraining")
            print(f"[cfg] npy_root={mcfg.npy_root}")
            print(f"[cfg] img_root={mcfg.img_root}")
            print(f"[cfg] out_root={mcfg.out_root}")
            print(f"[cfg] epochs={mcfg.epochs} batch_size={mcfg.batch_size} num_workers={mcfg.num_workers} k={mcfg.k}")
            print(f"[cfg] existing_out_root_items={len(list(Path(mcfg.out_root).glob('*')))}")
            base.train_moco_landmark(mcfg)
            base.save_cluster_images(mcfg)
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


def main() -> None:
    cfg = parse_args()
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)

    split = load_or_create_clip_split(
        roi_root=PROJECT_ROOT / "data/processed/Image",
        split_path=cfg.split_path,
        seed=42,
        val_ratio=0.1,
        test_ratio=0.15,
        overwrite=False,
    )
    train_clips = sorted(clip_membership(split, "train"))
    print(f"Train clips: {len(train_clips)}")
    print(f"Suffix: {cfg.suffix}")

    if "prepare_subset" in cfg.stages:
        print("Preparing train-only visual subsets...")
        landmark_summary = materialize_subset(cfg.landmark_root, cfg.train_only_landmark_root, train_clips, cfg.link_mode)
        image_summary = materialize_subset(cfg.image_landmark_root, cfg.train_only_image_landmark_root, train_clips, cfg.link_mode)
        print(f"Landmark subset files: {landmark_summary['total_files']}")
        print(f"Image landmark subset files: {image_summary['total_files']}")

    if "visual_teacher" in cfg.stages:
        run_visual_teacher(cfg, cfg.logs_dir / f"visual_teacher_{cfg.suffix}.log")

    teacher_label_path = cfg.train_only_teacher_root / "final_all_labels.npy"
    teacher_embed_path = cfg.train_only_teacher_root / "final_all_embeds.npy"

    if "cross_modal" in cfg.stages:
        run_subprocess(
            [
                str(cfg.python_exe),
                str(PROJECT_ROOT / "multimodal_embedding/train_cluster_v8_viseme_teacher.py"),
                "--teacher-label-path",
                str(teacher_label_path),
                "--teacher-embed-path",
                str(teacher_embed_path),
                "--ckpt-dir",
                str(cfg.cross_modal_ckpt_dir),
                "--batch-size",
                str(cfg.cross_modal_batch_size),
            ],
            cfg.logs_dir / f"cross_modal_{cfg.suffix}.log",
        )

    if "roi_ae" in cfg.stages:
        run_subprocess(
            [
                str(cfg.python_exe),
                str(PROJECT_ROOT / "multimodal_embedding/train_rgb_roi_autoencoder.py"),
                "--teacher-label-path",
                str(teacher_label_path),
                "--teacher-embed-path",
                str(teacher_embed_path),
                "--ckpt-dir",
                str(cfg.roi_ae_ckpt_dir),
                "--preview-dir",
                str(cfg.roi_ae_preview_dir),
                "--batch-size",
                str(cfg.roi_ae_batch_size),
                "--epochs",
                str(cfg.roi_ae_epochs),
            ],
            cfg.logs_dir / f"roi_ae_{cfg.suffix}.log",
        )

    if "audio_to_geometry" in cfg.stages:
        run_subprocess(
            [
                str(cfg.python_exe),
                str(PROJECT_ROOT / "multimodal_embedding/train_audio_to_landmark_teeth.py"),
                "--teacher-label-path",
                str(teacher_label_path),
                "--teacher-embed-path",
                str(teacher_embed_path),
                "--ckpt-dir",
                str(cfg.stage1_ckpt_dir),
                "--preview-dir",
                str(cfg.stage1_preview_dir),
                "--batch-size",
                str(cfg.stage1_batch_size),
                "--sequence-length",
                str(cfg.stage1_sequence_length),
                "--epochs",
                str(cfg.stage1_epochs),
            ],
            cfg.logs_dir / f"audio_to_geometry_{cfg.suffix}.log",
        )

    if "geometry_to_rgb" in cfg.stages:
        run_subprocess(
            [
                str(cfg.python_exe),
                str(PROJECT_ROOT / "multimodal_embedding/train_landmark_ref_to_rgb_roi.py"),
                "--roi-ae-checkpoint",
                str(cfg.roi_ae_ckpt_dir / "checkpoint_best.pth"),
                "--ckpt-dir",
                str(cfg.stage2_ckpt_dir),
                "--preview-dir",
                str(cfg.stage2_preview_dir),
                "--batch-size",
                str(cfg.stage2_batch_size),
                "--sequence-length",
                str(cfg.stage2_sequence_length),
                "--fit-fuser-epochs",
                str(cfg.stage2_fit_fuser_epochs),
                "--joint-decoder-epochs",
                str(cfg.stage2_joint_decoder_epochs),
            ],
            cfg.logs_dir / f"geometry_to_rgb_{cfg.suffix}.log",
        )

    summary = {
        **asdict(cfg),
        "train_only_landmark_root": str(cfg.train_only_landmark_root),
        "train_only_image_landmark_root": str(cfg.train_only_image_landmark_root),
        "train_only_teacher_root": str(cfg.train_only_teacher_root),
        "cross_modal_ckpt_dir": str(cfg.cross_modal_ckpt_dir),
        "roi_ae_ckpt_dir": str(cfg.roi_ae_ckpt_dir),
        "roi_ae_preview_dir": str(cfg.roi_ae_preview_dir),
        "stage1_ckpt_dir": str(cfg.stage1_ckpt_dir),
        "stage1_preview_dir": str(cfg.stage1_preview_dir),
        "stage2_ckpt_dir": str(cfg.stage2_ckpt_dir),
        "stage2_preview_dir": str(cfg.stage2_preview_dir),
        "train_clip_count": len(train_clips),
    }
    summary_path = cfg.logs_dir / f"retrain_summary_{cfg.suffix}.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
