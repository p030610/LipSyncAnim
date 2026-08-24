from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hdtf_pipeline.frontal2d import CanonicalFacePoseEstimator, interpolate_rotations  # noqa: E402
from hdtf_pipeline.metadata import load_manifest  # noqa: E402
from hdtf_pipeline.prepare import (  # noqa: E402
    FaceMeshDetector,
    _estimate_pose6,
    _face_affine,
    _interpolate_landmarks,
    _stable_face_square,
    _transform_points,
    _warp_face,
)
from lower_face_generator.geometry import LOWER_FACE_INDICES  # noqa: E402
from lower_face_generator.preprocess import (  # noqa: E402
    build_crop_masks,
    fit_stable_lower_face_crop,
    frame_geometry_contract,
    transform_points,
    warp_lower_face,
    write_contract_json,
)
from voxceleb2_pipeline.prepare import (  # noqa: E402
    _detect_target_face,
    load_available_clips,
    parse_track,
)


DEFAULT_MODEL = PROJECT_ROOT / "0325" / "checkpoints" / "mediapipe" / "face_landmarker.task"


@dataclass(frozen=True)
class ClipRecord:
    domain: str
    clip_id: str
    identity: str
    split: str
    video_path: Path
    crop_ratio: float
    track_path: Path | None = None
    expected_frames: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the mixed HDTF/VoxCeleb2 broad lower-face completion dataset V2."
    )
    parser.add_argument("--domain", choices=("hdtf", "voxceleb2"), required=True)
    parser.add_argument("--output-root", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2"))
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--frame-progress-every",
        type=int,
        default=250,
        help="Print each worker's detection/write progress every N frames; 0 disables it.",
    )
    parser.add_argument(
        "--global-frame-total",
        type=int,
        default=0,
        help="Total frames across the complete multi-domain build.",
    )
    parser.add_argument(
        "--global-frame-offset",
        type=int,
        default=0,
        help="Frames belonging to domains completed before this invocation.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--face-landmarker-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--hdtf-manifest", type=Path, default=Path(r"D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl"))
    parser.add_argument("--hdtf-video-root", type=Path, default=Path(r"D:\LipSyncAnim_HDTF\clips_cfr25"))
    parser.add_argument("--hdtf-split", type=Path, default=Path(r"C:\LipSyncAnim_HDTF_ProbeData\splits\hdtf_identity_split_v1.json"))
    parser.add_argument("--vox-root", type=Path, default=Path(r"C:\LipSyncAnim_VoxCeleb2_Work"))
    return parser.parse_args()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _split_lookup(path: Path) -> dict[str, str]:
    payload = _read_json(path)
    lookup: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for clip_id in payload[split]:
            if clip_id in lookup:
                raise ValueError(f"Clip occurs in multiple splits: {clip_id}")
            lookup[str(clip_id)] = split
    return lookup


def load_records(args: argparse.Namespace) -> list[ClipRecord]:
    if args.domain == "hdtf":
        lookup = _split_lookup(args.hdtf_split)
        records = [
            ClipRecord(
                domain="hdtf",
                clip_id=clip.clip_id,
                identity=clip.identity,
                split=lookup[clip.clip_id],
                video_path=args.hdtf_video_root / f"{clip.clip_id}.mp4",
                crop_ratio=float(clip.crop_ratio),
            )
            for clip in load_manifest(args.hdtf_manifest)
            if clip.clip_id in lookup
            and (args.hdtf_video_root / f"{clip.clip_id}.mp4").is_file()
        ]
    else:
        split_path = args.vox_root / "splits" / "voxceleb2_identity_split_v1.json"
        lookup = _split_lookup(split_path)
        records = [
            ClipRecord(
                domain="voxceleb2",
                clip_id=clip.clip_id,
                identity=clip.identity,
                split=lookup[clip.clip_id],
                video_path=clip.source_path,
                crop_ratio=1.20,
                track_path=clip.track_path,
                expected_frames=clip.frame_count,
            )
            for clip in load_available_clips(args.vox_root)
            if clip.clip_id in lookup
        ]
    records.sort(key=lambda value: (value.split, value.identity, value.clip_id))
    if args.split != "all":
        records = [record for record in records if record.split == args.split]
    if args.max_clips > 0:
        records = records[: args.max_clips]
    return records


_DETECTOR: FaceMeshDetector | None = None
_POSE_ESTIMATOR: CanonicalFacePoseEstimator | None = None
_OUTPUT_ROOT: Path | None = None
_MAX_FRAMES = 0
_JPEG_QUALITY = 95
_OVERWRITE = False
_FRAME_PROGRESS_EVERY = 250
_PROGRESS_QUEUE = None


def _worker_init(
    model: str,
    output_root: str,
    max_frames: int,
    jpeg_quality: int,
    overwrite: bool,
    frame_progress_every: int,
    progress_queue,
) -> None:
    global _DETECTOR, _POSE_ESTIMATOR, _OUTPUT_ROOT, _MAX_FRAMES
    global _JPEG_QUALITY, _OVERWRITE, _FRAME_PROGRESS_EVERY, _PROGRESS_QUEUE
    cv2.setNumThreads(1)
    _DETECTOR = FaceMeshDetector(Path(model))
    _POSE_ESTIMATOR = CanonicalFacePoseEstimator(Path(model))
    _OUTPUT_ROOT = Path(output_root)
    _MAX_FRAMES = int(max_frames)
    _JPEG_QUALITY = int(jpeg_quality)
    _OVERWRITE = bool(overwrite)
    _FRAME_PROGRESS_EVERY = max(0, int(frame_progress_every))
    _PROGRESS_QUEUE = progress_queue


def _progress_message(message: str) -> None:
    if _PROGRESS_QUEUE is None:
        print(message, flush=True)
    else:
        _PROGRESS_QUEUE.put(("message", message))


def _frame_progress(record: ClipRecord, phase: str, completed: int, total: int) -> None:
    if _FRAME_PROGRESS_EVERY <= 0:
        return
    if completed == total or completed % _FRAME_PROGRESS_EVERY == 0:
        event = (
            "frame", record.domain, record.split, record.clip_id,
            phase, int(completed), int(total),
        )
        if _PROGRESS_QUEUE is None:
            percent = 100.0 * completed / max(total, 1)
            print(
                f"[{record.domain}/{record.split}] {record.clip_id} "
                f"{phase}: {completed:,}/{total:,} ({percent:5.1f}%)",
                flush=True,
            )
        else:
            _PROGRESS_QUEUE.put(event)


def _detect(record: ClipRecord) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, float, tuple[int, int]]:
    assert _DETECTOR is not None and _POSE_ESTIMATOR is not None
    capture = cv2.VideoCapture(str(record.video_path))
    if not capture.isOpened():
        raise FileNotFoundError(record.video_path)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_shape = (
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
    )
    track_rows = None
    if record.track_path is not None:
        track_rows = parse_track(record.track_path)["frames"]
    requested = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if track_rows is not None:
        requested = min(requested, len(track_rows))
    if record.expected_frames > 0:
        requested = min(requested, record.expected_frames)
    if _MAX_FRAMES > 0:
        requested = min(requested, _MAX_FRAMES)
    detected: list[np.ndarray | None] = []
    rotations: list[np.ndarray | None] = []
    for index in range(requested):
        ok, frame = capture.read()
        if not ok:
            break
        if track_rows is None:
            points = _DETECTOR.detect(frame)
        else:
            points = _detect_target_face(_DETECTOR, frame, track_rows[index], 1.2)
        detected.append(points)
        rotations.append(None if points is None else _POSE_ESTIMATOR.estimate(points))
        _frame_progress(record, "detect", index + 1, requested)
    capture.release()
    if not detected:
        raise RuntimeError("No frames decoded")
    landmarks, valid, missing = _interpolate_landmarks(detected)
    rotation_values, rotation_valid, rotation_missing = interpolate_rotations(rotations)
    return landmarks, valid, rotation_values, rotation_valid, missing, rotation_missing, fps, frame_shape


def _write_qa(path: Path, target: np.ndarray, masked: np.ndarray, masks: dict[str, np.ndarray]) -> None:
    overlay = target.copy()
    edit = masks["edit"] > 0
    overlay[edit] = (0.45 * overlay[edit] + 0.55 * np.asarray([40, 40, 230])).astype(np.uint8)
    mask_rgb = np.stack([masks["ring"], masks["motion"], masks["lip_oral"]], axis=2)
    panel = np.concatenate([target, masked, overlay, mask_rgb], axis=1)
    cv2.imwrite(str(path), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 94])


def _process(record: ClipRecord) -> dict:
    assert _OUTPUT_ROOT is not None
    output = _OUTPUT_ROOT / record.domain / record.split / record.identity / record.clip_id
    marker = output / "_COMPLETE.json"
    if marker.exists() and not _OVERWRITE:
        return _read_json(marker)
    _progress_message(
        f"[{record.domain}/{record.split}] {record.clip_id} START "
        f"({record.video_path.name})"
    )
    output.mkdir(parents=True, exist_ok=True)
    crops = output / "crops"
    crops.mkdir(exist_ok=True)

    landmarks, valid, rotations, rotation_valid, missing, rotation_missing, fps, frame_shape = _detect(record)
    face_box = _stable_face_square(landmarks, valid, record.crop_ratio)
    face_affine = _face_affine(face_box, 512)
    face_landmarks = np.stack([_transform_points(value, face_affine) for value in landmarks])
    lower_crop = fit_stable_lower_face_crop(face_landmarks, valid)
    write_contract_json(output / "contract.json", lower_crop)
    contract_path = output / "contract.json"
    contract_row = _read_json(contract_path)
    contract_row.update(
        {
            "version": "lower_face_completion_dataset_v2",
            "training_hole": "anatomical_nose_excluded",
            "source_policy": "zero_entire_edit_mask_at_load_time",
            "target_policy": "untouched_lower_face_rgb",
        }
    )
    contract_path.write_text(json.dumps(contract_row, indent=2) + "\n", encoding="utf-8")

    canonical, projections, face_points, crop_points, poses = [], [], [], [], []
    reprojection, coverage, edit_fraction = [], [], []
    capture = cv2.VideoCapture(str(record.video_path))
    qa_indices = set(np.linspace(0, len(landmarks) - 1, min(6, len(landmarks))).round().astype(int).tolist())
    qa_rows = []
    for index in range(len(landmarks)):
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"Decode stopped at {index}/{len(landmarks)}")
        face, _ = _warp_face(frame, face_box, 512)
        target = warp_lower_face(face, lower_crop)
        contract = frame_geometry_contract(landmarks[index], rotations[index], face_affine)
        direct_face = face_landmarks[index, np.asarray(LOWER_FACE_INDICES), :2]
        direct_crop = transform_points(direct_face, lower_crop.face_to_crop)
        replay = np.asarray(contract["projected_face_xy"], dtype=np.float32)
        masks = build_crop_masks(face_landmarks[index, :, :2], lower_crop)
        masked = target.copy()
        masked[masks["edit"] > 0] = 0
        stem = f"{record.clip_id}_f{index:06d}.jpg"
        if not cv2.imwrite(str(crops / stem), target, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY]):
            raise RuntimeError(f"Could not write {stem}")
        if index in qa_indices:
            qa_path = output / f"qa_f{index:06d}.jpg"
            _write_qa(qa_path, target, masked, masks)
            qa_rows.append(cv2.imread(str(qa_path)))
        inside = (
            (direct_crop[:, 0] >= 0) & (direct_crop[:, 0] < lower_crop.output_width)
            & (direct_crop[:, 1] >= 0) & (direct_crop[:, 1] < lower_crop.output_height)
        )
        canonical.append(np.asarray(contract["canonical_xyz"], dtype=np.float32))
        projections.append(np.asarray(contract["projection19"], dtype=np.float32))
        face_points.append(direct_face.astype(np.float32))
        crop_points.append(direct_crop.astype(np.float32))
        poses.append(_estimate_pose6(landmarks[index], frame_shape))
        reprojection.append(float(np.sqrt(np.mean((replay - direct_face) ** 2))))
        coverage.append(float(inside.mean()))
        edit_fraction.append(float(np.mean(masks["edit"] > 0)))
        _frame_progress(record, "write", index + 1, len(landmarks))
    capture.release()

    np.save(output / "lower_face_geometry_xyz.npy", np.stack(canonical))
    np.save(output / "lower_face_projection19.npy", np.stack(projections))
    np.save(output / "lower_face_landmarks_face.npy", np.stack(face_points))
    np.save(output / "lower_face_landmarks_crop.npy", np.stack(crop_points))
    np.save(output / "face_landmarks_xy.npy", face_landmarks[:, :, :2].astype(np.float32))
    np.save(output / "face_rotations.npy", rotations.astype(np.float32))
    np.save(output / "pose6.npy", np.stack(poses).astype(np.float32))
    np.save(output / "valid_frames.npy", valid.astype(np.uint8))
    np.save(output / "face_to_crop_affine.npy", lower_crop.face_to_crop)
    np.save(output / "crop_to_face_affine.npy", lower_crop.crop_to_face)
    if qa_rows:
        cv2.imwrite(str(output / "qa_sheet.jpg"), np.concatenate(qa_rows, axis=0))

    if record.domain == "hdtf":
        feature_path = (
            Path(r"C:\LipSyncAnim_HDTF_ProbeData\processed\features_layer6")
            / f"{record.clip_id.rsplit('_', 1)[0]}_16khz"
            / f"{record.clip_id}_c.npy"
        )
    else:
        feature_path = (
            Path(r"C:\LipSyncAnim_VoxCeleb2_Work\processed\features_layer6")
            / f"{record.identity.upper()}_16khz"
            / f"{record.clip_id}_c.npy"
        )
    qa = {
        "detection_at_least_90pct": float(valid.mean()) >= 0.90,
        "missing_run_at_most_10": int(missing) <= 10,
        "reprojection_below_0_5px": float(np.mean(reprojection)) < 0.5,
        "full_landmark_crop_coverage": float(np.min(coverage)) >= 1.0,
        "edit_fraction_between_5_and_75pct": 0.05 <= float(np.mean(edit_fraction)) <= 0.75,
        "audio_features_present": feature_path.is_file(),
    }
    report = {
        "version": "lower_face_completion_dataset_v2",
        "domain": record.domain,
        "clip_id": record.clip_id,
        "identity": record.identity,
        "split": record.split,
        "root": str(output.resolve()),
        "audio_features": str(feature_path.resolve()) if feature_path.is_file() else None,
        "frame_count": len(landmarks),
        "fps": fps,
        "landmark_detection_ratio": float(valid.mean()),
        "rotation_detection_ratio": float(rotation_valid.mean()),
        "max_landmark_missing_run": int(missing),
        "max_rotation_missing_run": int(rotation_missing),
        "reprojection_rmse_mean_px": float(np.mean(reprojection)),
        "reprojection_rmse_max_px": float(np.max(reprojection)),
        "landmark_crop_coverage_min": float(np.min(coverage)),
        "edit_fraction_mean": float(np.mean(edit_fraction)),
        "mask_contract": "entire_face_below_nose_excluding_dilated_nose",
        "qa": qa,
        "qa_pass": all(qa.values()),
    }
    marker.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _progress_message(
        f"[{record.domain}/{record.split}] {record.clip_id} COMPLETE "
        f"frames={len(landmarks):,} qa={report['qa_pass']}"
    )
    return report


def _safe_process(record: ClipRecord) -> dict:
    try:
        return _process(record)
    except Exception as error:
        _progress_message(
            f"[{record.domain}/{record.split}] {record.clip_id} ERROR "
            f"{type(error).__name__}: {error}"
        )
        return {
            "domain": record.domain,
            "clip_id": record.clip_id,
            "identity": record.identity,
            "split": record.split,
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
        }


def _clip_output_root(output_root: Path, record: ClipRecord) -> Path:
    return output_root / record.domain / record.split / record.identity / record.clip_id


def _refresh_qa_policy(report: dict) -> dict:
    """Upgrade completed V2 markers to the current non-destructive QA policy."""

    if report.get("version") != "lower_face_completion_dataset_v2":
        return report
    qa = dict(report.get("qa", {}))
    qa.pop("edit_fraction_between_15_and_75pct", None)
    fraction = float(report.get("edit_fraction_mean", 0.0))
    qa["edit_fraction_between_5_and_75pct"] = 0.05 <= fraction <= 0.75
    report["qa"] = qa
    report["qa_pass"] = all(bool(value) for value in qa.values())
    return report


def _expected_frames(record: ClipRecord, max_frames: int) -> int:
    count = int(record.expected_frames)
    if count <= 0:
        capture = cv2.VideoCapture(str(record.video_path))
        if not capture.isOpened():
            return 0
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
    if max_frames > 0:
        count = min(count, int(max_frames))
    return max(0, count)


def _drain_progress(
    progress_queue,
    active_work: dict[str, int],
    active_written: dict[str, int],
    work_bar: tqdm,
    finalized_bar: tqdm,
) -> None:
    while True:
        try:
            event = progress_queue.get_nowait()
        except Exception:
            return
        if event[0] == "message":
            tqdm.write(str(event[1]))
            continue
        _, domain, split, clip_id, phase, completed, total = event
        key = f"{domain}/{clip_id}"
        previous_work = active_work.get(key, 0)
        current_work = completed if phase == "detect" else total + completed
        if current_work > previous_work:
            work_bar.update(current_work - previous_work)
            active_work[key] = current_work
        if phase == "write":
            previous_written = active_written.get(key, 0)
            if completed > previous_written:
                finalized_bar.update(completed - previous_written)
                active_written[key] = completed
        percent = 100.0 * completed / max(total, 1)
        work_bar.set_postfix_str(
            f"{domain}/{split} {clip_id} {phase} {percent:5.1f}%",
            refresh=False,
        )


def main() -> None:
    args = parse_args()
    if not args.face_landmarker_model.is_file():
        raise FileNotFoundError(args.face_landmarker_model)
    records = load_records(args)
    if not records:
        raise RuntimeError("No matching source clips")
    args.output_root.mkdir(parents=True, exist_ok=True)
    reports = []
    pending_records = []
    completed_frames = 0
    if not args.overwrite:
        for record in records:
            marker = _clip_output_root(args.output_root, record) / "_COMPLETE.json"
            if marker.is_file():
                report = _refresh_qa_policy(_read_json(marker))
                marker.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                reports.append(report)
                completed_frames += int(report.get("frame_count", 0))
            else:
                pending_records.append(record)
    else:
        pending_records = list(records)

    domain_expected_frames = sum(
        _expected_frames(record, args.max_frames) for record in records
    )
    global_total = int(args.global_frame_total) or domain_expected_frames
    global_offset = max(0, int(args.global_frame_offset))
    if global_offset + domain_expected_frames > global_total:
        raise ValueError(
            f"Global frame contract is too small: offset={global_offset}, "
            f"domain={domain_expected_frames}, total={global_total}"
        )
    workers = max(1, int(args.workers))
    if workers == 1:
        _worker_init(
            str(args.face_landmarker_model), str(args.output_root), args.max_frames,
            args.jpeg_quality, args.overwrite, args.frame_progress_every, None,
        )
        for record in tqdm(
            pending_records,
            total=len(records),
            initial=len(reports),
            desc=f"{args.domain} clips",
        ):
            reports.append(_safe_process(record))
    else:
        with mp.Manager() as manager:
            progress_queue = manager.Queue()
            initializer = (
                str(args.face_landmarker_model), str(args.output_root), args.max_frames,
                args.jpeg_quality, args.overwrite, args.frame_progress_every,
                progress_queue,
            )
            initial_global_frames = global_offset + completed_frames
            active_work: dict[str, int] = {}
            active_written: dict[str, int] = {}
            with (
                tqdm(
                    total=global_total,
                    initial=initial_global_frames,
                    desc="ALL DATASET finalized",
                    unit="frame",
                    position=0,
                ) as finalized_bar,
                tqdm(
                    total=global_total * 2,
                    initial=initial_global_frames * 2,
                    desc="ALL DATASET work",
                    unit="step",
                    position=1,
                ) as work_bar,
                tqdm(
                    total=len(records),
                    initial=len(reports),
                    desc=f"{args.domain} clips",
                    unit="clip",
                    position=2,
                ) as clip_bar,
                ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_worker_init,
                    initargs=initializer,
                ) as pool,
            ):
                futures = {pool.submit(_safe_process, record): record for record in pending_records}
                while futures:
                    done, _ = wait(futures, timeout=0.20, return_when=FIRST_COMPLETED)
                    _drain_progress(
                        progress_queue, active_work, active_written,
                        work_bar, finalized_bar,
                    )
                    for future in done:
                        reports.append(future.result())
                        futures.pop(future)
                        clip_bar.update(1)
                _drain_progress(
                    progress_queue, active_work, active_written,
                    work_bar, finalized_bar,
                )

    completed = [row for row in reports if row.get("version") == "lower_face_completion_dataset_v2"]
    successful = [row for row in completed if row.get("qa_pass")]
    manifest = args.output_root / f"manifest_{args.domain}.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for row in sorted(successful, key=lambda value: (value["split"], value["identity"], value["clip_id"])):
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
    summary = {
        "version": "lower_face_completion_dataset_v2",
        "domain": args.domain,
        "requested_clips": len(records),
        "successful_clips": len(successful),
        "qa_rejected_clips": len(completed) - len(successful),
        "failed_clips": len(reports) - len(completed),
        "frames": int(sum(row["frame_count"] for row in successful)),
        "identities": len({row["identity"] for row in successful}),
        "splits": {name: sum(row["split"] == name for row in successful) for name in ("train", "val", "test")},
        "manifest": str(manifest.resolve()),
        "errors": [row for row in reports if row.get("status") == "error"],
    }
    summary_path = args.output_root / f"summary_{args.domain}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    domain_manifests = [args.output_root / f"manifest_{name}.jsonl" for name in ("hdtf", "voxceleb2")]
    if all(path.is_file() for path in domain_manifests):
        rows = []
        for path in domain_manifests:
            rows.extend(line for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        (args.output_root / "manifest_mixed.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
