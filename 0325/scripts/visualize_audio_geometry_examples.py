from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "0325" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pose_aware_roi_generator.rasterizer import (  # noqa: E402
    INNER_LIP_NODES,
    INNER_LIP_ORDER,
    OUTER_LIP_ORDER,
)
from pose_aware_roi_generator.train_audio_geometry_v2 import (  # noqa: E402
    AudioGeometryV2Config,
    CompactAudioGeometryDataset,
    build_model,
)


DEFAULT_CLIPS = (
    "DebFischer0_0",
    "DebbieDingell0_0",
    "JohnBarrasso1_0",
    "Radio36_0",
    "SuzanDelBene_0",
)
OPENING_QUANTILES = (0.10, 0.30, 0.50, 0.70, 0.90)
PANEL_SIZE = 320
HEADER_HEIGHT = 34


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize five held-out audio-to-frontalized-geometry81 "
            "predictions."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"C:\LipSyncAnim_HDTF_ProbeData"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "hdtf_audio_geometry_frontal2d_v2"
        / "checkpoint_best.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "0325"
        / "runs"
        / "hdtf_audio_geometry_frontal2d_v2_examples",
    )
    parser.add_argument(
        "--clip-ids",
        nargs="*",
        default=list(DEFAULT_CLIPS),
    )
    parser.add_argument(
        "--render-video",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=Path(r"D:\LipSyncAnim_HDTF\clips_cfr25"),
    )
    parser.add_argument("--video-seconds", type=float, default=4.0)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--inference-batch-size", type=int, default=256)
    return parser.parse_args()


def put_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float = 0.54,
    color: tuple[int, int, int] = (235, 235, 235),
    thickness: int = 1,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def label_panel(image: np.ndarray, label: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(
        output,
        (0, 0),
        (output.shape[1], HEADER_HEIGHT),
        (18, 18, 18),
        -1,
    )
    put_text(output, label, (10, 23), scale=0.55)
    return output


def canonical_to_pixels(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32).reshape(40, 2)
    scale = PANEL_SIZE * 0.56
    center = np.array(
        [PANEL_SIZE * 0.5, PANEL_SIZE * 0.49],
        dtype=np.float32,
    )
    pixels = center[None] + points * scale
    return pixels


def draw_geometry(
    image: np.ndarray,
    points: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 3,
) -> None:
    pixels = canonical_to_pixels(points)
    for order in (OUTER_LIP_ORDER, INNER_LIP_ORDER):
        contour = np.rint(pixels[np.asarray(order)]).astype(np.int32)
        cv2.polylines(
            image,
            [contour],
            True,
            color,
            thickness,
            cv2.LINE_AA,
        )
    for point in pixels:
        cv2.circle(
            image,
            tuple(np.rint(point).astype(np.int32)),
            2,
            color,
            -1,
            cv2.LINE_AA,
        )


def geometry_panel(
    geometry: np.ndarray,
    label: str,
    color: tuple[int, int, int],
) -> np.ndarray:
    image = np.full((PANEL_SIZE, PANEL_SIZE, 3), 28, dtype=np.uint8)
    draw_geometry(image, geometry[:80].reshape(40, 2), color)
    teeth = float(geometry[80])
    put_text(
        image,
        f"teeth score: {teeth:.3f}",
        (10, PANEL_SIZE - 15),
        scale=0.52,
    )
    return label_panel(image, label)


def overlay_panel(
    target: np.ndarray,
    prediction: np.ndarray,
) -> np.ndarray:
    image = np.full((PANEL_SIZE, PANEL_SIZE, 3), 28, dtype=np.uint8)
    target_points = target[:80].reshape(40, 2)
    prediction_points = prediction[:80].reshape(40, 2)
    draw_geometry(image, target_points, (70, 220, 90), thickness=3)
    draw_geometry(image, prediction_points, (80, 100, 245), thickness=2)
    rmse = float(
        np.sqrt(np.mean((prediction[:80] - target[:80]) ** 2))
    )
    point_error = float(
        np.linalg.norm(
            prediction_points - target_points,
            axis=1,
        ).mean()
    )
    put_text(
        image,
        f"coord RMSE: {rmse:.4f}",
        (10, PANEL_SIZE - 35),
        scale=0.48,
    )
    put_text(
        image,
        f"point error: {point_error:.4f}",
        (10, PANEL_SIZE - 14),
        scale=0.48,
    )
    return label_panel(image, "Overlay: GT green / Pred red")


def roi_path(data_root: Path, clip_id: str, frame_idx: int) -> Path:
    identity = clip_id.rsplit("_", 1)[0]
    return (
        data_root
        / "processed"
        / "Image"
        / f"{identity}_roi"
        / f"{clip_id}_f{frame_idx:06d}.jpg"
    )


def source_panel(path: Path, clip_id: str, frame_idx: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read ROI image: {path}")
    interpolation = (
        cv2.INTER_AREA
        if image.shape[0] > PANEL_SIZE
        else cv2.INTER_CUBIC
    )
    image = cv2.resize(
        image,
        (PANEL_SIZE, PANEL_SIZE),
        interpolation=interpolation,
    )
    return label_panel(image, f"{clip_id}  frame {frame_idx}")


def select_frame(geometry: np.ndarray, quantile: float) -> int:
    points = np.asarray(geometry[:, :80], dtype=np.float32).reshape(
        -1,
        40,
        2,
    )
    inner_y = points[:, np.asarray(INNER_LIP_NODES), 1]
    opening = np.ptp(inner_y, axis=1)
    start = min(10, max(0, len(opening) // 20))
    stop = max(start + 1, len(opening) - start)
    valid = opening[start:stop]
    target = float(np.quantile(valid, quantile))
    return int(start + np.argmin(np.abs(valid - target)))


def dataset_index_for_frame(
    dataset: CompactAudioGeometryDataset,
    clip_id: str,
    frame_idx: int,
) -> int:
    start = 0
    for clip in dataset.clips:
        if clip.clip_id == clip_id:
            if frame_idx < 0 or frame_idx >= clip.frame_count:
                raise IndexError(
                    f"{clip_id} frame {frame_idx} outside "
                    f"[0, {clip.frame_count})"
                )
            return start + frame_idx
        start += clip.frame_count
    raise KeyError(f"Clip is not in held-out test split: {clip_id}")


def infer_sequence(
    model: torch.nn.Module,
    dataset: CompactAudioGeometryDataset,
    clip_id: str,
    start_frame: int,
    frame_count: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    first_index = dataset_index_for_frame(dataset, clip_id, start_frame)
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.inference_mode():
        for offset in range(0, frame_count, batch_size):
            count = min(batch_size, frame_count - offset)
            samples = [
                dataset[first_index + offset + index]
                for index in range(count)
            ]
            audio = torch.stack(
                [sample["audio_window"] for sample in samples]
            ).to(device)
            output = model(audio)["geometry"].float().cpu().numpy()
            predictions.append(output)
            targets.append(
                np.stack(
                    [sample["geometry"].numpy() for sample in samples]
                ).astype(np.float32)
            )
    return np.concatenate(targets), np.concatenate(predictions)


def run_command(command: list[str]) -> None:
    result = subprocess.run(
        command,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stderr}"
        )


def render_video_example(
    args: argparse.Namespace,
    model: torch.nn.Module,
    dataset: CompactAudioGeometryDataset,
    clip_id: str,
    center_frame: int,
    device: torch.device,
) -> tuple[Path, dict[str, object]]:
    clip = next(
        item for item in dataset.clips if item.clip_id == clip_id
    )
    requested_count = max(1, int(round(args.video_seconds * args.fps)))
    frame_count = min(requested_count, clip.frame_count)
    start_frame = max(0, center_frame - frame_count // 2)
    start_frame = min(start_frame, clip.frame_count - frame_count)
    targets, predictions = infer_sequence(
        model=model,
        dataset=dataset,
        clip_id=clip_id,
        start_frame=start_frame,
        frame_count=frame_count,
        batch_size=max(1, args.inference_batch_size),
        device=device,
    )
    silent_path = args.output_dir / f"{clip_id}_geometry_silent.mp4"
    output_path = args.output_dir / f"{clip_id}_geometry_with_audio_h264.mp4"
    writer = cv2.VideoWriter(
        str(silent_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (PANEL_SIZE * 4, PANEL_SIZE),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {silent_path}")
    try:
        for offset, (target, prediction) in enumerate(
            zip(targets, predictions)
        ):
            frame_idx = start_frame + offset
            panels = [
                source_panel(
                    roi_path(args.data_root, clip_id, frame_idx),
                    clip_id,
                    frame_idx,
                ),
                geometry_panel(
                    target,
                    "GT frontalized 2D",
                    (70, 220, 90),
                ),
                geometry_panel(
                    prediction,
                    "Predicted from wav2vec L6",
                    (80, 100, 245),
                ),
                overlay_panel(target, prediction),
            ]
            writer.write(np.concatenate(panels, axis=1))
    finally:
        writer.release()

    source_video = args.video_root / f"{clip_id}.mp4"
    if not source_video.exists():
        raise FileNotFoundError(f"Missing source video: {source_video}")
    run_command(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(silent_path),
            "-ss",
            f"{start_frame / args.fps:.8f}",
            "-i",
            str(source_video),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-t",
            f"{frame_count / args.fps:.8f}",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(output_path),
        ]
    )
    silent_path.unlink(missing_ok=True)
    coord_rmse = np.sqrt(
        np.mean((predictions[:, :80] - targets[:, :80]) ** 2, axis=1)
    )
    return output_path, {
        "clip_id": clip_id,
        "start_frame": start_frame,
        "end_frame": start_frame + frame_count - 1,
        "frames": frame_count,
        "duration_seconds": frame_count / args.fps,
        "mean_coord_rmse": float(coord_rmse.mean()),
        "video": str(output_path),
    }


def concatenate_videos(paths: list[Path], output_path: Path) -> None:
    manifest = output_path.with_suffix(".concat.txt")
    lines = [
        "file '" + str(path.resolve()).replace("'", "'\\''") + "'"
        for path in paths
    ]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_command(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(manifest),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )


def main() -> None:
    args = parse_args()
    if len(args.clip_ids) != 5:
        raise ValueError("--clip-ids must contain exactly five test clips")
    payload = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    cfg = AudioGeometryV2Config(**payload["config"])
    cfg.audio_feature_root = str(
        args.data_root / "processed" / "features_layer6"
    )
    cfg.geometry_metadata_root = str(
        args.data_root
        / "processed"
        / "roi_metadata_frontal2d_v2"
    )
    cfg.split_path = str(
        args.data_root / "splits" / "hdtf_identity_split_v1.json"
    )
    dataset = CompactAudioGeometryDataset(cfg, "test")
    clips = {clip.clip_id: clip for clip in dataset.clips}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()

    rows: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for clip_id, quantile in zip(args.clip_ids, OPENING_QUANTILES):
        clip = clips.get(clip_id)
        if clip is None:
            raise KeyError(f"Clip is not in held-out test split: {clip_id}")
        geometry_sequence = np.load(clip.geometry_path, mmap_mode="r")
        frame_idx = select_frame(geometry_sequence, quantile)
        sample = dataset[
            dataset_index_for_frame(dataset, clip_id, frame_idx)
        ]
        audio = sample["audio_window"].unsqueeze(0).to(device)
        with torch.inference_mode():
            prediction = (
                model(audio)["geometry"][0].float().cpu().numpy()
            )
        target = sample["geometry"].numpy().astype(np.float32)
        image_path = roi_path(args.data_root, clip_id, frame_idx)
        panels = [
            source_panel(image_path, clip_id, frame_idx),
            geometry_panel(target, "GT frontalized 2D", (70, 220, 90)),
            geometry_panel(
                prediction,
                "Predicted from wav2vec L6",
                (80, 100, 245),
            ),
            overlay_panel(target, prediction),
        ]
        row = np.concatenate(panels, axis=1)
        rows.append(row)
        individual_path = (
            args.output_dir / f"{clip_id}_f{frame_idx:06d}.png"
        )
        cv2.imwrite(str(individual_path), row)
        coord_rmse = float(
            np.sqrt(np.mean((prediction[:80] - target[:80]) ** 2))
        )
        point_error = float(
            np.linalg.norm(
                prediction[:80].reshape(40, 2)
                - target[:80].reshape(40, 2),
                axis=1,
            ).mean()
        )
        records.append(
            {
                "clip_id": clip_id,
                "frame_idx": frame_idx,
                "mouth_opening_quantile": quantile,
                "coord_rmse": coord_rmse,
                "mean_point_error": point_error,
                "target_teeth": float(target[80]),
                "predicted_teeth": float(prediction[80]),
                "roi_path": str(image_path),
                "image": str(individual_path),
            }
        )

    body = np.concatenate(rows, axis=0)
    title = np.full((52, body.shape[1], 3), 14, dtype=np.uint8)
    put_text(
        title,
        (
            "Audio -> frontalized geometry81 | held-out HDTF test "
            f"| checkpoint epoch {int(payload.get('epoch', -1))}"
        ),
        (14, 34),
        scale=0.72,
    )
    sheet_path = args.output_dir / "five_examples_sheet.png"
    cv2.imwrite(str(sheet_path), np.concatenate([title, body], axis=0))
    report_path = args.output_dir / "examples.json"
    report_path.write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "checkpoint_epoch": int(payload.get("epoch", -1)),
                "split": "hdtf_identity_split_v1:test",
                "examples": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    video_records: list[dict[str, object]] = []
    reel_path: Path | None = None
    if args.render_video:
        video_paths: list[Path] = []
        for record in records:
            video_path, video_record = render_video_example(
                args=args,
                model=model,
                dataset=dataset,
                clip_id=str(record["clip_id"]),
                center_frame=int(record["frame_idx"]),
                device=device,
            )
            video_paths.append(video_path)
            video_records.append(video_record)
            print(f"video={video_path}", flush=True)
        reel_path = (
            args.output_dir
            / "five_heldout_audio_geometry_examples_with_audio_h264.mp4"
        )
        concatenate_videos(video_paths, reel_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["videos"] = video_records
        report["reel"] = str(reel_path)
        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
    print(f"device={device}")
    print(f"sheet={sheet_path}")
    print(f"report={report_path}")
    if reel_path is not None:
        print(f"reel={reel_path}")
    for record in records:
        print(
            f"{record['clip_id']} f{record['frame_idx']:06d} "
            f"rmse={record['coord_rmse']:.5f} "
            f"teeth={record['target_teeth']:.3f}/"
            f"{record['predicted_teeth']:.3f}"
        )


if __name__ == "__main__":
    main()
