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
for path in (SRC_ROOT, Path(__file__).parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lower_face_generator_v2 import CachedTextureDatasetV4, LowerFaceGeometryProbeV2  # noqa: E402
from lower_face_generator_v2.causal_controls import (  # noqa: E402
    CONTROLS,
    articulation_observables,
    intervene_geometry,
    monotonic_fraction,
)
from render_lower_face_v4_r5_alignment import load_detail_model, load_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R7A fixed-context causal articulation audit.")
    parser.add_argument("--index", type=Path, default=Path(r"C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz"))
    parser.add_argument("--split", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_mixed50/split.json")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_generator_v2_m8_full/transition_cache")
    parser.add_argument("--texture-checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_adversarial_v4g_epoch1_selected/checkpoint_best.pth")
    parser.add_argument("--probe", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_geometry_probe_v2_mixed50/checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "0325/runs/lower_face_r7a_causal_audit")
    parser.add_argument("--levels", type=float, nargs="+", default=(-1.0, -0.5, 0.0, 0.5, 1.0))
    parser.add_argument("--seed", type=int, default=734)
    return parser.parse_args()


def load_probe(path: Path, device: torch.device) -> LowerFaceGeometryProbeV2:
    state = torch.load(path, map_location="cpu", weights_only=False)
    probe = LowerFaceGeometryProbeV2(int(state.get("base_channels", 24)))
    probe.load_state_dict(state["model"])
    return probe.eval().requires_grad_(False).to(device)


def image(value: torch.Tensor) -> np.ndarray:
    rgb = np.uint8(value.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255 + 0.5)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def label(value: np.ndarray, text: str) -> np.ndarray:
    result = value.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 28), (8, 8, 8), -1)
    cv2.putText(result, text, (7, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1, cv2.LINE_AA)
    return result


def overlay(value: np.ndarray, intended: np.ndarray, recovered: np.ndarray, text: str) -> np.ndarray:
    result = value.copy()
    for x, y in intended:
        cv2.circle(result, (round(float(x)), round(float(y))), 2, (0, 215, 255), -1, cv2.LINE_AA)
    for x, y in recovered:
        cv2.circle(result, (round(float(x)), round(float(y))), 1, (70, 255, 70), -1, cv2.LINE_AA)
    return label(result, text)


def choose_samples(dataset: CachedTextureDatasetV4) -> dict[str, dict]:
    candidates: dict[str, list[tuple[float, int]]] = {"hdtf": [], "voxceleb2": []}
    for index, (clip_index, frame, _) in enumerate(dataset.records):
        row = dataset.rows[clip_index]
        domain = str(row["domain"])
        if domain not in candidates:
            continue
        points, geometry = dataset._geometry_arrays(clip_index)
        lips = np.asarray(points[frame, :40], dtype=np.float32)
        width = max(float(np.ptp(lips[:, 0])), 1e-4)
        aspect = float(np.ptp(lips[:, 1])) / width
        teeth = float(geometry[frame, 80])
        score = abs(aspect - 0.30) + 0.25 * abs(teeth - 0.45)
        candidates[domain].append((score, index))
    return {domain: dataset[min(values)[1]] for domain, values in candidates.items() if values}


def correlation(levels: list[float], values: list[float]) -> float:
    if np.std(values) < 1e-8:
        return 0.0
    return float(np.corrcoef(np.asarray(levels), np.asarray(values))[0, 1])


def encode_video(frames: list[np.ndarray], output: Path, fps: float = 12.0) -> None:
    height, width = frames[0].shape[:2]
    temporary = output.with_name(output.stem + "_mp4v.mp4")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(temporary), "-an",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ], check=True)
    temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texture = load_model(args.texture_checkpoint, device)
    model = load_detail_model(args.checkpoint, texture, device).requires_grad_(False)
    probe = load_probe(args.probe, device)
    dataset = CachedTextureDatasetV4(args.index, args.split, "val", args.cache, seed=args.seed)
    samples = choose_samples(dataset)
    levels = sorted(float(value) for value in args.levels)
    report: dict = {
        "stage": "r7a_causal_geometry_intervention_audit",
        "checkpoint": str(args.checkpoint.resolve()),
        "probe": str(args.probe.resolve()),
        "levels": levels,
        "domains": {},
    }

    scale = torch.tensor([319.0, 255.0], device=device)
    all_passed = True
    for domain, sample in samples.items():
        fixed = {
            key: sample[key][None].to(device)
            for key in ("source_rgb", "source_masked", "references_rgb", "reference_points_px")
        }
        domain_rows, video_frames, controls_report = [], [], {}
        for control in CONTROLS:
            panels, target_values, recovered_values = [], [], []
            for level in levels:
                geometry, points = intervene_geometry(
                    sample["geometry81"][None].to(device),
                    sample["target_points_px"][None].to(device),
                    control.name, level,
                )
                with torch.inference_mode(), torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
                ):
                    prediction = model(
                        **fixed, target_points_px=points, geometry81=geometry
                    )
                    recovered = probe(prediction["output"])
                recovered_points = recovered["points_normalized"].float() * scale
                target_observation = articulation_observables(points, geometry[..., 80:81])
                recovered_observation = articulation_observables(
                    recovered_points, recovered["teeth_score"].float()
                )
                observable = control.expected_observable
                target_values.append(float(target_observation[observable][0]))
                recovered_values.append(float(recovered_observation[observable][0]))
                panel = overlay(
                    image(prediction["output"][0]),
                    points[0].float().cpu().numpy(),
                    recovered_points[0].cpu().numpy(),
                    f"{control.name} {level:+.2f}",
                )
                panels.append(panel)
            response = recovered_values[-1] - recovered_values[0]
            requested = target_values[-1] - target_values[0]
            corr = correlation(levels, recovered_values) * control.expected_sign
            probe_noise_tolerance = 0.01 if control.name == "teeth" else 0.25
            monotonic = monotonic_fraction(
                recovered_values, control.expected_sign, probe_noise_tolerance
            )
            minimum_span = 0.03 if control.name == "teeth" else 0.5
            passed = corr >= 0.70 and monotonic >= 0.75 and abs(response) >= minimum_span
            all_passed = all_passed and passed
            controls_report[control.name] = {
                "observable": control.expected_observable,
                "target_values": target_values,
                "rgb_probe_values": recovered_values,
                "target_span": requested,
                "rgb_response_span": response,
                "response_gain": response / requested if abs(requested) > 1e-6 else None,
                "correlation": corr,
                "monotonic_fraction": monotonic,
                "probe_noise_tolerance": probe_noise_tolerance,
                "passed": passed,
            }
            domain_rows.append(np.concatenate(panels, axis=1))
            sweep = panels + panels[-2:0:-1]
            for panel in sweep:
                video_frames.extend([panel] * 3)

        sheet = np.concatenate(domain_rows, axis=0)
        sheet_path = args.output_dir / f"{domain}_r7a_causal_sheet.jpg"
        video_path = args.output_dir / f"{domain}_r7a_causal_sweeps_h264.mp4"
        cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        encode_video(video_frames, video_path)
        report["domains"][domain] = {
            "clip_id": sample["clip_id"],
            "frame_index": int(sample["frame_index"]),
            "controls": controls_report,
            "sheet": str(sheet_path.resolve()),
            "video": str(video_path.resolve()),
        }

    report["gate"] = {
        "all_controls_causally_responsive": all_passed,
        "interpretation": (
            "PASS means the frozen RGB probe follows every isolated intervention monotonically; "
            "it does not establish phoneme understanding."
        ),
    }
    report_path = args.output_dir / "r7a_causal_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["gate"], indent=2), flush=True)
    for domain, values in report["domains"].items():
        print(f"{domain}: {values['clip_id']} frame={values['frame_index']}", flush=True)
        for name, metrics in values["controls"].items():
            print(
                f"  {name}: corr={metrics['correlation']:.3f} "
                f"mono={metrics['monotonic_fraction']:.2f} "
                f"span={metrics['rgb_response_span']:.3f} pass={metrics['passed']}",
                flush=True,
            )
    print(f"report={report_path}", flush=True)


if __name__ == "__main__":
    main()
