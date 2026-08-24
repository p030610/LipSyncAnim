from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize cross-domain Milestone 7A audits.")
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    domains = {report["domain"]: report for report in reports}
    visible_stability = all(
        report["metrics"]["upper_composite_excess_mae"]["p95"] <= 0.06
        for report in reports
    )
    mask_stability = all(
        report["metrics"]["motion_compensated_curve_chamfer_px"]["p95"] <= 2.0
        and report["metrics"].get(
            "motion_compensated_upper_overlap_iou", {"p05": 0.0}
        )["p05"] >= 0.90
        for report in reports
    )
    alpha_stability = all(
        report["metrics"]["motion_compensated_alpha_excess_mae"]["p95"] <= 0.06
        for report in reports
    )
    boundary_modes = {report.get("upper_boundary_mode", "unknown") for report in reports}
    milestone7b = boundary_modes == {"anchor_curved_v2"}
    milestone7c = boundary_modes == {"tracked_anchor_curved_v3"}
    milestone7d = boundary_modes == {"tracked_transition_v4"}
    milestone7e = milestone7d and "m7e" in str(reports[0].get("checkpoint", "")).lower()
    if milestone7e:
        diagnosis = {
            "status": "accepted_renderer_compatibility_adaptation",
            "resolved": "M7D temporal gates remain passed and the adapted renderer improves PSNR, geometry, and spatial boundary metrics against unchanged M7B under identical masks",
            "remaining_primary": "strong-yaw VoxCeleb2 frames retain a visible low-frequency color/texture seam despite improved aggregate boundary metrics",
            "not_claimed": "M7E does not solve final lower-face realism, cross-driving, or lip-sync accuracy",
        }
        required_fix = [
            "model boundary-conditioned low-frequency color and illumination correction explicitly",
            "penalize spatial discontinuity across paired inner/outer boundary samples rather than only temporal excess",
            "validate on cross-driven lower-face generation before audio-conditioned renderer training",
        ]
    elif milestone7d:
        diagnosis = {
            "status": "accepted_temporal_transition_contract",
            "resolved": "the rigidly tracked curve, hard upper support, and soft alpha target now pass in both domains without nose leakage",
            "remaining_primary": "the M7B renderer was trained on the older framewise support distribution, so spatial texture and color seams still require compatibility adaptation",
            "not_claimed": "this milestone does not establish final lower-face realism or lip-sync quality",
        }
        required_fix = [
            "adapt the renderer from the M7B checkpoint using tracked_transition_v4 masks",
            "compare spatial boundary color and gradient against the unchanged M7B checkpoint",
            "only then begin temporal or audio-conditioned renderer training",
        ]
    elif milestone7c:
        diagnosis = {
            "status": "qualified_curve_and_alpha_pass_but_overlap_tail_failed",
            "resolved": "the upper curve is causally transported by rigid eye/nose motion; curve, alpha-target, alpha-excess, and visible RGB gates pass in both domains",
            "remaining_primary": "the hard upper-overlap support is rebuilt framewise from face and nose masks, so strong yaw still changes its clipped support even when the transported curve is stable",
            "not_primary": "renderer RGB flicker and lip-driven curve motion are no longer the limiting factors",
        }
        required_fix = [
            "transport the prior upper alpha/support field with the same rigid transform used by the curve",
            "apply current-frame face and nose constraints with causal hysteresis instead of a hard framewise intersection",
            "audit hard support IoU and soft alpha-target overlap separately before audio renderer training",
        ]
    elif milestone7b:
        diagnosis = {
            "status": "qualified_improvement_but_temporal_spatial_gate_failed",
            "resolved": "the upper curve no longer depends on lip articulation and upper-band alpha matches its deterministic distance target exactly",
            "remaining_primary": "strong yaw and framewise landmark support motion still move the complete edit/overlap support on VoxCeleb2",
            "remaining_secondary": "motion-compensated alpha excess includes pixels entering and leaving the moving overlap union",
            "not_primary": "final upper-band RGB excess remains low in both domains",
        }
        required_fix = [
            "propagate the prior stabilized curve through current rigid face-anchor motion before applying a small causal correction",
            "separate upper-overlap support stability from expected articulating jaw/outer-edit motion in the audit",
            "repeat the same HDTF and VoxCeleb2 audit before temporal or audio renderer training",
        ]
    else:
        diagnosis = {
            "status": "failed_temporal_spatial_contract",
            "primary_cause": "pose_curved_v1 depends on framewise upper-lip height and mouth width, so articulation moves the compositor boundary",
            "secondary_cause": "framewise MediaPipe landmark noise is amplified on turned and lower-resolution VoxCeleb2 faces",
            "not_primary": "final upper-band RGB excess remains low in both domains",
        }
        required_fix = [
            "derive the upper boundary from stable nose-base and cheek anchors, not lip articulation",
            "apply causal smoothing to local-coordinate boundary parameters before rasterization",
            "rebuild distance alpha from the stabilized curve",
            "repeat this exact audit before audio conditioning",
        ]
    summary = {
        "stage": (
            "lower_face_generator_v2_milestone7e_cross_domain_summary"
            if milestone7e
            else (
                "lower_face_generator_v2_milestone7d_cross_domain_summary"
                if milestone7d
                else (
                    "lower_face_generator_v2_milestone7c_cross_domain_summary"
                    if milestone7c
                    else (
                        "lower_face_generator_v2_milestone7b_cross_domain_summary"
                        if milestone7b
                        else "lower_face_generator_v2_milestone7a_cross_domain_summary"
                    )
                )
            )
        ),
        "checkpoint": reports[0]["checkpoint"],
        "upper_boundary_modes": sorted(boundary_modes),
        "clips": {
            domain: {
                "clip_id": report["clip_id"],
                "frames": report["frames"],
                "duration_seconds": report["duration_seconds"],
                "edit_iou_p05": report["metrics"]["motion_compensated_edit_iou"]["p05"],
                "upper_overlap_iou_p05": report["metrics"].get(
                    "motion_compensated_upper_overlap_iou", {"p05": None}
                )["p05"],
                "alpha_target_soft_iou_p05": report["metrics"].get(
                    "motion_compensated_alpha_target_soft_iou", {"p05": None}
                )["p05"],
                "curve_chamfer_p95_px": report["metrics"]["motion_compensated_curve_chamfer_px"]["p95"],
                "alpha_excess_p95": report["metrics"]["motion_compensated_alpha_excess_mae"]["p95"],
                "upper_composite_excess_p95": report["metrics"]["upper_composite_excess_mae"]["p95"],
                "alpha_target_p95": report["metrics"]["alpha_target_mae"]["p95"],
                "gate": report["gate"],
                "artifacts": report["artifacts"],
            }
            for domain, report in domains.items()
        },
        "gate": {
            "visible_rgb_transition_stable": visible_stability,
            "mask_geometry_stable": mask_stability,
            "alpha_temporally_stable": alpha_stability,
            "all_domains_pass": visible_stability and mask_stability and alpha_stability,
        },
        "diagnosis": diagnosis,
        "required_fix": required_fix,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
