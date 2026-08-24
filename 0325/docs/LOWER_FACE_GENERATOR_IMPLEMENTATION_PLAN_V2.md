# Lower-Face Generator V2 Implementation Plan

## 1. Objective

Replace the mouth-only ROI generator with a geometry-constrained lower-face
completion model. The model must synthesize phoneme-dependent lips together
with the associated jaw, chin, lower-cheek, and perioral motion, while retaining
the source frame exactly outside the valid facial edit support.

This plan turns the evidence and design decisions in
`LOWER_FACE_GENERATOR_RESEARCH_PLAN.md` into an implementation and verification
sequence. The finalized data contract is documented in
`LOWER_FACE_COMPLETION_DATASET_V2.md`.

The first target is not audio-driven inference. The first target is a renderer
that reconstructs the correct lower face when given ground-truth target
geometry. Audio is integrated only after this renderer passes its geometry and
appearance gates.

## 2. Current Baseline

### 2.1 Available dataset

The accepted V2 dataset is stored under `C:\LipSyncAnim_LowerFace_V2`.

| Domain | Clips | Frames | Duration |
|---|---:|---:|---:|
| HDTF | 412 | 1,427,622 | 15 h 51 m 45 s |
| VoxCeleb2 | 4,651 | 747,646 | 8 h 18 m 26 s |
| Mixed | 5,063 | 2,175,268 | 24 h 10 m 11 s |

Each accepted frame provides a stable `320 x 256` lower-face crop, 93-point
lower-face geometry, projection19, pose6, source/target crop transforms, and
reconstructable anatomical masks. Wav2vec layer-6 features are referenced by
the manifest rather than copied into the dataset.

### 2.2 Existing model scaffold

`0325/src/lower_face_generator/model.py` already contains an experimental
hybrid deformation/completion network with:

- a 93-point lip/jaw/flesh rasterizer;
- source and shared-reference encoders;
- geometry, pose, blendshape, and audio conditioning;
- source flow, RGB residual, confidence, and alpha outputs.

It is a scaffold, not the V2 renderer. Its main limitations are:

- square-only `image_size` handling instead of `320 x 256`;
- reference features are averaged instead of selected by target motion;
- flow is predicted only for the source image;
- no explicit reference-flow or multi-scale occlusion mechanism;
- global conditions and rasterized conditions are weakly coupled;
- alpha is not constrained by all V2 functional masks;
- no sequence loader or temporal loss path;
- no staged GT-geometry training and validation protocol.

### 2.3 Reusable previous infrastructure

The V8 ROI pipeline supplies useful infrastructure, but not a renderer
checkpoint that should be blindly reused:

- wav2vec layer-6 loading and frame-aligned windows;
- five-reference sampling;
- pose/projection conditioning patterns;
- geometry probe and SyncNet evaluation paths;
- mixed-domain sampling and checkpoint management.

The V2 renderer changes the spatial task and output distribution substantially.
Warm-starting isolated encoders may be tested later, but the primary baseline
will be trained from scratch.

## 3. Final Data Contract

### 3.1 Frame sample

The renderer dataset must return:

```text
source_rgb                    [3, 256, 320]
source_masked                 [3, 256, 320]
target_rgb                    [3, 256, 320]
references_rgb                [5, 3, 256, 320]

source_points_px              [93, 2]
target_points_px              [93, 2]
source_geometry_xyz           [93, 3]
target_geometry_xyz           [93, 3]
reference_geometry_xyz        [5, 93, 3]

geometry81                    [81]
teeth_score                   [1]
projection19                  [19]
pose6                         [6]
wav2vec_window                [W, 768]

edit_mask                     [1, 256, 320]
inpaint_core_mask             [1, 256, 320]
lip_oral_mask                 [1, 256, 320]
motion_mask                   [1, 256, 320]
ring_mask                     [1, 256, 320]
nose_exclusion_mask           [1, 256, 320]

domain, identity, clip_id, frame_index
```

`source_rgb` and `target_rgb` may be the same frame during reconstruction
training, but the network receives `source_masked`. Unmasked target pixels must
never leak through an input branch.

### 3.2 Reference selection

Five references are selected from the same identity and clip group. Selection
must favor articulation coverage instead of five neighboring or uniformly
random frames.

The initial deterministic strategy is:

1. Compute a compact descriptor from jaw opening, lip width/height, teeth
   score, and lower-face geometry PCA.
2. Exclude frames within a configurable temporal radius of the target.
3. Select candidates by farthest-point sampling in descriptor space.
4. Store reference frame indices in a reusable identity-level index.
5. Return each reference geometry with its RGB crop.

This prevents target leakage and lets the reference attention module choose
the closest available identity texture for the requested articulation.

### 3.3 Sequence sample

Temporal training uses contiguous 16-frame windows:

```text
frame tensors                 [T, ...], T = 16
fixed reference bank          [5, ...]
audio windows                 [T, W, 768]
validity mask                 [T]
```

No sequence may cross clip boundaries, missing-frame runs, or split
boundaries. Frame training is implemented first; sequence loading is added
after single-frame reconstruction passes.

## 4. LowerFaceGenerator V2 Architecture

### 4.1 Source branch

Input:

```text
source_masked
+ edit, core, motion, ring, and nose-exclusion masks
+ normalized x/y coordinate maps
```

A multi-scale encoder preserves upper-face, nose-base, cheek-boundary, color,
illumination, and source-pose context. Features outside `M_edit` remain
source-authoritative.

### 4.2 Geometry and motion branch

The target lower-face condition is represented both explicitly and spatially:

```text
target geometry93x3
+ source geometry93x3
+ geometry81 and teeth score
+ projection19 and pose6
        |
        +--> global motion tokens
        +--> target landmark heatmaps
        +--> lip/jaw/flesh region heatmaps
        +--> source-to-target displacement priors
```

The rasterizer uses separate height and width and never normalizes both axes by
one square image size. Its replay output must match direct crop-space landmarks
before renderer training begins.

### 4.3 Reference branch

All five references pass through a shared encoder. At each scale, target-motion
queries attend over reference features and their geometry descriptors.

The output is not a simple mean. The branch predicts:

- per-reference relevance weights;
- per-reference feature flow toward the target articulation;
- per-scale visibility/occlusion confidence;
- one fused identity feature pyramid.

Reference attention must remain inspectable. Validation sheets will display
the selected frames and mean reference weights.

### 4.4 Deformation and completion

The renderer follows a warp-when-visible, synthesize-when-necessary rule:

```text
source features + source flow
reference features + reference flow
geometry features + occlusion/confidence
                |
                v
multi-scale fusion decoder
                |
                +--> completed lower-face RGB
                +--> source flow
                +--> reference flow/weights
                +--> occlusion/confidence
                +--> constrained alpha
```

Source warping handles displaced skin that remains visible. Reference warping
recovers identity-specific texture such as lip detail and teeth. The residual
decoder fills disoccluded oral cavity, stretched skin, and areas unsupported by
the references.

### 4.5 Composition contract

```text
M_core:   opaque generated/completed lower face
M_motion: learned warp/completion confidence
M_ring:   learned fractional transition alpha
outside M_edit: exact source copy
M_nose_exclusion: exact source copy
```

The final output is computed once from the constrained alpha. GFPGAN,
ProPainter, Poisson blending, and a second opaque rectangle insertion are not
part of the primary renderer experiment. They may be evaluated later as
explicit ablations, not hidden inside the baseline.

## 5. Training Losses

### 5.1 Stage-one reconstruction losses

The one-identity and 50-identity pilots use GT target geometry and no predicted
audio motion.

```text
L_rgb       weighted Charbonnier loss over core, motion, ring, and context
L_perc      LPIPS on the lower-face crop and a higher-weight lip/oral crop
L_geom      frozen RGB-to-lower-face geometry probe loss
L_teeth     teeth visibility/classification consistency
L_flow      flow smoothness plus landmark-displacement consistency
L_alpha     core opacity, ring smoothness, support sparsity, nose exclusion
L_outside   exact source preservation outside M_edit
L_ref       reference identity/detail consistency
```

Loss weights are reported separately. A total loss alone is not sufficient for
checkpoint selection.

### 5.2 Temporal losses

After frame reconstruction passes:

```text
L_temporal_rgb       flow-aligned RGB consistency
L_temporal_flow      flow acceleration regularization
L_landmark_velocity predicted-vs-GT lower-face velocity
L_alpha_temporal     alpha stability in the ring
```

Temporal losses must not suppress real jaw or lip motion. Validation therefore
reports motion amplitude and velocity error alongside flicker.

### 5.3 Audio losses

Only after the GT-geometry renderer is validated:

```text
L_sync          frozen Stable SyncNet 16-frame clip loss
L_audio_rank    correct audio must score better than shuffled audio
L_motion_cycle  rendered RGB must recover the intended lower-face geometry
```

SyncNet is an auxiliary expert, not the sole motion target. The explicit
geometry path remains authoritative for jaw, chin, lip position, and teeth.

### 5.4 Adversarial detail

A lower-face PatchGAN may be added only after reconstruction, geometry, alpha,
and temporal gates pass. The discriminator must not be used to hide structural
errors with plausible but incorrectly articulated texture.

## 6. Implementation Milestones

### Milestone 0: Freeze the contracts

Deliverables:

- enriched mixed manifest/index with geometry81, teeth, and reference metadata;
- deterministic train/validation/test and identity boundaries;
- dataset statistics by domain and split;
- leakage checker for target/reference and train/validation identities.

Gate:

- all referenced files resolve;
- tensor shapes and frame counts agree;
- no target frame appears in its reference bank;
- no identity crosses a split.

### Milestone 1: Rectangular dataset loader and rasterizer

Deliverables:

- `LowerFaceCompletionDatasetV2` frame loader;
- five-reference articulation-coverage sampler;
- rectangular 93-point rasterizer;
- batch visualization sheet;
- unit tests for crop, mask, projection, and tensor contracts.

Gate:

- direct landmarks versus rasterizer replay RMSE below `0.5 px`, with a target
  below `0.1 px`;
- source pixels outside `M_edit` are bitwise unchanged in the constructed
  composite;
- nose-exclusion overlap with editable alpha is zero;
- five references come from the intended identity and satisfy temporal
  exclusion.

### Milestone 2: One-identity GT-geometry overfit

Deliverables:

- rectangular V2 generator forward path;
- source/reference flow, occlusion, RGB, and alpha outputs;
- overfit trainer, evaluator, checkpointing, and stage visualization grid;
- one short reconstruction video.

Gate:

- a small fixed sample can be visibly overfit;
- generated lip, jaw, and chin follow GT geometry;
- no visible boundary ring or nose edit;
- reference weights and flow are non-degenerate;
- exterior exactness equals 100%.

Failure at this stage is an architecture or supervision issue, not a data-scale
issue. Full-dataset training must not begin until this gate passes.

### Milestone 3: Fifty-identity GT-geometry pilot

Deliverables:

- identity-balanced HDTF/VoxCeleb2 sampler;
- domain-specific metrics;
- held-out identity reconstruction and cross-reference videos;
- one-reference versus five-reference ablation.

Gate:

- five references improve perceptual/detail metrics over one reference;
- GT-geometry output beats the zero-motion/source-copy baseline in geometry;
- no domain has severe alpha, color, or projection failure;
- held-out identities preserve appearance without target leakage.

### Milestone 4: Full mixed-domain frame training

Initial sampling target:

```text
HDTF:      60%
VoxCeleb2: 40%
```

Sampling is identity-balanced within each domain so long HDTF clips and prolific
VoxCeleb identities do not dominate. The ratio is a starting configuration,
not a hard-coded data property.

Deliverables:

- full mixed-domain checkpoints;
- HDTF and VoxCeleb2 validation tables;
- fixed qualitative benchmark set;
- lip-only-mask versus lower-face-mask ablation.

### Milestone 5: Sixteen-frame temporal training

Deliverables:

- contiguous sequence loader;
- recurrent-free or temporal fusion module;
- temporal losses and flicker metrics;
- real-time and slow-motion validation footage.

Gate:

- temporal training lowers background/ring flicker;
- jaw and lip motion amplitude does not collapse;
- frame quality does not materially regress.

### Milestone 6: Audio-motion integration

Integration order:

1. Keep the renderer frozen and replace GT geometry with predicted motion.
2. Measure the GT-versus-predicted geometry quality gap.
3. Fine-tune only the motion-conditioning adapters.
4. Optionally fine-tune the full system with a low renderer learning rate.

The prior 120D audio-motion experiment is not treated as production-ready. A
new predictor or revised motion prior must be judged by downstream geometry and
cross-driving behavior, not only latent PCA loss.

Gate:

- correct audio beats shuffled audio;
- generated motion beats zero-motion and legacy geometry baselines;
- cross-driving changes phoneme-dependent lip/jaw position;
- identity, exterior, and boundary metrics remain stable.

### Milestone 7: Full inference and animation adaptation

Deliverables:

- human video cross-driving command;
- still-image source command;
- animation preprocessing and native projection path;
- stage-debug video and clean final video modes;
- optional restoration/compositor ablations.

Animation adaptation is a separate experiment because HDTF/VoxCeleb2 geometry,
texture, and landmark statistics do not guarantee animation-domain behavior.

## 7. Evaluation Protocol

### 7.1 Required quantitative metrics

| Category | Metrics |
|---|---|
| Reconstruction | edit-mask PSNR, SSIM, LPIPS |
| Detail | lip/oral LPIPS, optional high-frequency error |
| Geometry | lip, jaw, flesh, and all-point RMSE in pixels |
| Teeth | score error and visible/non-visible accuracy |
| Boundary | ring Lab difference and gradient discontinuity |
| Preservation | exact-pixel rate outside edit support and nose overlap |
| Temporal | flicker, landmark velocity, flow acceleration |
| Audio | SyncNet score, audio rank, shuffled-audio advantage |
| Domain | every metric reported separately for HDTF and VoxCeleb2 |

Full-crop PSNR alone is not a valid success metric because the unchanged upper
context can dominate it. Checkpoints are selected from a declared weighted
validation score with hard preservation and geometry gates.

### 7.2 Required qualitative outputs

Every major checkpoint produces a fixed sheet and video containing:

```text
target GT
masked source
five references
target geometry/raster
warped source
warped/fused reference
decoder completion
alpha/confidence/occlusion
final output
error heatmap
```

Cross-driving reports must separate:

```text
source video
driving audio/GT video
GT-geometry render, when available
predicted-geometry render
final clean output
```

This distinction reveals whether a failure comes from motion prediction,
spatial placement, appearance rendering, or composition.

## 8. Mandatory Ablations

The paper-facing experiment matrix includes:

1. Lip-only mask versus complete lower-face mask.
2. One reference versus five geometry-aware references.
3. Direct RGB completion versus flow plus residual completion.
4. Geometry81-only versus full 93-point lower-face geometry.
5. GT geometry versus predicted audio geometry.
6. HDTF-only versus HDTF/VoxCeleb2 mixed training.
7. Frame-only versus 16-frame temporal training.
8. Constrained alpha versus unconstrained learned alpha.
9. Renderer-only versus optional GFPGAN/restoration postprocessing.

## 9. Test Strategy

### Unit tests

- rectangular shape propagation at every encoder/decoder scale;
- geometry and projection replay;
- mask disjointness and support constraints;
- deterministic reference selection;
- source/reference flow identity behavior at zero displacement;
- alpha bounds and exact exterior preservation;
- checkpoint save/resume compatibility.

### Integration tests

- load one frame from each domain and complete a forward/backward pass;
- load a 16-frame sequence without crossing clip boundaries;
- overfit eight frames from one identity;
- render the full diagnostic sheet;
- resume training and reproduce optimizer/scheduler/global-step state.

### Failure tests

- missing wav2vec, geometry, or crop assets fail with clip-specific errors;
- invalid projection or out-of-crop landmarks are rejected;
- reference leakage is detected;
- NaN flow, alpha, or loss terminates with a saved diagnostic batch.

## 10. Resource and Training Policy

- Use mixed precision and channels-last only after numerical equivalence tests.
- Begin at `320 x 256`; move to `384 x 320` only after the architecture passes.
- Cache manifest metadata and memory-map large arrays.
- Keep image decoding workers configurable for Windows paging-file limits.
- Log GPU utilization, data time, compute time, and peak VRAM separately.
- Save `checkpoint_last`, metric-selected `checkpoint_best`, periodic snapshots,
  and the complete resolved configuration.
- Never launch full 2.17-million-frame training merely to test a broken data or
  geometry path.

## 11. Versioning and Compatibility

New code and runs use an explicit V2 namespace. Existing mouth ROI, V8,
conditional GFPGAN, AlignNet, and lower-face audio-motion checkpoints remain
unchanged.

Recommended structure:

```text
0325/src/lower_face_generator_v2/
    dataset.py
    reference_index.py
    rasterizer.py
    model.py
    losses.py
    train.py
    evaluate.py
    inference.py

0325/scripts/
    build_lower_face_v2_training_index.py
    train_lower_face_generator_v2.py
    evaluate_lower_face_generator_v2.py
    infer_lower_face_generator_v2.py

0325/tests/
    test_lower_face_v2_dataset.py
    test_lower_face_v2_rasterizer.py
    test_lower_face_v2_model.py
    test_lower_face_v2_losses.py
```

Run directories must record the dataset manifest hash, git revision, model
configuration, loss weights, reference policy, and validation split. A result
without this provenance is not used in the final comparison.

## 12. Immediate Implementation Scope

Milestones 0 through 3 are now implemented. The next scope is Milestone 4:
full mixed-domain frame training from the accepted five-reference Milestone 3
checkpoint, with stronger boundary/color supervision and a fixed validation
benchmark. Audio and temporal training remain out of scope until that run
passes its visual and geometry gates.

## 13. Milestone Status

### Milestones 0 and 1: completed 2026-08-10

Implemented modules:

```text
0325/src/lower_face_generator_v2/indexing.py
0325/src/lower_face_generator_v2/dataset.py
0325/src/lower_face_generator_v2/rasterizer.py
0325/scripts/build_lower_face_v2_training_index.py
0325/scripts/verify_lower_face_v2_milestone1.py
```

Generated contracts:

```text
C:\LipSyncAnim_LowerFace_V2\indexes_v2\manifest_mixed_training_v2.jsonl
C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2.npz
C:\LipSyncAnim_LowerFace_V2\indexes_v2\training_index_v2_summary.json
```

Full-index result:

```text
clips:                       5,063
identities:                  1,069
frames:                      2,175,268
valid 16-frame sequences:    2,099,323
reference-bank candidates:   34,208
identity split leaks:        0
```

Held-out validation audit:

| Domain | Frames audited | Mean replay RMSE | Max replay RMSE | Exterior failures | Nose overlap | Reference leaks |
|---|---:|---:|---:|---:|---:|---:|
| HDTF | 17 | 0.0000064 px | 0.0000101 px | 0 | 0 | 0 |
| VoxCeleb2 | 36 | 0.0000057 px | 0.0000111 px | 0 | 0 | 0 |

The raster output contract is `[B,8,256,320]`. Automated lower-face V2 and
legacy preprocessing tests pass: `9 passed`.

Artifacts:

```text
0325/runs/lower_face_generator_v2_milestone1/milestone1_report.json
0325/runs/lower_face_generator_v2_milestone1/hdtf_milestone1_qa_sheet.jpg
0325/runs/lower_face_generator_v2_milestone1/voxceleb2_milestone1_qa_sheet.jpg
```

All Milestone 0/1 gates pass. The next active milestone is the one-identity
GT-geometry renderer overfit.

### Milestone 2: completed with a qualified pass 2026-08-10

Implemented modules and commands:

```text
0325/src/lower_face_generator_v2/model.py
0325/src/lower_face_generator_v2/losses.py
0325/scripts/train_lower_face_generator_v2_overfit.py
0325/scripts/train_lower_face_generator_v2_overfit.ps1
0325/scripts/render_lower_face_generator_v2_overfit_video.py
0325/scripts/verify_lower_face_v2_geometry_control.py
```

The renderer has `8,153,522` trainable parameters at `base_channels=24`. It
predicts source flow, reference flow, residual RGB, occlusion/confidence, and a
mask-constrained alpha. Pixels outside `M_edit` and inside the nose exclusion
remain source-authoritative by construction.

The first matched-only overfit reached `36.32 dB`, but failed the additional
fixed-source counterfactual audit: mean output change was only `0.0064`. This
revealed a source-context shortcut and that checkpoint is not the accepted
Milestone 2 result.

The corrected training gate independently shuffles same-identity source and
reference conditions while retaining the target GT geometry. RGB supervision
is normalized over the anatomical edit support, and the source-flow landmark
term is kept auxiliary so it cannot dominate reconstruction.

Accepted checkpoint:

```text
0325/runs/lower_face_generator_v2_overfit_geometry_forced_v2/checkpoint_best.pth
step:                         1,400
matched mean edit PSNR:       30.32 dB
exterior maximum error:       0
counterfactual edit L1:       0.01113
geometry/output correlation:  0.8075
```

Artifacts:

```text
0325/runs/lower_face_generator_v2_overfit_geometry_forced_v2/preview_step_001400.jpg
0325/runs/lower_face_generator_v2_overfit_geometry_forced_v2/gt_masked_output_alpha_h264.mp4
0325/runs/lower_face_generator_v2_overfit_geometry_forced_v2/counterfactual_geometry_control_sheet.jpg
0325/runs/lower_face_generator_v2_overfit_geometry_forced_v2/counterfactual_geometry_control_report.json
```

Automated V2/preprocessing tests pass: `12 passed`. The qualified-pass wording
is intentional: matched reconstruction, exact exterior composition, checkpoint
resume, and nonzero geometry control pass, but counterfactual output still has
texture and transition artifacts. Milestone 3 must add held-out identity tests
and geometry-probe supervision before any full mixed-domain run.

### Milestone 3: completed with a qualified pass 2026-08-10

Implemented components:

```text
0325/src/lower_face_generator_v2/geometry_probe.py
0325/src/lower_face_generator_v2/pilot.py
0325/scripts/build_lower_face_v2_mixed50_split.py
0325/scripts/train_lower_face_geometry_probe_v2.py
0325/scripts/train_lower_face_generator_v2_mixed50.py
0325/scripts/compare_lower_face_v2_reference_ablation.py
0325/scripts/render_lower_face_v2_milestone3_video.py
```

The deterministic pilot contains 30 HDTF and 20 VoxCeleb2 training identities,
plus five held-out identities from each domain. It contains 162,224 selected
training frames and 20,392 validation frames with zero identity leakage.

The frozen RGB geometry probe was trained only on real lower-face crops. Its
best held-out result is:

| Domain | Mean 93-point error | Lip | Jaw | Flesh | Teeth MAE |
|---|---:|---:|---:|---:|---:|
| HDTF | 4.57 px | 4.09 px | 6.17 px | 4.13 px | 0.132 |
| VoxCeleb2 | 5.87 px | 5.06 px | 7.91 px | 5.54 px | 0.100 |
| Mixed | 5.22 px | 4.57 px | 7.04 px | 4.84 px | 0.116 |

Two protocol errors were found and corrected during the pilot:

1. Random same-identity source frames could come from another recording. The
   final protocol uses a temporally separated source from the same clip, so it
   tests articulation replacement rather than cross-video pose transfer.
2. Identity-level reference banks mixed crop calibration and illumination
   across VoxCeleb2 recordings. Final references are selected by articulation
   coverage from the same clip. This raised mixed validation PSNR from roughly
   19 dB to 22 dB and removed the strongest color contamination.

The frozen probe weight was reduced from `0.5` to `0.1`. At the stronger
weight, the renderer learned high-contrast magenta contours that reduced probe
error without producing natural RGB. The accepted setting keeps the probe as
an auxiliary geometry constraint while pixel, edge, and reference losses
remain appearance-authoritative.

Matched-budget best-checkpoint ablation, 200 deterministic held-out frames:

| Metric | One reference | Five references | Five-reference change |
|---|---:|---:|---:|
| Edit PSNR | 21.55 dB | 22.03 dB | +0.48 dB |
| Probe geometry error | 7.25 px | 7.00 px | -0.25 px |
| Lip geometry error | 5.51 px | 5.19 px | -0.32 px |
| Lip gradient L1 | 0.0441 | 0.0386 | -0.0054 |
| Teeth MAE | 0.222 | 0.189 | -0.033 |
| Exterior maximum error | 0 | 0 | exact |

The five-reference model also beats the source-copy geometry baseline of
`19.46 px`. Both HDTF and VoxCeleb2 improve under five references; the latter
remains harder (`21.15 dB`, `8.90 px`) than HDTF (`23.12 dB`, `5.11 px`).

Accepted checkpoint and artifacts:

```text
0325/runs/lower_face_generator_v2_mixed50_cliprefs_ref5/checkpoint_best.pth
0325/runs/lower_face_generator_v2_milestone3_final/milestone3_report.json
0325/runs/lower_face_generator_v2_milestone3_final/reference_ablation_sheet.jpg
0325/runs/lower_face_generator_v2_milestone3_final/heldout_hdtf_source_gt_generated_h264.mp4
0325/runs/lower_face_generator_v2_milestone3_final/heldout_voxceleb2_source_gt_generated_h264.mp4
```

The quantitative gates pass: five references improve detail and geometry,
GT-geometry generation beats source copy, both domains remain numerically
stable, and the exterior is exact. This is still a qualified pass because the
sheet and videos retain a visible horizontal color/alpha transition on some
frames. Milestone 4 must add explicit boundary-color and ring-alpha losses and
must not add audio until this transition is materially reduced.

### Milestone 4: boundary-continuity pilot passed with a qualification 2026-08-11

Milestone 4 warm-starts only the renderer weights from the accepted Milestone
3 checkpoint. It starts a fresh optimizer and introduces four explicitly
measured transition objectives:

```text
boundary color loss       low-frequency output/source agreement in the ring
boundary gradient loss    output/source edge agreement in the ring
ring alpha loss           learned alpha versus a soft geometric feather target
ring alpha smoothness     spatial regularity of the learned transition
```

The model contract now includes `alpha_feather_radius`. A value of three erodes
the opaque generated core before alpha composition, leaving a wider learned
transition inside `M_edit`; the source remains exactly authoritative outside
the edit support and in the nose exclusion. The legacy default remains zero,
so old checkpoints preserve their original behavior.

The bounded pilot used five epochs, 1,000 samples per epoch, five same-clip
references, `base_channels=16`, and an `alpha_feather_radius` of three. The
comparison uses the same deterministic 200-frame held-out set as Milestone 3.

| Metric | Milestone 3 | Milestone 4 | Change |
|---|---:|---:|---:|
| Edit PSNR | 22.026 dB | 22.153 dB | +0.127 dB |
| Probe geometry error | 7.003 px | 6.773 px | -0.230 px |
| Lip geometry error | 5.192 px | 4.827 px | -0.365 px |
| Teeth MAE | 0.1887 | 0.1825 | -0.0061 |
| Boundary color L1 | 0.03717 | 0.02678 | -27.9% |
| Boundary gradient L1 | 0.02446 | 0.01368 | -44.1% |
| Ring alpha L1 | 0.10855 | 0.01814 | -83.3% |
| Ring alpha smoothness | 0.19562 | 0.13399 | -31.5% |
| Exterior maximum error | 0 | 0 | exact |

Accepted pilot checkpoint and artifacts:

```text
0325/runs/lower_face_generator_v2_m4_boundary_feather3/checkpoint_best.pth
0325/runs/lower_face_generator_v2_m4_boundary_feather3_comparison/milestone4_boundary_report.json
0325/runs/lower_face_generator_v2_m4_boundary_feather3_comparison/milestone3_vs_milestone4_boundary_sheet.jpg
0325/runs/lower_face_generator_v2_m4_boundary_feather3_comparison/heldout_hdtf_source_gt_generated_h264.mp4
0325/runs/lower_face_generator_v2_m4_boundary_feather3_comparison/heldout_voxceleb2_source_gt_generated_h264.mp4
```

All automated acceptance gates pass. The wider feather visibly improves the
side and chin transition while preserving or improving reconstruction and
geometry metrics. The result remains a qualified pass: difficult frames still
show a horizontal upper-mask boundary because the current edit support starts
with a fixed, nearly straight cut below the nose. Full mixed-domain training
should use this loss and alpha contract, but the next implementation milestone
must replace that fixed upper support with a pose-aware curved perioral/cheek
boundary or add an overlap compositor that explicitly supervises the upper
transition. Audio conditioning remains deferred until that spatial contract is
validated.

### Milestone 5: pose-aware curved upper boundary passed with a qualification 2026-08-11

The fixed image-axis threshold at `nose_bottom` was replaced by an optional
`pose_curved_v1` boundary policy. The legacy policy remains the default so old
datasets and checkpoints retain bit-compatible mask semantics.

The new policy operates as follows:

```text
MediaPipe eye corners + chin
    -> roll-neutral local face axes
detected nose base + upper-lip center + mouth width + face oval
    -> smooth curved upper boundary in local coordinates
    -> transform curve back to image coordinates
    -> intersect face interior and complement of the nose mask
    -> lower-face edit/core/ring masks
```

The center of the curve stays immediately below the detected nose base. Its
sides descend toward the mouth/cheek region, which removes the image-wide
horizontal cut and follows head roll and projection. An explicit three-pixel
curve band is exported for QA. Automated tests verify non-horizontal shape,
18-degree roll equivariance, nose exclusion, legacy behavior, and exact model
exterior preservation.

The accepted pilot warm-starts the Milestone 4 checkpoint and trains for five
bounded epochs of 1,000 samples each. To separate mask geometry from learned
adaptation, three states were evaluated on the same 200 held-out frames:

| Metric | M4 legacy support | Frozen M4 + curve | Trained M5 curve |
|---|---:|---:|---:|
| Edit PSNR | 22.153 dB | 21.836 dB | 21.933 dB |
| Probe geometry error | 6.773 px | 7.128 px | 7.104 px |
| Lip geometry error | 4.827 px | 5.173 px | 5.180 px |
| Teeth MAE | 0.1825 | 0.1808 | 0.1685 |
| Boundary color L1 | 0.02678 | 0.02596 | 0.02452 |
| Boundary gradient L1 | 0.01368 | 0.01366 | 0.01347 |
| Ring alpha L1 | 0.01814 | 0.01876 | 0.01521 |
| Exterior maximum error | 0 | 0 | exact |

On the curved support, adaptation improves PSNR by `0.097 dB`, boundary color
by `5.5%`, ring alpha by `18.9%`, teeth MAE by `0.0123`, and geometry by
`0.024 px`. Both domains preserve exact exterior pixels. The absolute PSNR
difference from legacy support is not a direct regression comparison because
the evaluated edit region itself changed shape.

Accepted pilot checkpoint and artifacts:

```text
0325/runs/lower_face_generator_v2_m5_pose_curved_v1/checkpoint_best.pth
0325/runs/lower_face_generator_v2_m5_curved_boundary_qa/upper_boundary_qa_sheet.jpg
0325/runs/lower_face_generator_v2_m5_curved_boundary_comparison/milestone5_curved_boundary_report.json
0325/runs/lower_face_generator_v2_m5_curved_boundary_comparison/milestone4_vs_milestone5_curved_boundary_sheet.jpg
0325/runs/lower_face_generator_v2_m5_curved_boundary_comparison/heldout_hdtf_source_gt_generated_h264.mp4
0325/runs/lower_face_generator_v2_m5_curved_boundary_comparison/heldout_voxceleb2_source_gt_generated_h264.mp4
```

This is a qualified pass. The fixed horizontal signature is removed and the
boundary follows facial pose, but difficult VoxCeleb2 frames can still reveal
a faint curved color transition. Milestone 6 should retain this anatomical
curve and add a directional upper overlap band of roughly 10-16 pixels, with
distance-transform alpha supervision and low-frequency color matching confined
to that band. A wider global feather is not recommended because it would blur
the jaw/chin exterior that is already stable. Audio conditioning remains
deferred until the directional overlap gate passes.

### Milestone 6: directional upper overlap passed with a qualification 2026-08-11

Milestone 6 retains the M5 pose-aware curve and adds a 14-pixel transition
only on its generated side. OpenCV distance transform supplies a deterministic
alpha target that rises from source-authoritative zero at the curve to
generated-authoritative one at the inner edge. The jaw, chin, side boundary,
nose exclusion, and exterior composition are unchanged.

Two independent core masks are required:

```text
inpaint_core_mask  -> completion/occlusion authority
alpha_core_mask    -> final-composite opacity authority
```

The first implementation incorrectly removed the overlap from
`inpaint_core_mask`. Its aggregate seam metrics passed, but the visual sheet
showed a diagonal inner-band edge because completion occlusion changed abruptly
where the overlap ended. That checkpoint is rejected:

```text
0325/runs/lower_face_generator_v2_m6_upper_overlap14/
```

The corrected implementation keeps completion continuous and removes the
overlap only from `alpha_core_mask`. No trainable layer dimensions change, so
the accepted M5 checkpoint remains a valid warm start. The loss adds upper-band
color, gradient, and distance-alpha terms without applying a wider global
feather.

The corrected five-epoch, 5,000-sample pilot produced:

| Metric | Frozen M5 + overlap | Trained M6 | Change |
|---|---:|---:|---:|
| Edit PSNR | 21.849 dB | 21.670 dB | -0.178 dB |
| Probe geometry error | 7.317 px | 7.275 px | -0.042 px |
| Lip geometry error | 5.476 px | 5.473 px | -0.003 px |
| Teeth MAE | 0.1703 | 0.1671 | -0.0032 |
| Boundary color L1 | 0.03192 | 0.02634 | -17.5% |
| Boundary gradient L1 | 0.01418 | 0.01194 | -15.8% |
| Upper boundary color L1 | 0.03220 | 0.02061 | -36.0% |
| Upper boundary gradient L1 | 0.01715 | 0.01189 | -30.7% |
| Upper alpha L1 | 0.33335 | 0.02486 | -92.5% |
| Exterior maximum error | 0 | 0 | exact |

Relative to M5 without overlap, M6 trades `0.263 dB` edit PSNR and `0.171 px`
probe geometry for the visibly softer transition. This is inside the declared
acceptance budget and both HDTF and VoxCeleb2 pass independently. The corrected
comparison sheet no longer contains the diagonal inner-band defect.

Accepted checkpoint and artifacts:

```text
0325/runs/lower_face_generator_v2_m6_upper_overlap14_v2/checkpoint_best.pth
0325/runs/lower_face_generator_v2_m6_upper_overlap_qa/upper_overlap_qa_sheet.jpg
0325/runs/lower_face_generator_v2_m6_upper_overlap_v2_comparison/milestone6_upper_overlap_report.json
0325/runs/lower_face_generator_v2_m6_upper_overlap_v2_comparison/milestone5_vs_milestone6_upper_overlap_sheet.jpg
0325/runs/lower_face_generator_v2_m6_upper_overlap_v2_comparison/heldout_hdtf_source_gt_generated_h264.mp4
0325/runs/lower_face_generator_v2_m6_upper_overlap_v2_comparison/heldout_voxceleb2_source_gt_generated_h264.mp4
```

Automated focused tests pass: `17 passed`. Milestone 6 is accepted as the
spatial-compositor contract. Remaining visual error is primarily generated
lower-face texture/detail mismatch rather than an abrupt alpha boundary. The
next milestone may introduce temporal/audio conditioning, but it should first
run a short sequence stability audit of the curved boundary and distance alpha
to ensure that framewise MediaPipe variation does not create mask shimmer.

### Milestone 7A: temporal stability audit failed the spatial gate 2026-08-11

Milestone 7A adds no training. It evaluates the accepted M6 checkpoint on
chronological held-out sequences using one fixed five-reference bank per clip.
Consecutive frames are aligned with a robust similarity transform estimated
from the 93 lower-face landmarks before temporal residuals are measured.

The audit reports:

```text
motion-compensated edit-mask IoU
motion-compensated upper-curve symmetric Chamfer distance
predicted-alpha temporal excess relative to the moving distance target
upper-band RGB temporal excess relative to source-frame motion
framewise alpha-to-distance-target error
```

Cross-domain result:

| Metric | HDTF, 450 frames | VoxCeleb2, 171 frames | Gate |
|---|---:|---:|---:|
| Edit-mask IoU p05 | 0.933 | 0.848 | >= 0.95 |
| Curve Chamfer p95 | 0.858 px | 3.452 px | <= 2 px |
| Alpha temporal excess p95 | 0.133 | 0.242 | <= 0.06 |
| Upper RGB excess p95 | 0.0101 | 0.0187 | <= 0.06 |
| Alpha-target error p95 | 0.0232 | 0.0368 | <= 0.08 |

Both domains pass visible upper-band RGB stability and framewise alpha-target
accuracy. They fail temporal alpha stability, and VoxCeleb2 also fails curve
and edit-mask stability. Worst-frame inspection confirms that this is not an
affine-audit failure: `pose_curved_v1` uses framewise upper-lip height and mouth
width, so real viseme articulation moves the compositor boundary. MediaPipe
noise and stronger out-of-plane motion amplify the effect on VoxCeleb2.

Artifacts:

```text
0325/runs/lower_face_generator_v2_m7a_temporal_summary/milestone7a_summary.json
0325/runs/lower_face_generator_v2_m7a_temporal_hdtf/AnnMarieBuerkle_0_temporal_report.json
0325/runs/lower_face_generator_v2_m7a_temporal_hdtf/AnnMarieBuerkle_0_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7a_temporal_hdtf/AnnMarieBuerkle_0_worst_frames.jpg
0325/runs/lower_face_generator_v2_m7a_temporal_voxceleb2/id00760_000000_temporal_report.json
0325/runs/lower_face_generator_v2_m7a_temporal_voxceleb2/id00760_000000_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7a_temporal_voxceleb2/id00760_000000_worst_frames.jpg
```

Milestone 7A does not pass. The next spatial revision must derive the upper
boundary from stable nose-base and cheek anchors rather than lip articulation,
smooth those local-coordinate parameters causally, rebuild the distance alpha
from the stabilized curve, and repeat this exact audit. Audio conditioning is
still blocked until the spatial-temporal contract passes.

### Milestone 7B: anchor boundary implemented with a qualified failure 2026-08-11

Milestone 7B replaces `pose_curved_v1` with `anchor_curved_v2`. The new curve
does not read lip landmarks, mouth width, or mouth opening. It is constructed
in eye-roll-neutral coordinates from the nose base, bilateral cheek anchors,
and face-oval extent. A causal adaptive filter damps small landmark jitter but
follows larger pose-driven changes without the lag produced by a fixed EMA.

The implementation also makes the upper 14-pixel distance alpha deterministic.
The decoder still predicts alpha outside this band, but it can no longer move
or reshape the declared upper transition. The framewise alpha-target error is
therefore exactly zero. A five-epoch, 5,000-frame compatibility adaptation was
initialized from M6; model dimensions and checkpoint loading remain unchanged.

The audit motion estimate was corrected to use eye and nose anchors instead of
all 93 articulating lower-face points. M6 and M7B were both measured again with
this same rigid-anchor similarity protocol:

| Metric | HDTF M6 | HDTF M7B | Vox M6 | Vox M7B | Gate |
|---|---:|---:|---:|---:|---:|
| Edit-mask IoU p05 | 0.891 | 0.906 | 0.814 | 0.834 | >= 0.95 |
| Curve Chamfer p95 | 0.935 px | 0.509 px | 3.710 px | 2.813 px | <= 2 px |
| Alpha temporal excess p95 | 0.121 | 0.071 | 0.239 | 0.189 | <= 0.06 |
| Upper RGB excess p95 | 0.0107 | 0.0095 | 0.0191 | 0.0172 | <= 0.06 |
| Alpha-target error p95 | 0.0232 | 0 | 0.0368 | 0 | <= 0.08 |

M7B reduces curve error by `45.6%` on HDTF and `24.2%` on VoxCeleb2. Alpha
temporal excess falls by `40.9%` and `20.9%`, respectively. Visible RGB
stability remains comfortably inside the gate, and all 23 focused tests pass.

Accepted implementation checkpoint for continued experiments:

```text
0325/runs/lower_face_generator_v2_m7b_anchor_curved_v2/checkpoint_best.pth
```

Audit artifacts:

```text
0325/runs/lower_face_generator_v2_m7b_temporal_summary/milestone7b_summary.json
0325/runs/lower_face_generator_v2_m7b_deterministic_alpha_hdtf/AnnMarieBuerkle_0_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7b_deterministic_alpha_hdtf/AnnMarieBuerkle_0_worst_frames.jpg
0325/runs/lower_face_generator_v2_m7b_deterministic_alpha_voxceleb2/id00760_000000_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7b_deterministic_alpha_voxceleb2/id00760_000000_worst_frames.jpg
```

This is a qualified implementation, not a passed milestone. Strong yaw still
moves the full edit support and the Vox curve beyond the declared threshold.
The next revision should propagate the previous stabilized curve through the
current rigid face-anchor transform and apply only a small causal correction.
The audit must also report upper-overlap support stability separately from
expected jaw/outer-edit articulation. Temporal/audio renderer training remains
blocked until that revised spatial contract is measured.

### Milestone 7C: rigidly tracked upper curve, qualified support failure 2026-08-11

Milestone 7C implements `tracked_anchor_curved_v3`. The prior stabilized curve
is propagated into the current frame with a robust similarity transform fitted
to eye and nose anchors. A small causal correction (`0.05`) follows slow anchor
drift without allowing framewise lip articulation to move the seam. The M7B
renderer checkpoint remains unchanged, isolating the alignment change.

The audit now separates full edit-mask motion from the seam-bearing upper
overlap. Full edit IoU remains diagnostic because jaw and outer-face support
must legitimately articulate; it is not used to claim upper-seam stability.

| Metric | HDTF, 450 frames | VoxCeleb2, 171 frames | Gate |
|---|---:|---:|---:|
| Full edit-mask IoU p05, diagnostic | 0.912 | 0.839 | >= 0.95 legacy |
| Upper-overlap IoU p05 | 0.883 | 0.809 | >= 0.90 |
| Curve Chamfer p95 | 0.135 px | 0.168 px | <= 2 px |
| Alpha temporal excess p95 | 0.0267 | 0.0315 | <= 0.06 |
| Upper RGB excess p95 | 0.0092 | 0.0156 | <= 0.06 |
| Alpha-target error p95 | 0 | 0 | <= 0.08 |

Rigid curve tracking resolves the M7B curve and alpha failures by a wide
margin. The remaining failed gate is the lower tail of binary upper-overlap
support. Inspection shows that the curve is stable while support is still
clipped frame by frame by the face and nose masks under strong yaw. The next
revision must transport the prior upper alpha/support field as well as the
curve, then apply current face/nose safety constraints with causal hysteresis.
Hard support IoU and soft alpha-target overlap must be reported separately.
Temporal/audio renderer training remains blocked pending that test.

Artifacts:

```text
0325/runs/lower_face_generator_v2_m7c_temporal_summary/milestone7c_summary.json
0325/runs/lower_face_generator_v2_m7c_tracked_c005_hdtf/AnnMarieBuerkle_0_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7c_tracked_c005_hdtf/AnnMarieBuerkle_0_worst_frames.jpg
0325/runs/lower_face_generator_v2_m7c_tracked_c005_voxceleb2/id00760_000000_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7c_tracked_c005_voxceleb2/id00760_000000_worst_frames.jpg
```

### Milestone 7D: transported transition field accepted 2026-08-11

Milestone 7D introduces `tracked_transition_v4`. In addition to transporting
the upper curve, it causally warps the previous upper support and soft alpha
target through rigid eye/nose motion. The transported field receives a `0.05`
current-frame correction and is constrained to a three-pixel dilation of the
current edit-safe face region. Current-frame nose exclusion remains strict.

The complete mask contract is updated together: `edit`, `ring`, `alpha_core`,
`upper_overlap`, and `upper_alpha_target`. This prevents deterministic alpha
from exposing renderer output in pixels where flow and residual generation are
not permitted.

| Metric | HDTF, 450 frames | VoxCeleb2, 171 frames | Gate |
|---|---:|---:|---:|
| Upper-overlap IoU p05 | 0.952 | 0.904 | >= 0.90 |
| Soft alpha-target IoU p05 | 0.968 | 0.906 | >= 0.90 |
| Curve Chamfer p95 | 0.135 px | 0.168 px | <= 2 px |
| Alpha temporal excess p95 | 0.0130 | 0.0121 | <= 0.06 |
| Upper RGB temporal excess p95 | 0.0069 | 0.0093 | <= 0.06 |
| Alpha-target error p95 | 0 | 0 | <= 0.08 |

Both domains pass the hard support, soft transition, curve, alpha, and visible
temporal residual gates. Full edit-mask IoU remains a diagnostic only because
jaw and lower-face support are expected to articulate. Focused visual review
shows no nose leakage. Therefore M7D is accepted as the temporal compositor
contract.

This acceptance does not claim final visual realism. The unchanged M7B
renderer still shows spatial texture/color seams in difficult frames because
it was trained on the earlier framewise mask distribution. The next milestone
is a short compatibility adaptation initialized from M7B, using
`tracked_transition_v4`, followed by a controlled spatial boundary comparison.

Artifacts:

```text
0325/runs/lower_face_generator_v2_m7d_temporal_summary/milestone7d_summary.json
0325/runs/lower_face_generator_v2_m7d_transition_d3_hdtf/AnnMarieBuerkle_0_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7d_transition_d3_hdtf/AnnMarieBuerkle_0_worst_frames.jpg
0325/runs/lower_face_generator_v2_m7d_transition_d3_voxceleb2/id00760_000000_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7d_transition_d3_voxceleb2/id00760_000000_worst_frames.jpg
```

### Milestone 7E: renderer compatibility adaptation accepted 2026-08-11

M7E initializes the unchanged 3,754,746-parameter renderer from the M7B best
checkpoint and adapts it for five 1,000-sample epochs using the accepted M7D
`tracked_transition_v4` contract. Epoch 3 is selected by the existing score.
The training schedule uses a sparse requested-frame transition cache with a
96-frame causal warm-up. It stores 9,595 complete mask entries in 136.3 MB and
avoids rebuilding clip-length geometry inside random-access DataLoader workers.

The unchanged M7B checkpoint was evaluated again on exactly the same M7D
validation frames and masks. This is the controlled compatibility comparison:

| Metric | M7B on M7D masks | M7E epoch 3 | Change |
|---|---:|---:|---:|
| Edit PSNR | 21.594 dB | 21.690 dB | +0.095 dB |
| Probe geometry error | 7.347 px | 7.152 px | -0.195 px |
| Boundary color L1 | 0.02282 | 0.02126 | -6.8% |
| Boundary gradient L1 | 0.01105 | 0.01055 | -4.5% |
| Upper-boundary color L1 | 0.01776 | 0.01521 | -14.3% |
| Upper-boundary gradient L1 | 0.00979 | 0.00896 | -8.5% |
| Lip gradient L1 | 0.03962 | 0.04015 | +1.3% |

The adapted checkpoint preserves the accepted temporal compositor contract:

| Metric | HDTF | VoxCeleb2 | Gate |
|---|---:|---:|---:|
| Upper-overlap IoU p05 | 0.954 | 0.911 | >= 0.90 |
| Soft alpha-target IoU p05 | 0.968 | 0.907 | >= 0.90 |
| Alpha temporal excess p95 | 0.0087 | 0.0110 | <= 0.06 |
| Upper RGB temporal excess p95 | 0.0060 | 0.0087 | <= 0.06 |

M7E is accepted as a renderer compatibility adaptation. It improves every
declared spatial boundary metric except lip-gradient error, which regresses by
1.3%. Visual inspection remains stricter than the aggregate metrics: difficult
strong-yaw VoxCeleb2 frames retain a horizontal low-frequency color/texture
seam. The next correction should explicitly estimate boundary-conditioned
low-frequency color and illumination and supervise paired pixels immediately
inside and outside the transition. M7E does not yet establish final realism or
cross-driving lip-sync quality.

Artifacts:

```text
0325/runs/lower_face_generator_v2_m7e_transition_adaptation/checkpoint_best.pth
0325/runs/lower_face_generator_v2_m7e_m7b_baseline_eval/evaluation.json
0325/runs/lower_face_generator_v2_m7e_summary/m7e_temporal_summary.json
0325/runs/lower_face_generator_v2_m7e_comparison/hdtf_m7b_vs_m7e_h264.mp4
0325/runs/lower_face_generator_v2_m7e_comparison/voxceleb2_m7b_vs_m7e_h264.mp4
```

### Milestone 7F: boundary-conditioned low-frequency correction qualified pass 2026-08-11

M7F adds a 4,356-parameter correction module to the M7E renderer. It reads
15-pixel low-pass source and completion RGB, their difference, the transported
upper-overlap support, and its deterministic alpha target. A zero-initialized
learned residual augments a conservative analytic color transfer. The result
is spatially low-passed again and can act only inside the upper transition.
Its envelope falls to zero toward the generated interior, and a seven-pixel
dilation of the lip/oral mask explicitly prevents correction of lip and teeth
detail. Exact source authority outside the edit support is unchanged.

The new paired-context objective gathers source color immediately outside the
upper seam with normalized local pooling and transports that context into the
soft inner transition. The correction is lightly regularized. M7F warm-starts
M7E and trains for five bounded epochs of 1,000 samples each. Epoch 5 is
selected. The matched comparison uses the same 200 held-out frames, references,
and `tracked_transition_v4` masks:

| Metric | M7E epoch 3 | M7F epoch 5 | Change |
|---|---:|---:|---:|
| Edit PSNR | 21.690 dB | 21.620 dB | -0.069 dB |
| Probe geometry error | 7.152 px | 7.150 px | -0.002 px |
| Lip geometry error | 5.396 px | 5.461 px | +0.065 px |
| Teeth MAE | 0.1584 | 0.1574 | -0.0010 |
| Lip gradient L1 | 0.04015 | 0.03966 | -1.2% |
| Boundary color L1 | 0.02126 | 0.01777 | -16.4% |
| Boundary gradient L1 | 0.01055 | 0.01016 | -3.7% |
| Upper-boundary color L1 | 0.01521 | 0.01010 | -33.6% |
| Upper-boundary gradient L1 | 0.00896 | 0.00838 | -6.6% |
| Paired outer/inner color L1 | 0.04049 | 0.03960 | -2.2% |

The transported compositor remains temporally stable. Upper-composite temporal
excess p95 improves from `0.00602` to `0.00507` on HDTF and from `0.00871` to
`0.00769` on VoxCeleb2. Hard overlap, soft overlap, curve, and deterministic
alpha gates remain passed in both domains. All 28 focused V2 tests pass.

This is a qualified pass. The declared M7F gates pass, and visual inspection
confirms a subtler low-frequency seam. Strong-yaw VoxCeleb2 frames still show
structural mismatch, while lip detail remains limited by the undertrained RGB
renderer. The paired-context loss is not credited as the primary improvement:
its metric changes by only 2.2%, whereas the explicit correction mechanism
drives the larger same-location boundary gain.

The aggregate PSNR budget hides a domain asymmetry: HDTF improves by `0.086`
dB while VoxCeleb2 regresses by `0.170` dB. M8 checkpoint selection must report
both domains independently and must not accept an aggregate-only improvement.

M7F freezes the architecture for Milestone 8. The next run must be sustained
mixed-domain training rather than another 1,000-sample compatibility pilot.
M8 should review checkpoints at 10k, 25k, and 50k optimizer steps and target at
least 100k steps with identity-balanced sampling and held-out cross-driving
validation.

Artifacts:

```text
0325/runs/lower_face_generator_v2_m7f_boundary_lowfreq_clean/checkpoint_best.pth
0325/runs/lower_face_generator_v2_m7f_comparison/milestone7f_report.json
0325/runs/lower_face_generator_v2_m7f_comparison/m7e_vs_m7f_sheet.jpg
0325/runs/lower_face_generator_v2_m7f_comparison/hdtf_m7e_vs_m7f_h264.mp4
0325/runs/lower_face_generator_v2_m7f_comparison/voxceleb2_m7e_vs_m7f_h264.mp4
0325/runs/lower_face_generator_v2_m7f_temporal_hdtf_clean/AnnMarieBuerkle_0_temporal_audit_h264.mp4
0325/runs/lower_face_generator_v2_m7f_temporal_voxceleb2_clean/id00760_000000_temporal_audit_h264.mp4
```

### Milestone 8: sustained full-pool mixed-domain frame training accepted 2026-08-12

M8 replaces the 50-identity pilot split with every accepted indexed training
clip while preserving the official identity-disjoint validation split:

| Split | HDTF identities | VoxCeleb2 identities | Clips | Frames |
|---|---:|---:|---:|---:|
| Train | 313 | 650 | 4,566 | 1,962,333 |
| Validation | 17 | 36 | 254 | 98,362 |

The clean M7F epoch-5 checkpoint initializes the run. Twenty reporting
intervals each sample 10,000 identity-balanced frames with batch size two,
giving exactly 100,000 optimizer steps. Permanent checkpoints are written at
10k, 25k, 50k, and 100k steps. Best-checkpoint selection uses the worse of the
HDTF and VoxCeleb2 scores rather than the aggregate score.

The accepted tracked transition is cached for the deterministic training
schedule before optimization. The plan contains 309,657 requested target/source
frames and 1,952,769 causal work frames. The cache builder processes clips in
parallel and writes complete masks in one pass.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_lower_face_generator_v2_m8_full.ps1 -Phase all
```

The full-data preflight passed: M7F checkpoint loading, full split sampling,
complete transition-cache reads, optimization, validation over all 53 held-out
identities, global-step bookkeeping, and worst-domain selection all execute
successfully.

The run completed all 100,000 optimizer steps. Its term `epoch` denotes a
10,000-sample identity-balanced reporting interval, not an exhaustive traversal
of all 1,962,333 eligible training frames. It therefore presents 200,000 target
samples in total, or at most 10.2% of one nominal full-frame pass before random
repetition. `full` in this milestone means that every accepted training identity
and clip is eligible, not that every frame is consumed.

A matched acceptance evaluation replays the same 1,060 deterministic held-out
samples through M7F and every permanent M8 checkpoint. It uses 20 frames per
validation identity, the same independent same-clip source/reference contract,
the accepted `tracked_transition_v4` cache, and official AlexNet LPIPS. The
worst-domain checkpoint score rises through step 95,000 and regresses at step
100,000, selecting `checkpoint_best.pth` from epoch 19.

| Metric | M7F | M8 step 95k | Change |
|---|---:|---:|---:|
| Edit PSNR | 20.181 dB | 20.811 dB | +0.629 dB |
| Edit SSIM | 0.6049 | 0.6357 | +0.0307 |
| Edit LPIPS Alex | 0.1222 | 0.1189 | -0.0033 |
| Lip/oral LPIPS Alex | 0.0294 | 0.0270 | -0.0024 |
| Probe geometry error | 9.223 px | 8.215 px | -1.008 px |
| Lip error | 7.009 px | 5.894 px | -1.115 px |
| Jaw error | 13.390 px | 12.635 px | -0.755 px |
| Flesh error | 9.257 px | 8.217 px | -1.040 px |
| Teeth MAE | 0.1908 | 0.1546 | -0.0361 |
| Boundary color L1 | 0.02134 | 0.01797 | -15.8% |
| Upper-boundary color L1 | 0.01254 | 0.00984 | -21.5% |
| Exterior maximum error | 0 | 0 | unchanged |

Both domains improve independently. HDTF edit PSNR increases by 0.585 dB and
VoxCeleb2 by 0.641 dB; probe geometry error decreases by 0.622 px and 1.190 px,
respectively. The full-pool frame-training gate is therefore accepted.

This does not establish final visual realism. The fixed comparison sheet still
shows soft oral texture and occasional horizontal transition/structure mismatch.
It also does not substitute for the planned lip-only versus lower-face training
ablation. An exhaustive 1.96-million-frame pass is not justified solely by the
current history because validation peaks at 95k and declines at 100k.

Accepted checkpoint and evaluation artifacts:

```text
0325/runs/lower_face_generator_v2_m8_full/training/checkpoint_best.pth
0325/runs/lower_face_generator_v2_m8_acceptance/m8_acceptance_report.json
0325/runs/lower_face_generator_v2_m8_acceptance/m8_acceptance_metrics.csv
0325/runs/lower_face_generator_v2_m8_acceptance/m8_checkpoint_comparison.jpg
```

The next active architecture milestone is the original Milestone 5: contiguous
16-frame temporal training initialized from the accepted M8 step-95k checkpoint.
Audio-motion integration remains blocked until temporal RGB, landmark velocity,
motion-amplitude, and alpha/ring flicker gates pass.

### Milestone 9: causal 16-frame temporal adaptation implemented 2026-08-12

M9 implements the original plan's Milestone 5 without altering the accepted M8
frame renderer or compositor contract. The initial stage freezes all 3,759,102
M8 parameters and trains a 19,686-parameter causal residual adapter. The adapter
operates at quarter spatial resolution over a 16-frame window and predicts only:

```text
residual completion flow: at most 2 px
residual RGB:             at most 0.08
residual ring alpha:      at most 0.08
```

Its output head is zero-initialized, so an untrained temporal checkpoint is
exactly equivalent to M8. Corrections are constrained by the accepted edit and
nose-exclusion masks. Upper transported alpha remains deterministic, and pixels
outside the edit support remain exactly source-authoritative. Causal temporal
padding prevents future frames from conditioning the current output.

The sequence loader corrects two frame-loader behaviors that would otherwise
manufacture flicker. A single contiguous source segment is selected for the
entire target window rather than choosing an independent offset per frame. One
five-reference articulation bank, selected at the center frame, is also fixed
for all 16 frames. Target/source windows remain same-identity and same-clip, but
are temporally separated whenever clip length permits.

Training objectives are:

```text
L_frame_rgb             masked per-frame reconstruction
L_temporal_rgb          rigid-face-aligned predicted versus GT RGB velocity
L_landmark_velocity     frozen-probe lower-face velocity supervision
L_flow_acceleration     residual-flow second-difference regularization
L_alpha_temporal        ring-alpha velocity regularization
L_correction            small residual-flow/RGB/alpha prior
```

Rigid temporal alignment is estimated from the existing eye/nose stability
anchors. Motion-amplitude ratio is reported independently so temporal losses
cannot pass by collapsing real jaw and lip movement.

The bounded full-contract preflight used two training sequences and one fixed
validation sequence for every held-out identity:

| Property | Result |
|---|---:|
| Sequence length | 16 frames |
| Validation sequences | 53 |
| Cached requested frames | 1,760 |
| Temporal RGB residual error | 0.03448 |
| Landmark velocity loss | 0.07487 |
| Predicted/GT motion amplitude | 0.970 |
| HDTF motion amplitude | 0.962 |
| VoxCeleb2 motion amplitude | 0.974 |
| Focused automated tests | 33 passed |

This preflight qualifies implementation and memory behavior only. Two training
sequences cannot establish a quality gain. The sustained foreground run is:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_lower_face_generator_v2_m9_temporal.ps1 `
  -Phase all `
  -Epochs 5 `
  -SamplesPerEpoch 1000 `
  -ValSamplesPerIdentity 1 `
  -BatchSize 1 `
  -FrameChunk 2
```

Artifacts and interfaces:

```text
0325/src/lower_face_generator_v2/temporal.py
0325/src/lower_face_generator_v2/temporal_losses.py
0325/scripts/train_lower_face_generator_v2_temporal.py
0325/scripts/train_lower_face_generator_v2_m9_temporal.ps1
0325/runs/_m9_temporal_preflight/training/evaluation.json
0325/runs/_m9_temporal_preflight/training/preview_epoch_001.jpg
```

M9 remains open until sustained training is compared against M8 on the same
contiguous sequences and passes temporal residual, landmark velocity, motion
amplitude, per-frame quality, exterior exactness, and slow-motion visual gates.

#### M9 sustained run and matched evaluation 2026-08-12

The five-epoch schedule completed 5,000 identity-balanced 16-frame sequences.
Epoch 5 is selected. A matched audit then replayed the same 53 identity-disjoint
validation sequences through the embedded M8 frame output and M9 temporal output:

| Metric | M8 frame | M9 temporal | Change |
|---|---:|---:|---:|
| Edit PSNR | 20.307 dB | 20.846 dB | +0.539 dB |
| Edit SSIM | 0.6114 | 0.6209 | +0.0096 |
| Edit LPIPS Alex | 0.13034 | 0.13391 | +0.00357, worse |
| Motion-aligned temporal RGB | 0.03473 | 0.03411 | -1.79% |
| Landmark velocity loss | 0.07602 | 0.07531 | -0.93% |
| Predicted/GT motion amplitude | 0.9737 | 0.9743 | preserved |
| Alpha temporal excess | 0.04320 | 0.00355 | -91.8% |
| Exterior maximum error | 0 | 0 | exact |

M9 passes temporal RGB, landmark velocity, motion amplitude, PSNR, alpha, and
exterior gates. It fails the LPIPS regression tolerance (`+0.002` maximum).
The combination of higher PSNR/SSIM and worse LPIPS indicates that the low-
resolution residual flow/RGB path is trading perceptual detail for smoother
pixel reconstruction. M9 is therefore qualified but not accepted.

The next revision must add explicit lip/oral detail preservation before audio
integration. The bounded approach is a short M9 warm-start adaptation with
lip/oral gradient or Laplacian supervision and M8 high-frequency distillation;
the temporal flow limit should also be ablated at one versus two pixels. Stable
SyncNet and audio-motion integration remain blocked until matched LPIPS returns
within tolerance without losing the measured temporal gains.

```text
0325/runs/lower_face_generator_v2_m9_temporal/checkpoint_best.pth
0325/runs/lower_face_generator_v2_m9_acceptance/m9_acceptance_report.json
0325/runs/lower_face_generator_v2_m9_acceptance/hdtf_m8_vs_m9_025x_h264.mp4
0325/runs/lower_face_generator_v2_m9_acceptance/voxceleb2_m8_vs_m9_025x_h264.mp4
```

### Milestone 9B: perceptual-detail preservation adaptation prepared 2026-08-12

M9B warm-starts the qualified M9 epoch-5 adapter while leaving M8 frozen. It
reduces maximum temporal residual flow from two pixels to one and adds:

```text
full-window lip/oral Laplacian reconstruction       weight 0.20
full-window M8 high-frequency detail distillation  weight 0.05
official AlexNet LPIPS on four sampled frames       weight 0.05
```

The LPIPS frames are evenly spaced across each 16-frame sequence. This makes
the failed acceptance metric directly trainable without retaining all sixteen
AlexNet feature graphs. M8 detail distillation constrains the adapter from
obtaining a lower pixel loss by discarding pre-existing high frequencies.

The bounded warm-start preflight passes checkpoint compatibility, forward and
backward propagation through LPIPS, both-domain validation, and memory. Motion
amplitude remains `0.974` of GT. All 33 focused tests pass. This qualifies the
implementation only; two smoke sequences do not establish a detail gain.

The sustained schedule contains 3,000 sequences, 93,198 requested cached frames,
and 301,362 causal cache work frames:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_lower_face_generator_v2_m9b_detail.ps1 `
  -Phase all `
  -Epochs 3 `
  -SamplesPerEpoch 1000 `
  -ValSamplesPerIdentity 1 `
  -BatchSize 1 `
  -FrameChunk 2
```

M9B acceptance must use the same 53-sequence M8-versus-temporal evaluator. It
must bring LPIPS regression within `+0.002`, retain the M9 temporal RGB gain,
keep motion amplitude within `[0.85, 1.15]`, regress PSNR by no more than
`0.1 dB`, and preserve exact exterior pixels.

#### M9B sustained result: qualified near-pass 2026-08-12

The three-epoch schedule completed and selected epoch 3. Matched evaluation on
the same 53 held-out sequences gives:

| Metric | M8 | M9 | M9B |
|---|---:|---:|---:|
| Edit PSNR | 20.307 dB | 20.846 dB | 20.870 dB |
| Edit SSIM | 0.6114 | 0.6209 | 0.6225 |
| Edit LPIPS Alex | 0.13034 | 0.13391 | 0.13270 |
| Motion-aligned temporal RGB | 0.03473 | 0.03411 | 0.03400 |
| Landmark velocity loss | 0.07602 | 0.07531 | 0.07642 |
| Predicted/GT motion amplitude | 0.9737 | 0.9743 | 0.9781 |
| Alpha temporal excess | 0.04320 | 0.00355 | 0.00355 |
| Exterior maximum error | 0 | 0 | 0 |

M9B recovers `0.00121` LPIPS from M9 while improving PSNR, SSIM, and temporal
RGB again. It nevertheless misses the declared M8-plus-0.002 LPIPS ceiling by
`0.00036`, so the formal all-pass gate remains false. HDTF and VoxCeleb2 miss
by nearly the same amount (`0.00039` and `0.00035`), ruling out a single-domain
regression. Motion and exact exterior authority remain intact.

This is a qualified near-pass, not an accepted milestone. Slow-motion review
shows a small detail recovery but retains the pre-existing soft oral texture and
horizontal lower-face transition. Another low-capacity temporal loss adjustment
is unlikely to resolve those frame-renderer artifacts. The evidence now supports
the planned higher-capacity frame renderer, especially its full-resolution lip/
oral detail decoder, while preserving M9B as the temporal initialization and
ablation baseline.

The approved next-capacity architecture and staged gates are specified in:

```text
0325/docs/LOWER_FACE_GENERATOR_V3_CAPACITY_PLAN.md
```

Implementation proceeds through V3A exact initialization, V3B one-identity
overfit, and V3C 50-identity ablation before any full-pool V3 training. Audio
integration remains blocked until V3 temporal transplant passes.

V3A was implemented and profiled on 2026-08-12. The 11.93M-parameter model is
exactly equivalent to M8 at initialization and uses 5.27 GiB peak allocated
VRAM for an AMP forward/backward pass. Its eight-pair fixed-context baseline
realizes only 24.9% of requested geometry displacement. V3B therefore targets
articulation authority before perceptual-detail training; see section 11 of the
V3 capacity plan for code, metrics, and artifacts.

```text
0325/runs/lower_face_generator_v2_m9b_detail/checkpoint_best.pth
0325/runs/lower_face_generator_v2_m9b_acceptance/m9_acceptance_report.json
0325/runs/lower_face_generator_v2_m9b_acceptance/hdtf_m8_vs_m9_025x_h264.mp4
0325/runs/lower_face_generator_v2_m9b_acceptance/voxceleb2_m8_vs_m9_025x_h264.mp4
```
