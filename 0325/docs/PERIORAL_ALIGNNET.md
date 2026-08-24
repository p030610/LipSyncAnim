# Geometry-Anchored Perioral AlignNet

## Purpose

The AlignNet registers a generated mouth candidate to the original source face without allowing a learned compositor to move the requested mouth arbitrarily. It runs after the frozen V8 ROI generator and conditional GFPGAN.

```text
audio -> frontalized geometry81
geometry81 + source projection63 -> generated ROI
generated ROI -> conditional GFPGAN candidate
candidate + original face + source/generated geometry -> AlignNet
```

## Important V1 Limitation And V2 Fix

V1 did not implement phoneme-dependent anatomical placement. `geometry81` is
centered on the lip-corner midpoint, while cross-driving reused the source
frame's `projection63`. Consequently, a driving phoneme could alter contour
shape but could not reliably move the complete mouth relative to the eyes,
nose, or jaw. Residual image flow after rendering cannot recover information
that was removed before rendering.

V2 inserts an articulatory projection stage before V8:

```text
MediaPipe 3D mouth midpoint relative to rigid eye midpoint
  -> inverse head rotation
  -> interocular scale normalization
  -> subtract identity neutral anchor
  -> mouth_expression_delta3

driving geometry81 -> ArticulatoryAnchorNet -> target delta3
source geometry81  -> ArticulatoryAnchorNet -> source delta3
source projection63 + (target - source) delta3
  -> expression-aware projection63
  -> V8 ROI generation
  -> conditional GFPGAN
  -> AlignNet residual registration/completion
```

This distinction is intentional: ArticulatoryAnchorNet decides where the mouth
belongs for the requested phoneme; AlignNet only corrects residual candidate
registration and the source/candidate boundary.

The previous Nancy/Chris run confirms the failure numerically. Under the source
projection, driving geometry changed the projected corner midpoint by only
0.27 px median and 0.85 px at p95 vertically. Most observed midpoint motion
came from the original source projection, not the driving phoneme.

Existing frontal2d metadata must be regenerated once to add
`mouth_expression_delta3.npy` and `mouth_expression_face_scale.npy`. Then train:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_articulatory_anchor.ps1 -Epochs 30
```

Pass `--articulatory-anchor-checkpoint` to full-pipeline inference. The adjusted
projection is used by V8 and conditional GFPGAN; the unmodified source
projection is retained separately for old-mouth removal in AlignNet.

## Spatial Contract

`projection63` supplies the base placement. AlignNet predicts only a bounded residual flow, confidence, completion RGB, and transition alpha.

```text
M_core   = eroded generated lip mask
M_union  = dilated union(source lip, generated lip)
M_hole   = opaque union interior - M_core
M_ring   = narrow outer transition
```

- Generated mouth detail is retained in `M_core`.
- Feature warping is limited to `max_flow_pixels`, six pixels by default.
- Low-confidence/disoccluded pixels in `M_hole` are produced by the completion branch.
- Only `M_ring` has learned fractional alpha.
- Pixels outside `M_union` are copied from the original source.
- Rectangular V8 alpha is accepted only near source/generated lip contours, preventing ROI corners from expanding the edit.

## Model

The source context and generated candidate have separate four-level encoders. The bottleneck predicts residual flow and confidence. Candidate features are warped at every scale and fused with masked source-context features by a decoder. The mouth core uses the aligned candidate; the hole uses confidence-weighted candidate/completion features.

Training uses intact HDTF target faces and frozen generated candidates. It also inserts a mouth from another frame of the same identity into the source context while retaining the intact current frame as ground truth. This explicitly teaches removal of an old mouth whose shape differs from the requested mouth. Synthetic translation, rotation, and scale perturbations provide known registration flow.

Losses include region-weighted Charbonnier reconstruction, hole/ring reconstruction, edge and Laplacian losses, exact outside preservation, supervised flow EPE, flow smoothness, core flow anchoring, confidence calibration, alpha regularization, and the frozen RGB-to-geometry probe.

## Prepare Candidates

Cache outputs from the freshly trained conditional GFPGAN:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\cache_perioral_alignnet_candidates.ps1
```

The default pilot caches 10,000 training and 1,000 validation candidates. Reduce `TrainSamples` and `ValSamples` for a first experiment.

## Train

Foreground command:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_perioral_alignnet.ps1 `
  -Epochs 10 `
  -BatchSize 8 `
  -NumWorkers 2
```

Resume without repeating completed epochs:

```powershell
.\0325\scripts\train_perioral_alignnet.ps1 `
  -Epochs 20 `
  -ResumeCheckpoint "0325\runs\perioral_alignnet_v1\checkpoint_last.pth"
```

Render a stage-by-stage QA sheet from the best checkpoint:

```powershell
python -u -m perioral_alignment.visualize `
  --manifest 0325\runs\perioral_alignnet_dataset_v1\manifest_val.jsonl `
  --checkpoint 0325\runs\perioral_alignnet_v1\checkpoint_best.pth `
  --output 0325\runs\perioral_alignnet_v1\qa_sheet.jpg
```

## Full-Pipeline Inference

After training, add the checkpoint to the existing cross-audio command:

```powershell
python -u 0325\scripts\run_hdtf_cross_audio_full_pipeline.py `
  --source-clip NancyPelosi0_0 `
  --driver-clip ChrisCoons_0 `
  --roi-checkpoint 0325\runs\pose_aware_roi_generator_v8_base80_scratch\checkpoint_best.pth `
  --audio-geometry-checkpoint 0325\runs\hdtf_audio_geometry_frontal2d_v2\checkpoint_best.pth `
  --conditional-gfpgan-checkpoint 0325\runs\conditional_gfpgan_v2_fast_stage_b_sync\checkpoint_best.pth `
  --alignnet-checkpoint 0325\runs\perioral_alignnet_v1\checkpoint_best.pth `
  --out-dir 0325\runs\hdtf_cross_audio_alignnet
```

The pipeline additionally writes `alignnet_masks_h264.mp4`: red is the retained generated core, green is learned completion/hole support, and blue is the transition ring.

## Required Ablation

Compare projection-only alpha compositing, residual RGB flow, multi-scale feature flow, confidence-guided completion, and temporal training. Report mouth geometry error separately from ring PSNR/LPIPS so a smooth but incorrectly shaped mouth cannot be scored as an improvement.
