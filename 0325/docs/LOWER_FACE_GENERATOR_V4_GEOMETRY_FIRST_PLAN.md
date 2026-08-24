# Lower-Face Generator V4 Geometry-First Plan

## Decision

V3B proved that residual refinement after M8 cannot increase geometry authority
without sacrificing reconstruction. V4 therefore makes geometry generate the
spatial lower-face structure before identity RGB is decoded.

## V4A: Geometry-Only Structure

Inputs:

```text
projected target lower-face points [93,2]
canonical geometry81 and teeth
optional geometry93x3, projection19, and pose6 metadata
```

No source or reference RGB enters V4A. The geometry rasterizer creates target,
lip, jaw, and flesh heatmaps plus coordinates and teeth conditioning. A U-Net
predicts:

```text
lip/oral support
jaw/flesh motion support
complete editable lower-face support
structure confidence
```

The dataset does not provide a reliable independent oral-cavity segmentation,
so V4A does not invent one. That label may be introduced later only through an
audited parser or explicit annotation.

## V4A Result 2026-08-13

One-identity, eight-articulation overfit completed with 3,132,132 parameters.
The model contains no source/reference encoder.

| Metric | Initial | Final |
|---|---:|---:|
| Lip/oral IoU | 0.047 | 0.990 |
| Motion IoU | 0.007 | 0.990 |
| Edit IoU | 0.000 | 0.994 |
| Eight-way target retrieval | 0.125 | 1.000 |
| Counterfactual response ratio | 0.002 | 0.902 |

V4A passes the overfit gates. This establishes representational capacity and
geometry authority on the diagnostic identity, not held-out generalization.

Artifacts:

```text
0325/src/lower_face_generator_v2/structure_v4.py
0325/scripts/train_lower_face_structure_v4a.py
0325/scripts/train_lower_face_structure_v4a.ps1
0325/tests/test_lower_face_v4_structure.py
0325/runs/lower_face_structure_v4a_overfit_final/checkpoint_best.pth
0325/runs/lower_face_structure_v4a_overfit_final/summary.json
0325/runs/lower_face_structure_v4a_overfit_final/preview_step_000200.jpg
```

## Next Milestone: V4A-50 Before RGB

V4B texture synthesis is provisionally unblocked by the overfit result, but a
50-identity geometry-only pilot must run first. It reports HDTF and VoxCeleb2
separately and adds geometry-map ablations. Gate:

- lip/oral IoU at least 0.85 in both domains;
- motion and edit IoU at least 0.90 in both domains;
- target retrieval at least 0.90;
- counterfactual response at least 0.80;
- geometry-shuffled ablation materially degrades all structure metrics.

Only a passing held-out V4A-50 proceeds to V4B.

### V4A-50 Result (2026-08-13)

The mixed-domain pilot passed after the first complete 5,000-sample epoch. The
model was initialized from the V4A geometry-only overfit checkpoint, then
trained with domain/identity-balanced sampling over 50 training identities.
Evaluation used cached frames from 10 identity-disjoint validation identities
(five HDTF and five VoxCeleb2). No RGB, source frame, reference frame, or audio
feature was available to this model.

| Metric | HDTF | VoxCeleb2 | Gate |
|---|---:|---:|---:|
| Lip/oral IoU | 0.9728 | 0.9462 | >= 0.85 |
| Motion IoU | 0.9550 | 0.9052 | >= 0.90 |
| Edit IoU | 0.9611 | 0.9209 | >= 0.90 |

Global counterfactual metrics:

- target retrieval accuracy: `1.0000`;
- counterfactual response ratio: `0.9097`;
- geometry-shuffled IoU drops: HDTF `0.4746 / 0.2891 / 0.1994` and
  VoxCeleb2 `0.3460 / 0.2312 / 0.1515` for lip, motion, and edit respectively.

All gates passed. Training was stopped at this point rather than spending the
remaining pilot epochs after the acceptance criterion had already been met.

Implementation and artifacts:

```text
0325/src/lower_face_generator_v2/structure_dataset_v4.py
0325/scripts/train_lower_face_structure_v4a_mixed50.py
0325/scripts/train_lower_face_structure_v4a_mixed50.ps1
0325/runs/lower_face_structure_v4a_mixed50/checkpoint_best.pth
0325/runs/lower_face_structure_v4a_mixed50/history.json
0325/runs/lower_face_structure_v4a_mixed50/summary.json
0325/runs/lower_face_structure_v4a_mixed50/preview_epoch_001.jpg
```

Reproduction command:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_lower_face_structure_v4a_mixed50.ps1 `
  -Epochs 5 `
  -SamplesPerEpoch 5000 `
  -BatchSize 8 `
  -NumWorkers 2
```

## V4B: Geometry-Indexed Texture Decoder

V4B will consume frozen or warm-started V4A structure features. Source and five
references provide identity texture, but texture features are sampled or
attention-indexed by the geometry structure field. Required counterfactual:

```text
fixed geometry + changed references -> texture changes, structure remains
fixed references + changed geometry -> structure and articulation change
```

V4B cannot be accepted unless rendered geometry recovers the supplied V4A
structure and correct geometry beats shuffled geometry without an RGB-probe
training shortcut.

### V4B Result (2026-08-13)

V4B is implemented as a 3,943,948-parameter trainable texture network over the
frozen 3,132,132-parameter V4A structure model. It does not use the RGB geometry
probe as a training loss. The probe is held out for validation only.

Reference appearance is spatially indexed as follows:

```text
five reference RGB frames + five reference landmark sets
    -> multi-scale reference features
    -> gather feature tokens at reference landmarks
    -> per-landmark geometry attention across five references
    -> splat tokens at target landmarks

full-resolution reference RGB
    -> target-to-reference dense landmark flow at 1/4 scale
    -> full-resolution bilinear warp
    -> spatial five-reference fusion

frozen V4A structure + masked source + indexed reference features
    -> direct completion RGB + learned reference skip
    -> reference skip preserved on static skin
    -> direct completion emphasized on moving perioral flesh
    -> reference detail restored inside target lip/oral support
    -> frozen V4A edit alpha composite
```

Training includes two counterfactuals without an RGB-probe shortcut:

- correct geometry must reconstruct its target better than shuffled geometry;
- changing references may change texture, while low-frequency luminance
  structure inside the V4A motion support should remain stable.

Best held-out result, epoch 5, 60 samples per domain:

| Metric | HDTF | VoxCeleb2 | Gate |
|---|---:|---:|---:|
| Edit PSNR | 23.7058 dB | 22.1944 dB | >= 20 dB |
| Shuffled-geometry reconstruction disadvantage | 0.02783 | 0.01968 | >= 0.005 |
| Reference texture effect | 0.00990 | 0.01088 | >= 0.003 |
| Reference-swap geometry drift | 1.0408 px | 1.9450 px | <= 2 px |

All V4B control gates pass. The correct-geometry probe error is still
`7.48 px` on HDTF and `11.02 px` on VoxCeleb2, but shuffled geometry is much
worse (`17.10 px` and `19.87 px`). This confirms meaningful geometry authority,
not final landmark accuracy.

Visual audit limitation: the generated lower face can retain a low-frequency
color transition at the outer frozen V4A edit boundary. V4B is accepted as the
geometry-indexed texture milestone, but this checkpoint is not yet a final
compositor. The next stage must address boundary color/illumination calibration
without weakening the geometry counterfactuals.

Artifacts:

```text
0325/src/lower_face_generator_v2/texture_v4.py
0325/src/lower_face_generator_v2/structure_dataset_v4.py
0325/scripts/train_lower_face_texture_v4b.py
0325/scripts/train_lower_face_texture_v4b.ps1
0325/tests/test_lower_face_v4_texture.py
0325/runs/lower_face_texture_v4b_final/checkpoint_best.pth
0325/runs/lower_face_texture_v4b_final/summary.json
0325/runs/lower_face_texture_v4b_final/preview_epoch_005.jpg
```

## V4C: Boundary-Calibrated Compositor

V4C freezes the accepted V4B generator and changes only the transition between
its generated lower face and the source frame. It does not train against the
RGB geometry probe and it does not modify V4B inside the lip or eroded motion
authority core.

```text
frozen V4B completion
  + source RGB
  + ring / lip / motion / nose-exclusion masks
      -> robust paired skin-ring low-frequency color transform
      -> temporally filtered scale and bias (EMA 0.90)
      -> 13,899-parameter residual network, restricted to the outer ring
      -> four-level multiband composite
      -> exact V4B copy in lip + eroded motion authority core
      -> exact source copy outside the edit mask
```

The color estimator uses non-lip, non-nose pixels on the cached transition
ring. It estimates a clipped per-channel affine transform from robust weighted
means and standard deviations. Only its low-frequency correction is applied.
The learned residual is bounded to `0.06` RGB and multiplied by the ring and
nose-complement masks. Sequence inference can pass the previous color scale and
bias back into the model; adjacent-frame validation uses the same EMA rule.

### V4C Pilot Result (2026-08-13)

The first implementation copied the complete V4A motion mask after blending.
Visual QA rejected it because this also copied the seam and prevented the ring
network from learning. The corrected pilot protects only the lip plus an
eroded motion core and leaves a trainable transition band.

Best corrected pilot: epoch 3, 70 HDTF and 69 VoxCeleb2 held-out frames.

| Metric | HDTF | VoxCeleb2 |
|---|---:|---:|
| V4B boundary color error | 0.04937 | 0.05617 |
| V4C boundary color error | 0.03472 | 0.03796 |
| Boundary color reduction | 29.7% | 32.4% |
| V4B boundary gradient error | 0.02392 | 0.02186 |
| V4C boundary gradient error | 0.01548 | 0.01525 |
| Boundary gradient reduction | 35.3% | 30.2% |
| V4B edit PSNR | 23.8456 dB | 22.2054 dB |
| V4C edit PSNR | 23.5234 dB | 21.7643 dB |
| PSNR delta | -0.3222 dB | -0.4411 dB |
| Lip detail drift from V4B | 0.0000 | 0.0000 |
| Motion-authority pixel drift | 0.0000 | 0.0000 |
| RGB-probe geometry drift | 1.8964 px | 2.6158 px |
| Raw color-parameter jitter | 0.03150 | 0.03103 |
| EMA color-parameter jitter | 0.00343 | 0.00419 |

V4C passes the color, gradient, exact authority, lip-detail, and temporal
filters. It is **not accepted as the final compositor** because VoxCeleb2 RGB
probe drift exceeds the established `2 px` tolerance, edit PSNR decreases by
`0.32-0.44 dB`, and visual QA still finds an upper transition on difficult
pose and illumination pairs. The result demonstrates that boundary calibration
works, but a narrow post-hoc ring cannot fully repair a large appearance or
spatial mismatch already present in V4B.

The next stage should move transition prediction into a wider contextual
decoder. It should predict a spatially varying illumination field and alpha
from source context while retaining the explicit V4A/V4B motion-authority
contract. Acceptance must include full cross-driving videos, not frame sheets
alone.

Artifacts:

```text
0325/src/lower_face_generator_v2/compositor_v4.py
0325/scripts/train_lower_face_compositor_v4c.py
0325/scripts/train_lower_face_compositor_v4c.ps1
0325/tests/test_lower_face_v4_texture.py
0325/runs/lower_face_compositor_v4c_mixed50_v2/checkpoint_best.pth
0325/runs/lower_face_compositor_v4c_mixed50_v2/evaluation.json
0325/runs/lower_face_compositor_v4c_mixed50_v2/preview_epoch_003.jpg
```

## V4D: Wide-Context Illumination and Alpha Decoder

V4D tested the proposed wider contextual compositor. A 3,429,799-parameter
U-Net observes the complete 320x256 lower-face crop and predicts spatial RGB
gain, RGB bias, and alpha delta. Its outputs are restricted to a dilated
transition context. V4B remains frozen, source pixels remain exact outside the
edit support, and V4B pixels remain exact in the lip and protected motion core.

```text
source RGB + frozen V4B completion
  + source/generated low frequencies
  + edit/lip/motion/ring/nose/alpha masks
  + image coordinates
      -> five-level context encoder-decoder
      -> bounded spatial RGB gain [-0.10, 0.10]
      -> bounded spatial RGB bias [-0.08, 0.08]
      -> bounded ring alpha delta [-0.20, 0.20]
      -> four-level multiband blend
      -> exact V4B lip and motion-core override
```

The initial V4D authority contract was rejected because the protected motion
core touched the upper transition and restored the V4B seam after correction.
V4D-v2 subtracts a dilated transition guard from the motion authority and adds
explicit ring-alpha and upper-alpha supervision.

### V4D-v2 Result (2026-08-13)

Best checkpoint by the predefined seam score: epoch 3, evaluated on the same 70
HDTF and 69 VoxCeleb2 frames as V4C.

| Metric | HDTF | VoxCeleb2 |
|---|---:|---:|
| V4B boundary color error | 0.04954 | 0.05583 |
| V4D boundary color error | 0.00719 | 0.00968 |
| Boundary color reduction | 85.5% | 82.7% |
| V4B boundary gradient error | 0.02399 | 0.02175 |
| V4D boundary gradient error | 0.00773 | 0.00815 |
| Boundary gradient reduction | 67.8% | 62.5% |
| V4B edit PSNR | 23.8456 dB | 22.2054 dB |
| V4D edit PSNR | 22.8435 dB | 21.3612 dB |
| PSNR delta | -1.0020 dB | -0.8442 dB |
| Lip detail drift | 0.0000 | 0.0000 |
| Protected motion-core drift | 0.0000 | 0.0000 |
| RGB-probe geometry drift | 3.8462 px | 4.7255 px |
| Raw color-parameter jitter | 0.03150 | 0.03103 |
| EMA color-parameter jitter | 0.00343 | 0.00419 |

V4D is **rejected as the final compositor**. The seam losses are dramatically
lower, but the model satisfies them through an easy path: it introduces a
source-like transition strip and sacrifices target reconstruction. The RGB
geometry probe drift exceeds the 2 px gate in both domains, and edit PSNR loses
nearly 1 dB. Visual QA confirms that difficult cross-pose examples retain an
unnatural horizontal transition despite the favorable seam numbers.

This result falsifies the assumption that a post-hoc contextual blender can
repair the accepted V4B output by color and alpha alone. The remaining mismatch
contains generated geometry, texture, and illumination errors that must be
resolved before the final RGB image is produced.

## Roadmap Replacement: Coordinate-Contract Repair

The previously proposed V4E transition-aware decoder is superseded. A dataset
audit found that V4B-V4D use incompatible pixel coordinate systems:

```text
target frame -> target landmarks and cached target masks
randomly sampled source frame -> source RGB
source RGB * (1 - target edit mask)
target-space generated lower face -> composite onto source-space face
```

The source frame is sampled independently, typically 12-72 frames from the
target. Across the complete cached validation set, the measured mismatch is:

| Domain | Mean frame gap | Mean source-target landmark displacement |
|---|---:|---:|
| HDTF | 41.08 frames | 15.75 px |
| VoxCeleb2 | 37.83 frames | 24.04 px |

The worst audited VoxCeleb2 sample differs by `82.48 px`. This is not a direct
MediaPipe accuracy measurement. It proves that valid landmarks from different
frames are being treated as if their facial content occupied identical pixels.
The crop transform is clip-stable, but expression, jaw motion, and residual head
motion still move the face inside that 320x256 coordinate system.

Consequences:

- the source hole can be cut at the wrong facial location;
- generated target geometry can be pasted into a different source pose;
- boundary and geometry-probe metrics mix placement error with RGB quality;
- V4C/V4D optimize seams created partly by the invalid data contract;
- a larger decoder would learn around the error instead of correcting it.

V4A remains useful because its geometry-only targets and masks come from one
target frame. V4B, V4C, and V4D remain diagnostic artifacts, but their RGB
checkpoints are not accepted as foundations for final training.

### R0: Coordinate Audit and Dataset Contract Tests

Add explicit frame-space metadata to every sample:

```text
context_frame_index
target_frame_index
context_crop_transform
target_crop_transform
context_projection19
target_projection19
context_points_px
target_points_px
mask_coordinate_frame
```

The loader must reject a sample when an image and its mask do not share the same
declared frame/crop transform. Unit tests must reproduce the old bug and prove
that the corrected loader rejects it.

### R1: Same-Frame Reconstruction Dataset

Supervised RGB reconstruction will use:

```text
target RGB as source context RGB
  -> erase with target-frame native edit mask
  -> condition on target-frame projected geometry
five other same-identity frames -> appearance references only
target RGB -> reconstruction ground truth
```

This isolates inpainting and RGB generation quality from pose registration.
The source and target landmark displacement must be exactly zero by contract.

### R2: Source-Pose Geometry Reprojection

Cross-driving will never use the driving frame's ROI-space points directly.

```text
driving audio or driving frame
  -> canonical frontal geometry81

source frame
  -> native projection19 + pose + crop transform

canonical geometry81 + source projection
  -> driven lower-face landmarks in source-frame pixels
```

Reprojection must be verified against direct native landmarks before RGB
training. Required mean RMSE is below `0.5 px`; target is below `0.1 px`.

### R3: Source-Space Mask Regeneration

All compositing masks must be generated after reprojection in source pixels.
The edit support must safely remove the original articulation while covering the
driven articulation:

```text
union(source native lower-face support,
      driven projected lower-face support)
  - dilated source nose exclusion
  -> source-space inpaint/edit core
  -> source-space transition ring and alpha target
```

No cached target-frame mask may be applied directly to another source frame.
QA sheets must overlay source-native points, driven projected points, nose
exclusion, edit union, and final alpha on the actual source RGB.

### R0-R3 Result (2026-08-13)

The repaired contract is implemented as `lower_face_frame_space_v1`. V4 RGB
samples now use the target frame itself as context, mask, geometry, and
projection owner. Cross-driving is a separate source-space operation: canonical
driving geometry is projected through the source frame's projection19 and crop
affine, and the native lower-face mask is landmark-warped before union. A global
93-point convex hull was rejected by visual QA because it over-expanded the
editable region.

Complete validation-cache audit (`369` records):

| Metric | HDTF | VoxCeleb2 |
|---|---:|---:|
| Native projection replay RMSE | 0.0000026 px | 0.0000026 px |
| Legacy raw-driver displacement | 15.57 px | 23.98 px |
| Driven editable-control coverage | 100.00% | 99.88% |
| Native edit area | 26.75% | 24.87% |
| Source/driven union edit area | 32.01% | 29.83% |

All automated gates pass, and the QA sheet shows one contiguous anatomical
lower-face region without disconnected landmark islands.

Artifacts:

```text
0325/src/lower_face_generator_v2/coordinate_contract.py
0325/src/lower_face_generator_v2/source_space.py
0325/scripts/audit_v4_coordinate_contract.py
0325/scripts/audit_source_space_reprojection.py
0325/tests/test_lower_face_coordinate_contract.py
0325/runs/lower_face_coordinate_contract_r0/
0325/runs/lower_face_source_space_r2_r3/
```

### R4: Retrain the RGB Baseline

Retrain V4B from the accepted V4A structure checkpoint using the corrected
same-frame reconstruction dataset. Begin with deterministic alpha and no V4C or
V4D compositor. Required controls:

- correct geometry versus shuffled geometry;
- one versus five appearance references;
- direct projected landmark recovery;
- HDTF and VoxCeleb2 reported separately;
- same-frame reconstruction and held-out cross-driving reported separately.

The R4 checkpoint format stores the coordinate-contract version and refuses to
resume legacy V4B weights. Only the accepted frozen V4A structure checkpoint is
reused; all RGB texture weights start from scratch.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_lower_face_texture_v4b_coordinate_fixed.ps1
```

### R4 Result (2026-08-13)

Full five-epoch coordinate-fixed training completed in approximately 26
minutes on an RTX 4070. Epoch 4 is the accepted checkpoint; epoch 5 reduced
geometry error slightly but regressed reconstruction PSNR.

| Metric | HDTF | VoxCeleb2 |
|---|---:|---:|
| Edit PSNR | 26.0746 dB | 24.8089 dB |
| RGB-probe geometry error | 4.4884 px | 5.9270 px |
| Shuffled-geometry probe error | 13.7690 px | 15.6972 px |
| Shuffled reconstruction disadvantage | 0.03156 | 0.01826 |
| Reference-swap geometry drift | 0.5492 px | 0.9658 px |

All R4 control gates pass. This is the first accepted RGB checkpoint under the
repaired coordinate contract:

```text
0325/runs/lower_face_texture_v4b_coordinate_fixed/checkpoint_best.pth
```

### R5: Aligned Cross-Driving Acceptance

Before another blending model is introduced, render full videos containing:

```text
source RGB
source-native geometry
canonical driving geometry
source-projected driving geometry
source-space union mask
raw generated lower face
deterministic composite
```

Acceptance requires no systematic translation, scale, roll, or jaw-anchor
offset; no mask clipping of source or driven articulation; and stable placement
through head motion. Only after this gate passes may transition-aware joint RGB
decoding be reconsidered as R6.

### R5 Result (2026-08-13)

R5 uses held-out, time-shifted same-identity articulation to isolate placement
from audio-regression and cross-identity shape errors. Each review frame shows
source-native geometry, canonical driving geometry, source-pose reprojection,
the source/driven union mask, erased context, raw completion, deterministic
composite, and feather alpha.

| Sequence | Domain | Frames | Minimum legal-control coverage | Added union area |
|---|---|---:|---:|---:|
| AnnMarieBuerkle_0 | HDTF | 150 | 100.00% | 4.89% |
| id00996_000000 | VoxCeleb2 | 150 | 100.00% | 4.39% |

The placement gate passes. Visual QA finds no systematic translation, scale,
roll, or jaw-anchor offset. Nose-protected controls are excluded from the
coverage denominator because the edit contract explicitly forbids modifying
those pixels.

R5 does **not** establish final visual quality. The raw completion remains soft,
and the VoxCeleb2 sequence shows identity/texture drift despite correct spatial
placement. R6 must therefore improve identity-preserving joint RGB decoding;
another post-hoc mask or alpha network is not the appropriate response.

```powershell
python 0325\scripts\render_lower_face_v4_r5_alignment.py `
  --frames 150 `
  --output-dir 0325\runs\lower_face_v4_r5_alignment
```

Artifacts:

```text
0325/scripts/render_lower_face_v4_r5_alignment.py
0325/runs/lower_face_v4_r5_alignment/summary.json
0325/runs/lower_face_v4_r5_alignment/r5_alignment_contact_sheet.jpg
```

### R6: Transition-Aware Joint RGB Decoder

R6 is conditional on R0-R5 passing. Source context must enter before RGB
generation so articulation and surrounding skin are synthesized together.
Boundary losses remain secondary to full-edit reconstruction, perceptual detail,
geometry counterfactuals, identity preservation, and temporal consistency. R5
shows that this stage must solve soft texture and reference-identity drift while
retaining the now-correct source-space projection and union-mask contract.

Artifacts:

```text
0325/src/lower_face_generator_v2/compositor_v4d.py
0325/scripts/train_lower_face_compositor_v4d.ps1
0325/runs/lower_face_compositor_v4d_mixed50_v2/checkpoint_best.pth
0325/runs/lower_face_compositor_v4d_mixed50_v2/summary.json
0325/runs/lower_face_compositor_v4d_mixed50_v2/preview_epoch_003.jpg
```

### R6A Result: Frozen-R4 Identity/Detail Residual Pilot (2026-08-13)

R6A freezes the accepted coordinate-correct R4 generator and trains a small
1.10 M-parameter source-context refiner. The refiner receives the R4
completion, aligned appearance reference, direct completion, geometry masks,
confidence, and source-space coordinates. Its zero-initialized output is a
bounded RGB residual gated inside the frozen edit region, so training begins
exactly at the accepted R4 result and cannot alter exterior pixels.

The three-epoch pilot passes all acceptance gates:

| Metric | HDTF R4 | HDTF R6A | VoxCeleb2 R4 | VoxCeleb2 R6A |
|---|---:|---:|---:|---:|
| Edit PSNR | 26.0746 dB | 27.0276 dB | 24.8089 dB | 25.6372 dB |
| Non-lip identity-skin PSNR | 27.0803 dB | 28.3775 dB | 26.0641 dB | 27.4157 dB |
| Laplacian detail error | 0.016344 | 0.016223 | 0.015090 | 0.014980 |
| High-frequency energy ratio | 0.2654 | 0.2898 | 0.3041 | 0.3150 |
| RGB-probe geometry error | 4.4884 px | 4.4681 px | 5.9270 px | 5.7981 px |

Held-out cross-driving also preserves the R5 placement contract: both 150-frame
HDTF and VoxCeleb2 reviews retain 100% legal-control coverage, with no new
systematic translation, scale, roll, or jaw-anchor offset. Visual improvement
is real but subtle: lower-face tone and identity consistency improve, while the
generated lip and skin texture remain soft.

R6A is therefore an accepted refinement pilot, not the final R6 decoder. It
recovers only approximately 29-32% of target high-frequency energy. Additional
residual-only training is unlikely to close that gap. The next experiment must
move detail learning into the RGB decoder/reference pathway, while retaining
the frozen coordinate contract and geometry counterfactual gates.

Artifacts:

```text
0325/src/lower_face_generator_v2/texture_v4e.py
0325/scripts/train_lower_face_identity_detail_v4e.py
0325/scripts/train_lower_face_identity_detail_v4e.ps1
0325/tests/test_lower_face_v4e_identity_detail.py
0325/runs/lower_face_identity_detail_v4e_pilot/checkpoint_best.pth
0325/runs/lower_face_identity_detail_v4e_pilot/preview_epoch_003.jpg
0325/runs/lower_face_identity_detail_v4e_crossdrive/r6a_crossdrive_contact_sheet.jpg
```

### R6B Result: Joint Late-Decoder Pilot (2026-08-13)

R6B warm-starts R6A and jointly trains its detail refiner with the high-resolution
reference encoder, the final two R4 RGB decoder blocks, and the RGB/reference-skip
head. Structure authority, source/condition encoders, coarse fusion, projection,
and masks remain frozen. Pretrained RGB modules use one-fifth of the detail-head
learning rate. The objective adds masked AlexNet LPIPS to RGB, multiscale
Laplacian, identity-skin, exterior, residual, and geometry-counterfactual losses.

The 20,000-sample pilot completed in 15.8 minutes on an RTX 4070. Epoch 2 gives
the best reconstruction score relative to the frozen R6A baseline:

| Metric | HDTF R6A | HDTF R6B | VoxCeleb2 R6A | VoxCeleb2 R6B |
|---|---:|---:|---:|---:|
| Edit PSNR | 27.0276 dB | 27.4413 dB | 25.6372 dB | 25.8380 dB |
| Identity-skin PSNR | 28.3775 dB | 28.8178 dB | 27.4157 dB | 27.8711 dB |
| Laplacian detail error | 0.016223 | 0.015959 | 0.014980 | 0.014655 |
| High-frequency energy ratio | 0.2898 | 0.2770 | 0.3150 | 0.2883 |
| RGB-probe geometry error | 4.4685 px | 4.5078 px | 5.7982 px | 5.8311 px |

R6B is **rejected for literal full training in its current form**. Pixel,
identity, perceptual, and Laplacian losses all prefer a cleaner conditional
average: PSNR improves while target-relative high-frequency energy drops in both
domains. The old acceptance gate did not encode the actual sharpness objective;
R6B now additionally requires high-frequency energy to improve over the frozen
baseline in every domain.

The next experiment should not merely train R6B longer. It must provide an
explicit texture-producing objective, preferably a lower-face PatchGAN/feature-
matching discriminator conditioned on geometry and aligned references, with
the discriminator restricted to lip and editable-skin patches. R6B remains a
useful warm-start and ablation, but full training is gated on a short adversarial
pilot increasing high-frequency recovery without geometry or identity regression.

Artifacts:

```text
0325/src/lower_face_generator_v2/texture_v4f.py
0325/scripts/train_lower_face_joint_detail_v4f.ps1
0325/runs/lower_face_joint_detail_v4f_pilot/checkpoint_best.pth
0325/runs/lower_face_joint_detail_v4f_pilot/preview_epoch_002.jpg
0325/runs/lower_face_joint_detail_v4f_pilot/summary.json
```

### R6C Result: Geometry-Conditioned Regional PatchGAN (2026-08-14)

R6C adds two spectral-normalized PatchGAN critics to the R6B generator. Both
critics receive RGB, frozen masked-source context, frozen geometry fields, and
the accepted structure maps. One critic is spatially supervised only on the
lip/oral region; the second is supervised on editable non-lip lower-face skin.
Generator supervision combines regional hinge loss and discriminator feature
matching with the existing RGB, identity, perceptual, multiscale detail,
exterior, and geometry-counterfactual losses.

The initial 10,000-sample experiment showed that epoch 2 continued increasing
texture energy but began overshooting target detail. Checkpoint selection was
therefore corrected to penalize target-detail error and retain every epoch. A
deterministic 5,000-sample epoch-1 reproduction is the accepted pilot:

| Metric | HDTF R6A | HDTF R6C | VoxCeleb2 R6A | VoxCeleb2 R6C |
|---|---:|---:|---:|---:|
| Edit PSNR | 27.0276 dB | 27.1892 dB | 25.6372 dB | 25.6638 dB |
| Identity-skin PSNR | 28.3775 dB | 28.8101 dB | 27.4157 dB | 27.8491 dB |
| Laplacian detail error | 0.016223 | 0.016263 | 0.014980 | 0.014982 |
| High-frequency energy ratio | 0.2898 | 0.3519 | 0.3150 | 0.3695 |
| RGB-probe geometry error | 4.4685 px | 4.4655 px | 5.7982 px | 5.3965 px |

The detail-error increase remains within the R6C tolerance (`1e-4`) while
high-frequency recovery improves by 21.4% on HDTF and 17.3% on VoxCeleb2.
Held-out 150-frame cross-driving preserves 100% legal-control coverage. A
normalized temporal high-frequency test reports candidate-to-R6A ratios of
0.988 (HDTF) and 0.997 (VoxCeleb2), passing the no-disproportionate-shimmer
threshold of 1.15.

R6C therefore qualifies for controlled full training. Full training must
continue in short checkpointed blocks and stop when any domain violates PSNR,
identity, geometry, detail-error, or temporal-shimmer gates. The epoch-2 pilot
demonstrates why an unconstrained long adversarial run is not acceptable.

### R6C Full-Corpus Block 1 Result (2026-08-14)

The controlled continuation switched from the 50-identity pilot split to the
full accepted-data split: 963 training identities, 53 held-out identities,
4,566 training clips, and 1,962,333 indexed training frames. The block sampled
10,000 identity-balanced frames while restoring generator, dual-discriminator,
optimizer, scaler, and global-step state from the accepted R6C epoch-1 model.

| Metric | HDTF R6A | HDTF block 1 | VoxCeleb2 R6A | VoxCeleb2 block 1 |
|---|---:|---:|---:|---:|
| Edit PSNR | 26.5818 dB | 26.8524 dB | 24.8602 dB | 25.2490 dB |
| Identity-skin PSNR | 28.0318 dB | 28.6203 dB | 25.8270 dB | 26.5317 dB |
| Laplacian detail error | 0.016551 | 0.017176 | 0.013593 | 0.014108 |
| High-frequency energy ratio | 0.3006 | 0.4577 | 0.4047 | 0.5362 |
| RGB-probe geometry error | 4.5106 px | 4.5791 px | 8.7087 px | 8.6842 px |

The block was automatically rejected. Reconstruction, identity, geometry, and
high-frequency gates pass, but detail error exceeds the `1e-4` tolerance by a
large margin in both domains. Visual QA confirms increasingly edge-dominant
residuals around teeth, lips, and facial hair. No accepted checkpoint was
emitted, and no second block was started.

This is a useful full-data result: additional exposure alone does not solve the
remaining quality ceiling because the adversarial gradient accumulates faster
than target-matched detail. The accepted production/research checkpoint remains
the 5,000-sample R6C epoch-1 model. Any further experiment must reduce or
schedule adversarial pressure rather than resume the rejected block.

Artifacts:

```text
0325/src/lower_face_generator_v2/adversarial_v4g.py
0325/scripts/train_lower_face_adversarial_v4g.py
0325/scripts/train_lower_face_adversarial_v4g.ps1
0325/scripts/evaluate_r6c_temporal_texture.py
0325/tests/test_lower_face_v4g_adversarial.py
0325/runs/lower_face_adversarial_v4g_epoch1_selected/checkpoint_best.pth
0325/runs/lower_face_adversarial_v4g_crossdrive/AnnMarieBuerkle_0_r6a_vs_r6c.mp4
0325/runs/lower_face_adversarial_v4g_crossdrive/id00996_000000_r6a_vs_r6c.mp4
0325/runs/lower_face_adversarial_v4g_full_block1/block_decision.json
0325/runs/lower_face_adversarial_v4g_full_block1/preview_epoch_002.jpg
```

### R7A Result: Fixed-Context Causal Articulation Audit (2026-08-14)

R7A does not train the generator. It freezes the accepted R6C model, source
RGB, source mask, five identity references, and crop placement, then sweeps one
articulation variable at a time through five levels. Lip interventions update
both canonical `geometry81` and the corresponding source-space points. Jaw
interventions update the lower-lip contour and the 93-point projected jaw;
teeth interventions update only `geometry81[80]`. A frozen RGB geometry probe
measures what is present in the rendered image, not merely what was requested.

| Control | HDTF response | VoxCeleb2 response | Decision |
|---|---:|---:|---|
| Mouth opening | 7.732 px, corr 0.984 | 2.185 px, corr 0.973 | pass |
| Mouth width | 9.112 px, corr 1.000 | 3.271 px, corr 1.000 | pass |
| Upper-lip height | 5.842 px, corr 0.997 | 4.581 px, corr 1.000 | pass |
| Jaw opening | -3.569 px, corr -0.537 | 4.640 px, corr 0.952 | **fail HDTF** |
| Corner smile | 1.556 px, corr 1.000 | 1.027 px, corr 1.000 | pass |
| Teeth scalar | 0.705, corr 0.975 | 0.001, corr 0.814 | **fail VoxCeleb2** |

The global gate fails. The accepted model has genuine causal authority over
several lip variables, but it does not yet have domain-stable authority over
the complete articulation contract. In particular, HDTF jaw motion can move
opposite the requested direction, and the VoxCeleb2 rendering is effectively
invariant to the teeth scalar. This also confirms that passing reconstruction
metrics is not evidence of complete conditioning usage.

R7B must repair these two failures before adding phoneme conditioning:

1. add matched and counterfactual jaw/teeth pairs with fixed appearance;
2. supervise RGB-probe jaw and teeth response direction and minimum magnitude;
3. add pairwise ranking losses for jaw displacement and teeth visibility;
4. balance both domains per intervention rather than only per identity;
5. rerun this exact audit and require every control to pass in both domains.

The RGB probe is an independent learned measurement and can be biased. R7B
acceptance therefore requires both numerical probe gates and visual review of
the intervention sheets/videos. Phoneme or audio understanding remains
unproven by R7A because the current R6C generator has no direct audio/phoneme
input.

Artifacts:

```text
0325/src/lower_face_generator_v2/causal_controls.py
0325/scripts/audit_lower_face_r7a_causal_controls.py
0325/scripts/audit_lower_face_r7a_causal_controls.ps1
0325/tests/test_lower_face_r7a_causal_controls.py
0325/runs/lower_face_r7a_causal_audit/r7a_causal_report.json
0325/runs/lower_face_r7a_causal_audit/hdtf_r7a_causal_sheet.jpg
0325/runs/lower_face_r7a_causal_audit/voxceleb2_r7a_causal_sheet.jpg
```

### R7B Result: Jaw/Teeth Authority Repair (2026-08-14)

R7B freezes the accepted R6C renderer and trains a zero-initialized authority
adapter with 779,228 trainable parameters. The adapter receives the accepted
completion, aligned identity references, seven explicit geometry fields, and
four structure maps. A separate teeth branch receives the lip support and
teeth scalar directly, preventing the scalar from being lost in the frozen
condition encoder.

Training alternates fixed-appearance counterfactual pairs:

```text
same source and references + jaw low/high
same source and references + teeth 0/1
```

A frozen RGB probe imposes response-direction, response-magnitude, and
cross-control leakage losses. Normal reconstruction and deviation from the
accepted R6C output remain supervised. Sampling alternates HDTF and VoxCeleb2
identities. This is causal-condition repair, not full renderer retraining.

The first shared-adapter attempt improved aggregate authority but still ignored
teeth on the original low-teeth VoxCeleb2 audit frame. The dedicated teeth
branch and absolute `0 -> 1` training intervention fixed that failure. Epoch 1
passes the internal domain gates with PSNR regressions of 0.187 dB (HDTF) and
0.181 dB (VoxCeleb2). Epoch 2 is rejected because the regressions grow to
0.431 dB and 0.298 dB.

The selected epoch-1 checkpoint passes the exact R7A audit:

| Control | HDTF response | VoxCeleb2 response | Decision |
|---|---:|---:|---|
| Mouth opening | 6.296 px, corr 0.981 | 2.260 px, corr 0.986 | pass |
| Mouth width | 10.125 px, corr 1.000 | 3.738 px, corr 1.000 | pass |
| Upper-lip height | 5.282 px, corr 0.998 | 4.610 px, corr 0.998 | pass |
| Jaw opening | 2.014 px, corr 0.896 | 4.094 px, corr 0.945 | pass |
| Corner smile | 1.704 px, corr 1.000 | 1.089 px, corr 0.999 | pass |
| Teeth scalar | 0.758, corr 0.954 | 0.056, corr 0.821 | pass |

The monotonicity test allows `0.25 px` pixel-probe noise (`0.01` for teeth).
This tolerance accepts subpixel reversals but does not accept the original R6C
HDTF jaw failure, whose total response was `-3.569 px` with negative
correlation. Numerical acceptance still does not establish phoneme
understanding because R7B has no direct phoneme/audio input.

Artifacts:

```text
0325/src/lower_face_generator_v2/authority_v4h.py
0325/scripts/train_lower_face_authority_v4h.py
0325/scripts/train_lower_face_authority_v4h.ps1
0325/tests/test_lower_face_v4h_authority.py
0325/runs/lower_face_authority_v4h_teeth_branch_pilot/checkpoint_best.pth
0325/runs/lower_face_authority_v4h_teeth_branch_pilot/summary.json
0325/runs/lower_face_r7b_selected_causal_audit/r7a_causal_report.json
0325/runs/lower_face_r7b_selected_causal_audit/hdtf_r7a_causal_sheet.jpg
0325/runs/lower_face_r7b_selected_causal_audit/voxceleb2_r7a_causal_sheet.jpg
```

The next milestone is R7C: add an explicit temporal phoneme/audio condition and
counterfactual audio interventions while retaining R7B geometry authority.

### R7C Result: Complementary Temporal Audio Authority (2026-08-14)

The first R7C attempt appended a 17-step wav2vec layer-6 window to the exact
target geometry. The renderer changed with audio, but matched audio did not
consistently beat shuffled audio on HDTF. This is an important negative result:
exact target lip geometry already determines the reconstruction, so audio is a
redundant condition and the shortest optimization path is to ignore it.

The accepted R7C formulation therefore uses complementary conditioning. Its
audio-causal branch preserves mouth placement, width, jaw, pose, and identity,
but collapses detailed lip opening and sets teeth to zero. A temporal audio
adapter must reconstruct the withheld viseme information. Normal exact-geometry
reconstruction remains in every training step to preserve R7B quality.

```text
17 x wav2vec-L6 (about 340 ms)
  -> temporal projection
  -> dilated Conv1D context encoder
  -> learned temporal pooling
  -> spatial audio residual adapter

fixed coarse geometry + matched audio   -> target reconstruction
fixed coarse geometry + shuffled audio  -> must rank worse
exact geometry + matched audio          -> R7B quality preservation
```

The selected two-epoch pilot trains 1,023,961 parameters over the frozen R7B
renderer. On the deterministic 24-sample validation audit:

| Domain | Coarse matched error | Coarse shuffled error | Audio advantage | Audio response |
|---|---:|---:|---:|---:|
| HDTF | 0.033330 | 0.033800 | +0.000470 | 0.002851 |
| VoxCeleb2 | 0.042717 | 0.042865 | +0.000147 | 0.003076 |

Matched audio beats shuffled audio in both domains, audio response is nonzero,
and the normal exact-geometry PSNR proxy remains above the frozen R7B baseline.
An eight-frame visual audit has positive aggregate advantage (`+0.000930`) and
shows that matched/shuffled differences remain localized around the lips. One
of the eight individual examples is negative, so per-sample phoneme authority
is not yet reliable.

The audio wrapper now treats `audio_window=None` as a bit-exact R7B bypass.
After this correction, all six R7A geometry controls pass unchanged in HDTF and
VoxCeleb2. R7C therefore demonstrates independent temporal-audio use under
withheld fine geometry without sacrificing the accepted geometry interface.

This milestone does **not** yet prove complete phoneme understanding. The
coarse-geometry visual outputs remain visibly weaker than full target
articulation, and shuffled reconstruction ranking is only a frame-level proxy.
The next milestone must use 16-frame sequences with matched, shifted, and
cross-speaker audio and add the frozen LatentSync Stable SyncNet critic. It
should measure offset curves and require matched AV similarity to beat every
temporal/audio counterfactual while preserving the R7A gate.

Artifacts:

```text
0325/src/lower_face_generator_v2/audio_dataset_v4i.py
0325/src/lower_face_generator_v2/audio_authority_v4i.py
0325/scripts/train_lower_face_audio_authority_v4i.py
0325/scripts/train_lower_face_audio_authority_v4i.ps1
0325/scripts/audit_lower_face_r7c_audio.py
0325/tests/test_lower_face_v4i_audio_authority.py
0325/runs/lower_face_audio_authority_v4i_coarse_pilot/checkpoint_best.pth
0325/runs/lower_face_audio_authority_v4i_coarse_pilot/summary.json
0325/runs/lower_face_r7c_audio_audit/r7c_matched_vs_shuffled_sheet.jpg
0325/runs/lower_face_r7c_audio_audit/r7c_audio_audit.json
0325/runs/lower_face_r7c_geometry_regression_audit/r7a_causal_report.json
```

### R7D Result: 16-Frame Stable SyncNet Pilot Rejected (2026-08-14)

R7D adds a reproducible contiguous 16-frame cache and aligns every sequence
with a LatentSync-compatible `80 x 52` mel window. It evaluates matched audio,
two symmetric temporal offsets, and three deterministic cross-speaker
negatives. The accepted R7C renderer remains the initialization and the
1.6 GB LatentSync Stable SyncNet remains frozen.

The first implementation exposed two data-contract problems before training:

1. the M8 transition cache contained sampled individual frames, not contiguous
   sequences, so a dedicated 2,368-frame tracked sequence cache was built;
2. untouched GT did not peak at zero mel offset. Aggregate calibration selected
   `+8` video frames for HDTF and `+4` for VoxCeleb2.

After offset correction, untouched GT passes the aggregate critic check:

| Domain | GT offset margin | GT cross-speaker margin |
|---|---:|---:|
| HDTF | +0.0395 | +0.1233 |
| VoxCeleb2 | +0.1747 | +0.1006 |

Stable SyncNet is not reliable on every crop. Requiring both margins to exceed
`0.01` retains 10/34 HDTF and 7/25 VoxCeleb2 training sequences. Validation
coverage is 3/5 and 4/6. This coverage is reported explicitly and is too low
to treat the critic as a universal dataset label.

Two pilots were rejected. The unfiltered three-epoch run preserves positive
frame-level audio advantage but fails generated HDTF sequence margins. The
filtered five-epoch run raises training SyncNet similarity from `0.305` to
`0.389`, yet HDTF validation offset margin degrades from `-0.0096` to
`-0.0220`; VoxCeleb2 frame-level audio advantage becomes negative. This is
critic overfitting, not transferable phoneme timing. No `checkpoint_best.pth`
is produced, and neither `checkpoint_last.pth` is approved for inference.

The failure identifies an architectural limit: R7C renders frames
independently. A clip-level loss can send joint gradients, but the model has no
state or temporal operator with which to represent a 16-frame articulation
trajectory. R7E must freeze R7C and add an explicit temporal sequence adapter
over its generated lower-face features and per-frame audio codes. Acceptance
must retain the R7C frame-ranking and R7A geometry gates, pass eligible
Stable SyncNet offset/cross margins in both domains, and show no temporal
flicker or critic-specific texture in visual review.

Artifacts:

```text
0325/src/lower_face_generator_v2/sync_dataset_v4j.py
0325/scripts/calibrate_lower_face_sync_v4j.py
0325/scripts/train_lower_face_sync_authority_v4j.py
0325/scripts/train_lower_face_sync_authority_v4j.ps1
0325/tests/test_lower_face_v4j_sync_dataset.py
0325/runs/lower_face_r7d_sequence_cache/
0325/runs/lower_face_r7d_calibration/train.json
0325/runs/lower_face_r7d_calibration/val.json
0325/runs/lower_face_sync_authority_v4j_calibrated_pilot/
0325/runs/lower_face_sync_authority_v4j_eligible_pilot/
```

### R7E Result: Numerically Accepted, Visually Rejected (2026-08-14)

R7E freezes the accepted R7C frame renderer and adds a 206,228-parameter
sequence adapter. Per-frame R7C output, source RGB, R7C audio residual,
edit/lip/motion masks, and projected audio code are encoded spatially. Three
residual `Conv3D` blocks with temporal dilations `1, 2, 4` operate at quarter
resolution across all 16 frames. A zero-initialized decoder predicts a gated
RGB residual inside the lower-face edit mask.

The ordinary single-frame `forward()` delegates bit-exactly to frozen R7C.
Only `refine_sequence()` activates the temporal adapter. This keeps all R7A
geometry interventions auditable independently of sequence refinement.

R7D's 17 eligible training sequences were insufficient. The tracked cache was
expanded to 10,108 frames across 128 clips, yielding 173 contiguous training
sequences. Stable SyncNet GT calibration retains 61 sequences: 19 HDTF and 42
VoxCeleb2. Eight validation sequences remain eligible. Critic coverage is
still limited and must be reported whenever R7E metrics are cited.

Training uses two stages:

1. six clean epochs learn reconstruction, temporal delta, audio ranking,
   preservation, and calibrated SyncNet ranking on all 61 eligible sequences;
2. five recovery epochs apply `3x` SyncNet pressure only to HDTF, whose frozen
   R7C output is temporally late, while retaining all preservation losses.

The selected total epoch-11 checkpoint passes every numerical gate:

| Metric | HDTF | VoxCeleb2 |
|---|---:|---:|
| Matched vs shifted input advantage | +0.000297 | +0.000055 |
| Stable SyncNet offset margin | +0.0412 | +0.1385 |
| Stable SyncNet cross-speaker margin | +0.2022 | +0.1168 |
| Reconstruction quality delta vs R7C | +0.352 dB | +0.261 dB |

The exact R7A regression passes all six controls in both domains. The visual
audit shows residuals localized to the lips, oral cavity, and adjacent
lower-face motion, without broad texture replacement or visible color rings.
Mean absolute temporal residual is `0.0032-0.0038`; frame motion is slightly
increased rather than smoothed away.

R7E establishes sequence-level audio timing under the calibrated eligible
subset. It does not establish universal Stable SyncNet coverage or complete
phoneme understanding on every identity.

Post-acceptance visual inspection found duplicated lip contours. A stage-wise
audit traced the first visible duplication to V4B texture composition, before
the V4F, V4H, V4I, or R7E residual stages. V4B forms its completion as a soft
pixel-space mixture of geometry-warped reference RGB and direct RGB. The
reference and direct branches can place the mouth at different vertical
locations, while the semantic reference envelope explicitly increases
reference reuse inside the target lip region. Both contours therefore survive
in one completion. Later additive residual adapters preserve or sharpen the
duplicated structure. The nearly opaque lower-face alpha proves that this is
not original-mouth leakage or a feathering failure.

A no-retraining ablation that removed reference skip inside a dilated lip mask
was insufficient: downstream modules and the direct decoder were trained on
the mixed representation. R7E must therefore remain a temporal-authority
research checkpoint, not a final visual checkpoint.

The replacement milestone is a single-owner mouth renderer retrained from the
V4B stage:

1. direct RGB exclusively owns the dilated target lip/oral core;
2. warped reference RGB is restricted to outer lower-face skin and identity
   texture, with no soft pixel mixture across competing lip contours;
3. source and reference frames intentionally use articulations different from
   the target during training;
4. source, reference, and target mouth supports are combined into a swept
   erase/ownership mask;
5. counterfactual source/reference invariance and geometry-cycle losses reject
   copied source or reference mouths;
6. V4F, V4H, V4I, and R7E are retrained only after the base completion passes a
   single-contour visual and geometry audit.

Long-window stitching is deferred until this visual gate passes.

Artifacts:

```text
0325/src/lower_face_generator_v2/temporal_authority_v4k.py
0325/scripts/train_lower_face_temporal_authority_v4k.py
0325/scripts/train_lower_face_temporal_authority_v4k_two_stage.ps1
0325/scripts/audit_lower_face_r7e_visual.py
0325/scripts/audit_lower_face_r7e_ghosting.py
0325/tests/test_lower_face_v4k_temporal_authority.py
0325/runs/lower_face_r7e_sequence_cache/
0325/runs/lower_face_r7e_calibration/
0325/runs/lower_face_temporal_authority_v4k_hdtf_repair/checkpoint_best.pth
0325/runs/lower_face_r7e_geometry_regression_audit/r7a_causal_report.json
0325/runs/lower_face_r7e_visual_audit/r7e_target_vs_r7c_vs_temporal_sheet.jpg
0325/runs/lower_face_r7e_ghosting_audit/ghosting_path_sheet.jpg
```
