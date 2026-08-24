# Lower-Face Reconstruction: Evolution and Evidence Review

Date: 2026-08-14

## Executive conclusion

The project moved from replacing a small mouth ROI to reconstructing an
anatomically wider lower-face region because speech changes the jaw, chin,
cheeks, nasolabial area, and perioral skin as well as the lips.

The work then followed two major development lines:

1. **M-series:** make full lower-face reconstruction trainable, seamless, and
   temporally stable.
2. **V3/V4/R-series:** prove that the renderer follows requested geometry and
   audio rather than merely reconstructing a plausible face.

The M-series produced measurable gains in boundary continuity, reconstruction,
and temporal stability. It did not prove strong causal control. V3 showed that
adding capacity after the renderer was insufficient, so V4 separated geometry
structure from RGB texture. R0-R3 then repaired coordinate and mask contracts;
R4-R7 added placement, detail, geometry authority, audio authority, and temporal
authority tests.

The latest R7E checkpoint passes its numerical timing and geometry gates, but
it is **visually rejected**. V4B mixes an aligned reference mouth and a direct
RGB mouth at different positions, producing duplicated lip contours. The next
iteration must retrain the base RGB renderer with exclusive mouth ownership
before any more temporal or long-video work.

## Visual timeline

![Lower-face reconstruction evolution](assets/lower_face_reconstruction_evolution.jpg)

The final branch-level diagnosis is easier to inspect at its original size:

![R7E duplicated-lip path](../runs/lower_face_r7e_ghosting_audit/ghosting_path_sheet.jpg)

Columns in the diagnostic sheet are:

```text
target/source
source masked lower face
aligned reference RGB
direct RGB decoder
reference-skip weight
V4B texture completion
V4F detail completion
V4H geometry/teeth authority
V4I audio authority
lower-face alpha
R7C frame output
hard-ownership inference ablation
R7E temporal output
```

## What changed

### 1. Mouth-only generation became full lower-face completion

The old pipeline generated a mouth rectangle and attempted to erase and blend
the original mouth afterward. This left source articulation in wrinkles, jaw
position, and surrounding skin. The lower-face dataset instead removes the
editable lower face below a nose-safe upper boundary and asks the model to
complete lips, oral cavity, jaw, chin, and moving skin together.

The accepted V2 data pool combines HDTF and VoxCeleb2. Each item carries:

```text
source RGB and masked source RGB
five identity reference frames
93 lower-face landmarks and geometry81
pose/projection information
lip/oral, motion, edit, ring, core, and nose-exclusion masks
target lower-face RGB
audio features in later stages
```

This was the right task definition. It removed the assumption that jaw and
perioral motion can be repaired by a small mouth compositor.

### 2. M3 established multi-reference RGB reconstruction

M3 trained the first useful mixed-domain lower-face generator. Five references
were selected to cover identity texture and articulation more reliably than one
reference.

| Metric | One reference | Five references |
|---|---:|---:|
| Edit PSNR | 21.55 dB | 22.03 dB |
| Probe geometry error | 7.25 px | 7.00 px |
| Lip geometry error | 5.51 px | 5.19 px |
| Teeth MAE | 0.222 | 0.189 |

The output was complete but soft. It also exposed a rectangular upper boundary.

### 3. M4-M7F developed the compositor contract

M4 added ring color, gradient, alpha-target, and alpha-smoothness losses.
Boundary color error dropped 27.9%, boundary gradient error 44.1%, and ring
alpha error 83.3%.

M5 replaced the horizontal upper edge with a pose-aware curve. M6 added a
supervised overlap band rather than asking a single hard edge to hide texture
differences. Upper-boundary color error dropped 36.0% and upper alpha error
92.5% relative to the frozen-overlap baseline.

M7A then showed that a good static boundary could still jitter. M7B-M7D moved
the upper transition away from lip-driven landmarks, anchored it to stable face
regions, and tracked its transition parameters through time. M7E adapted the
renderer to that mask distribution. M7F added boundary-conditioned
low-frequency correction, reducing upper-boundary color error by another 33.6%.

These stages improved compositing, not phoneme understanding.

### 4. M8 scaled frame training to the full accepted pool

M8 trained the frame renderer on every accepted identity rather than the
50-identity pilot. Compared with M7F:

| Metric | M7F | M8 step 95k |
|---|---:|---:|
| Edit PSNR | 20.181 dB | 20.811 dB |
| Edit SSIM | 0.6049 | 0.6357 |
| Edit LPIPS Alex | 0.1222 | 0.1189 |
| Lip/oral LPIPS Alex | 0.0294 | 0.0270 |
| Probe geometry error | 9.223 px | 8.215 px |
| Teeth MAE | 0.1908 | 0.1546 |

M8 became the strongest M-series frame checkpoint, but a geometry probe score
does not prove causal geometry control.

### 5. M9/M9B added causal 16-frame temporal refinement

M9 froze M8 and added a small causal temporal residual adapter. It improved
temporal RGB and alpha stability, but worsened LPIPS. M9B added perceptual and
high-frequency distillation:

| Metric | M8 | M9 | M9B |
|---|---:|---:|---:|
| Edit PSNR | 20.307 | 20.846 | 20.870 dB |
| Edit LPIPS Alex | 0.13034 | 0.13391 | 0.13270 |
| Temporal RGB | 0.03473 | 0.03411 | 0.03400 |
| Alpha temporal excess | 0.04320 | 0.00355 | 0.00355 |

M9B was a qualified near-pass, not accepted: temporal smoothness improved, but
perceptual detail still missed the declared tolerance.

### 6. V3 proved that post-render residual capacity was the wrong lever

V3 expanded the system from 3.76 M to 11.93 M parameters with structure and
appearance refinement towers. Fixed-context tests showed that more capacity
could preserve or sharpen a selected articulation without making geometry the
cause of that articulation. This led to the geometry-first V4 reset.

### 7. V4 separated structure from texture

V4A predicts explicit geometry-derived lip/oral, motion, edit, confidence, and
spatial fields. V4B uses those fields to decode RGB with five geometry-indexed
references and a direct RGB branch. This was intended to make geometry spatially
authoritative before appearance reconstruction.

V4C/V4D compositor pilots improved local color and illumination but were paused
when the coordinate audit showed that source and target geometry were being
compared in inconsistent spaces.

### 8. R0-R3 repaired coordinates, reprojection, and masks

R0 formalized the crop and landmark coordinate contract. R1 established
same-frame reconstruction. R2 reprojected target articulation into source pose.
R3 regenerated masks in source space and built source/target union support.

This repaired incorrect placement that had previously looked like a rendering
failure. R4 was the first accepted RGB checkpoint under the corrected contract.

### 9. R5-R6 improved cross-driving placement and detail

R5 used held-out, time-shifted same-identity articulation to test whether a
fixed source face could receive a different mouth position. It validated
placement, but outputs remained soft.

R6A added a frozen-base identity/detail residual. R6B jointly trained late RGB
decoder blocks but was rejected because longer pixel training did not recover
high-frequency detail. R6C introduced geometry-conditioned regional PatchGAN
critics and passed its controlled pilot, though the full-corpus block showed
diminishing visual returns.

### 10. R7 added causal geometry and audio tests

R7A fixed source/reference context and swept individual controls. This exposed
jaw and teeth failures hidden by reconstruction averages. R7B repaired those
controls with a bounded authority adapter.

R7C added wav2vec layer-6 conditioning and matched-versus-shuffled audio
ranking. It demonstrated that audio changes the image independently of geometry,
but it remained frame independent.

R7D attempted Stable SyncNet supervision on 16-frame clips. It was rejected:
the frame-wise adapter could satisfy the critic without learning a coherent
sequence trajectory.

R7E added explicit Conv3D temporal processing over 16 frames. It passed timing,
cross-speaker, quality, and geometry-regression gates. Visual review then found
duplicated lips, invalidating it as a final renderer.

## Current architecture and failure point

```text
geometry and projected lower-face structure
        -> V4A structure fields
five geometry-indexed identity references
        -> aligned reference RGB
masked source + geometry fields
        -> direct RGB completion

aligned reference RGB + direct RGB
        -> V4B soft pixel mixture             <-- first duplicated contour
        -> V4F detail residual
        -> R6C regional adversarial training
        -> V4H jaw/teeth authority
        -> V4I wav2vec audio authority
        -> R7E 16-frame temporal authority
        -> opaque lower-face composite
```

The relevant V4B formula is conceptually:

```text
completion = aligned_reference * reference_skip
           + direct_rgb * (1 - reference_skip)
```

`reference_skip` is large inside the lip region. When the two branches place
their mouths at different heights, the output contains both. The lower-face
alpha is already nearly opaque, so the artifact is generated internally; it is
not the original mouth showing through a feathered mask.

## Representative videos

Most files below are silent visual diagnostics. The M7 cross-driving files are
the only representative entries here with AAC audio.

| Stage | Video | Format | What to inspect | Limitation |
|---|---|---|---|---|
| M3 | [HDTF source / GT / generated](../runs/lower_face_generator_v2_milestone3_final/heldout_hdtf_source_gt_generated_h264.mp4) | 4.8 s, 960x256, 25 fps | First five-reference held-out lower-face completion | Same-articulation reconstruction; soft RGB; silent |
| M6 | [Upper-overlap comparison](../runs/lower_face_generator_v2_m6_upper_overlap_v2_comparison/heldout_hdtf_source_gt_generated_h264.mp4) | 4.8 s, 960x256, 25 fps | Reduction of the horizontal upper boundary | Does not test cross-driving audio; silent |
| M7 | [AnnMarie source / Dan audio / result](../runs/lower_face_generator_v2_m7_cross_drive/AnnMarieBuerkle_source_DanKildee_audio_crossdriven_3view_h264.mp4) | 12 s, 960x256, 25 fps, AAC | First representative audible cross-driving result | Predates later coordinate/authority repair |
| M7F | [M7E versus M7F boundary correction](../runs/lower_face_generator_v2_m7f_comparison/hdtf_m7e_vs_m7f_h264.mp4) | 18 s, 640x284, 25 fps | Low-frequency seam correction | Boundary ablation, not sync evidence; silent |
| M9B | [M8 frame versus M9/M9B slow review](../runs/lower_face_generator_v2_m9b_acceptance/hdtf_m8_vs_m9_025x_h264.mp4) | 5.12 s, 1280x256, 6.25 fps | Temporal stability and perceptual-detail trade-off | Slow diagnostic playback; silent |
| R5 | [Alignment review](../runs/lower_face_v4_r5_alignment/AnnMarieBuerkle_0_r5_alignment_review_h264.mp4) | 6 s, 1280x512, 25 fps | Source-pose reprojection, target landmarks, masks, composite | Uses controlled time-shifted same-identity driving; silent |
| R6A | [Identity/detail cross-driving review](../runs/lower_face_identity_detail_v4e_crossdrive/AnnMarieBuerkle_0_r5_alignment_review_h264.mp4) | 6 s, 1280x512, 25 fps | Effect of the source-context detail residual | Not phoneme-conditioned; silent |
| R6C | [R6A versus regional PatchGAN](../runs/lower_face_adversarial_v4g_crossdrive/AnnMarieBuerkle_0_r6a_vs_r6c.mp4) | 6 s, 640x256, 25 fps | Whether adversarial training restores local texture | Small pilot and subtle difference; silent |
| R7A | [Causal geometry sweeps](../runs/lower_face_r7a_causal_audit/hdtf_r7a_causal_sweeps_h264.mp4) | 12 s, 320x256, 12 fps | Independent mouth-open, width, jaw, smile, and teeth response | Control audit, not natural speech; silent |

There is no accepted representative R7E output video. R7E currently has still
audits only because the visual ghosting gate failed:

- [R7E target / R7C / temporal sheet](../runs/lower_face_r7e_visual_audit/r7e_target_vs_r7c_vs_temporal_sheet.jpg)
- [R7E full branch diagnosis](../runs/lower_face_r7e_ghosting_audit/ghosting_path_sheet.jpg)

## What is retained and what is replaced

Retain:

- the full lower-face task and HDTF/VoxCeleb2 dataset;
- source-space coordinate contract and reprojection;
- nose-safe lower-face support and temporal transition tracking;
- five identity references;
- V4A geometry structure fields;
- R7A causal control protocol;
- matched/shuffled audio and Stable SyncNet evaluations.

Replace or retrain:

- V4B pixel-space reference/direct mouth mixture;
- all downstream checkpoints trained on that mixed completion;
- training batches where source/reference articulation is too similar to target;
- any acceptance rule that relies on aggregate metrics without a single-contour
  visual gate.

## Next implementation gate

The complete proposed mask and ownership contract is visualized in
[LOWER_FACE_MASK_CONTRACT_V5.md](LOWER_FACE_MASK_CONTRACT_V5.md).

The next base renderer must satisfy all of the following before detail, audio,
or temporal adapters are restored:

1. Direct RGB exclusively owns a dilated target lip/oral core.
2. Reference RGB is restricted to outer lower-face skin and identity texture.
3. Source, reference, and target mouth supports form a swept erase/ownership
   region.
4. Training deliberately pairs different source/reference and target
   articulations.
5. Changing source or reference articulation while fixing target geometry must
   not move the generated mouth.
6. Geometry-cycle and single-contour visual audits must pass on both domains.

Only after that gate should V4F/R6C detail training, V4H/R7C authority, R7E
temporal refinement, and long-window stitching resume.
