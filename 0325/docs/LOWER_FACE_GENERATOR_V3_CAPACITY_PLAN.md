# Lower-Face Generator V3 Capacity Expansion Plan

## 1. Decision

The next renderer should be larger, but capacity must be added where the
current evidence identifies a bottleneck. M8 has 3,759,102 parameters, while
its full-resolution decoder and output head contain only about 71,000
parameters. M9 and M9B show that a 19,686-parameter temporal adapter can improve
stability, PSNR, and SSIM, but cannot recover the missing lip, teeth, and oral
texture. M9B misses the declared LPIPS ceiling by only 0.00036, yet slow-motion
review still exposes soft oral texture and a horizontal lower-face transition.

V3 therefore expands the spatial frame renderer before audio integration. The
target is approximately 12-16 million parameters at 320 x 256. The expansion
is concentrated in half- and full-resolution refinement rather than scaling
all three encoders indiscriminately.

Capacity is not the primary acceptance criterion. V3 must also establish
**articulation authority**: with source RGB, reference RGB, pose, and masks held
constant, changing only the requested geometry must move the rendered lips,
jaw, chin, and lower-face flesh toward that geometry. A sharper renderer that
continues to copy source/reference articulation is a failed model.

## 2. Preserved Contracts

V3 must preserve these accepted contracts:

- rectangular 320 x 256 lower-face crop;
- GT 93-point lower-face geometry and geometry81 conditioning;
- projection19 and pose6 placement;
- five geometry-aware references;
- `tracked_transition_v4` masks and deterministic upper alpha;
- strict nose exclusion;
- bit-exact source pixels outside the editable support;
- inspectable flow, occlusion, confidence, alpha, and reference weights;
- M8, M9, and M9B checkpoints remain unchanged and loadable.

The first V3 implementation does not introduce audio, SyncNet, a discriminator,
GFPGAN, ProPainter, or a resolution increase. It does, however, include explicit
geometry-forcing and counterfactual geometry tests. Audio is added only after
the RGB renderer proves that requested geometry, rather than source or reference
mouth state, controls articulation.

## 3. Proposed Architecture

```text
Existing M8 frame renderer, initialized from step 95k
    source/reference/condition pyramids
    geometry-conditioned coarse deformation and completion
    source/reference flow, occlusion, alpha, coarse RGB
                         |
                         v
V3 structure refinement at 1/2 resolution
    M8 decoder feature + geometry raster + target heat/displacement
    3-4 residual blocks, width 96-128
    -> residual structure flow, maximum 1.5 px
    -> residual occlusion/confidence
                         |
                         v
V3 full-resolution appearance refinement
    coarse completion + warped source + warped reference
    source RGB + lip/oral/motion/ring masks + raster maps
    4-6 residual blocks, width 64-96
    -> low-frequency RGB correction
    -> high-frequency lip/oral residual
    -> learned detail confidence
                         |
                         v
Contractual composition
    deterministic upper alpha
    exact nose and exterior source authority
    one final blend
```

### 3.1 Structure branch

The structure branch may move generated content only inside the edit support.
The full target-minus-source geometry displacement is applied without a 1.5 px
articulation cap. Only the learned correction after that explicit displacement
is capped at 1.5 pixels. The branch is supervised by the frozen geometry probe
and direct target landmarks. It exists to correct lip edge, jaw position, and
teeth placement that cannot be repaired by a texture-only head.

### 3.2 Appearance branch

The appearance branch separates low- and high-frequency output:

```text
R_low:    bounded skin/illumination correction
R_detail: zero-mean high-frequency lip, teeth, and oral residual
C_detail: confidence constrained to lip/oral plus inner motion support
```

`R_detail` is blocked from the outer transition and nose. A local mean-removal
operator prevents the detail branch from reintroducing the low-frequency color
ring already addressed by M7F. The branch refines generated completion before
the single contractual alpha blend; it does not paste another rectangle.

### 3.3 Articulation authority path

Target articulation is injected at every spatial decoder scale, rather than
only through one global condition vector:

```text
target lower-face geometry93x3 + geometry81 + teeth
    -> canonical target/source displacement
    -> projection19/pose6 placement
    -> point heatmaps, lip contours, signed-distance maps, region heatmaps
    -> multi-scale geometry feature pyramid
    -> SPADE/FiLM modulation in structure decoder blocks
    -> residual flow + occlusion + generated RGB
```

The geometry maps are rebuilt for each target frame. Source and five reference
images provide identity and texture, but their mouth state is not authoritative.
Training deliberately pairs the same source/reference context with multiple
target geometries so copying a visible mouth cannot minimize the loss.

Three operating contracts are kept distinct:

1. `geometry mode`: externally supplied geometry is authoritative;
2. `audio mode`: audio predicts the same canonical lower-face geometry contract;
3. `hybrid mode`: supplied lip geometry remains authoritative while audio may
   predict residual jaw/flesh motion and timing.

The renderer never resolves a disagreement between raw audio and geometry. The
audio predictor must first convert voice into the renderer's explicit geometry
contract, making the source of an alignment failure measurable.

### 3.4 Parameter budget

| Component | Approximate parameters |
|---|---:|
| Existing M8 renderer | 3.76M |
| Half-resolution structure refinement | 2-4M |
| Full-resolution appearance refinement | 4-6M |
| Detail/confidence heads | 0.5-1.5M |
| Total target | 12-16M |

The exact count is measured after implementation. A model outside 10-18M
requires an explicit justification before training.

## 4. Initialization Strategy

V3 is not trained from scratch initially.

1. Load the accepted M8 step-95k frame renderer exactly.
2. Add new structure and appearance modules with zero-initialized output heads.
3. Confirm untrained V3 output is numerically identical to M8.
4. Freeze M8 during the first refinement stage.
5. Unfreeze only the M8 decoder and reference fusion after the new branches
   demonstrate a detail gain.
6. Unfreeze the encoders only if the 50-identity pilot proves that decoder-only
   adaptation is capacity-limited.

This gives a controlled answer to whether high-resolution capacity helps and
avoids discarding the useful M8 geometry and blending behavior.

## 5. Losses

V3 retains the accepted reconstruction, geometry, flow, alpha, boundary, and
exterior losses. It adds:

```text
L_edit_lpips       official LPIPS on generated edit support
L_lip_lpips        higher-weight official LPIPS on lip/oral support
L_laplacian        multi-scale lip/oral Laplacian reconstruction
L_detail_distill   preserve M8 detail where M8 is closer to GT
L_teeth            frozen-probe teeth score and visibility consistency
L_detail_zero_mean suppress low-frequency drift in the detail residual
L_detail_support   prohibit detail residual in ring, nose, and exterior
L_structure        target landmark and geometry-probe structure refinement
L_geom_cf          paired counterfactual output must follow changed geometry
L_geom_rank        correct geometry must beat shuffled geometry by a margin
L_geom_delta       output landmark delta must match condition landmark delta
L_source_copy      penalize retaining source articulation in generated core
```

LPIPS and geometry are measured separately. A lower total loss cannot select a
checkpoint if geometry, exterior, nose, or boundary gates fail.

No PatchGAN is used in V3A-V3C. A local discriminator is considered only after
the non-adversarial model improves held-out LPIPS and geometry in both domains.

## 6. Milestones

### V3A: architecture and exact-initialization contract

Deliverables:

- `LowerFaceGeneratorV3` and explicit configuration;
- structure and appearance branches;
- V2-to-V3 initialization utility;
- parameter report and activation-shape audit;
- forward/backward and checkpoint tests.

Gate:

- zero-initialized V3 equals M8 within 1e-6 under FP32;
- exact exterior and nose authority;
- finite gradients in every new branch;
- nonzero gradients from rendered lip/jaw position to target geometry maps;
- counterfactual geometry changes cannot be bypassed by source/reference RGB;
- total parameters within 10-18M;
- AMP batch one fits the RTX 4070 12GB with at least 1GB reserve.

### V3B: one-identity and eight-frame overfit

Train only new modules on a fixed identity and fixed diagnostic frames. Every
source/reference context is rendered against at least four target geometries
covering closed, open, wide, and rounded articulation.

Gate:

- visibly sharper lips/teeth than M8;
- lip/oral LPIPS improves at least 5%;
- geometry error does not regress by more than 0.25 px;
- correct target geometry beats shuffled geometry for at least 95% of pairs;
- output landmark delta follows at least 80% of requested counterfactual delta;
- changing target geometry visibly changes lip height, width, jaw, and chin
  while source/reference images remain fixed;
- boundary color does not regress by more than 5%;
- no detail energy outside its support.

Failure blocks broader training and triggers architecture revision.

### V3C: 50-identity capacity pilot

Run a matched M8 versus V3 pilot with HDTF and VoxCeleb2 reported separately.
Required ablations:

1. M8 baseline;
2. structure refinement only;
3. appearance/detail refinement only;
4. complete V3;
5. complete V3 with geometry maps removed or shuffled;
6. one reference versus five references for complete V3.

Gate:

- edit LPIPS improves in both domains;
- lip/oral LPIPS improves at least 3% aggregate;
- PSNR regression is at most 0.1 dB;
- lip, jaw, flesh, and teeth metrics remain stable or improve;
- correct-geometry rank accuracy is at least 90% in each domain;
- source-copy and zero-motion baselines lose to requested geometry;
- exact exterior and accepted boundary metrics pass;
- fixed visual review confirms real detail rather than noise or ringing.

### V3D: full-pool sampled frame training

Only a passing V3C model proceeds to identity-balanced full-pool training.
Start with 100,000 target presentations, not a literal full-frame pass. Review
permanent checkpoints at 10k, 25k, 50k, and 100k presentations. Stop early if
both-domain LPIPS and geometry plateau or regress.

Checkpoint selection uses hard domain-specific gates and a score combining:

```text
edit PSNR + edit SSIM - edit LPIPS - lip/oral LPIPS
- geometry error - boundary discontinuity
```

### V3E: temporal transplant and adaptation

After V3D passes:

1. Attach the M9B temporal adapter to frozen V3 frame outputs.
2. Initialize the temporal adapter from M9B where tensor contracts match.
3. Evaluate before temporal fine-tuning.
4. Fine-tune the adapter for a short 16-frame schedule.
5. Re-run M8, M9B, V3-frame, and V3-temporal matched audits.

Gate:

- V3 detail gain survives temporal adaptation;
- temporal RGB remains better than the frame-only model;
- motion amplitude remains in [0.85, 1.15];
- LPIPS does not regress more than 0.002 from V3 frame output;
- exterior remains exact.

### V3F: voice-to-articulation integration

Only after V3E passes, train or adapt an audio-motion predictor whose output is
the same canonical target contract consumed by V3:

```text
wav2vec layer-6 sequence + F0 + RMS energy
    -> temporal audio-motion encoder
    -> canonical lip geometry81 + teeth
    -> canonical jaw/chin/flesh displacement
    -> source projection19 + pose6
    -> V3 renderer
```

Evaluation uses held-out cross-driving pairs. Source identity and reference bank
remain fixed while correct, shuffled, time-shifted, and silent audio are
compared. Required gates are:

- correct audio beats shuffled audio under a frozen 16-frame SyncNet expert;
- correct audio beats shuffled audio in predicted and rendered geometry error;
- phoneme-dependent lip width, opening, rounding, and jaw displacement are
  visible in counterfactual clips;
- rendered geometry recovers the audio predictor's requested geometry;
- output motion beats zero-motion without excessive jitter or mean-mouth
  collapse;
- GT-geometry rendering remains an upper-bound control in every evaluation.

Audio loss cannot compensate for a renderer that ignores geometry. Failures are
reported separately as audio-to-geometry error and geometry-to-RGB error.

### V3G: optional adversarial detail

This milestone is conditional. Add a lip/oral PatchGAN only if V3F passes all
structural, temporal, and voice-alignment gates but remains visibly texture-
limited. Geometry and SyncNet experts remain frozen constraints. Adversarial
output is an ablation, not the default checkpoint, until it improves blind
visual review without articulation drift.

## 7. Evaluation Package

Every V3 checkpoint comparison uses fixed identity-disjoint frames and emits:

- domain-separated PSNR, SSIM, official LPIPS, and lip/oral LPIPS;
- lip, jaw, flesh, and teeth metrics;
- boundary color/gradient and exact exterior checks;
- high-frequency energy inside and outside lip/oral support;
- fixed-context counterfactual geometry rank and response-ratio metrics;
- source-copy, zero-motion, and shuffled-geometry controls;
- source, GT, M8, V3 structure-only, V3 detail-only, and complete V3 sheet;
- normal-speed and 0.25x slow-motion videos after temporal transplant;
- after V3F, correct/shuffled/shifted/silent-audio cross-driving videos with
  requested and recovered geometry overlays.

The lip-only-mask versus complete lower-face-mask ablation remains mandatory
for the paper-facing result and must be completed before audio integration.

## 8. RTX 4070 12GB Execution Policy

The implementation targets the current RTX 4070 12GB and i5-12400F:

- resolution: 320 x 256;
- AMP FP16;
- batch size 1 or 2, selected by measured peak VRAM;
- gradient accumulation for effective batch 8;
- activation checkpointing in new full-resolution residual blocks if needed;
- channels-last only after numerical and throughput preflight;
- LPIPS evaluated on cropped/edit-isolated tensors and sampled when necessary;
- DataLoader workers begin at two to avoid Windows paging-file failures.

Expected ranges, to be replaced by measured preflight values:

| Stage | Expected GPU time |
|---|---:|
| V3A tests and profile | under 30 minutes |
| V3B overfit | 30-90 minutes |
| V3C 50-identity pilot | 1-3 hours |
| V3D 100k-presentation run | 4-8 hours |
| V3E temporal adaptation | 1-3 hours |

## 9. Stop Conditions

Stop and diagnose instead of scaling training when any condition occurs:

- lip/oral LPIPS does not improve in the one-identity overfit;
- detail residual leaks into ring, nose, or exterior;
- geometry improves only by copying target/source pixels;
- counterfactual target geometry does not produce the requested output delta;
- correct and shuffled geometry produce materially identical RGB;
- five-reference attention collapses to uniform or one constant reference;
- high-frequency energy increases while LPIPS or visual quality worsens;
- either domain regresses beyond its declared gate;
- VRAM pressure requires image downscaling below the accepted crop resolution.

## 10. Immediate Implementation Order

```text
V3 configuration and zero-init branches
-> parameter/VRAM profile and exact-equivalence tests
-> fixed-context counterfactual geometry authority audit
-> V3B multi-articulation one-identity overfit
-> matched V3C 50-identity ablations
-> acceptance decision
-> V3D full-pool sampled training
-> M9B temporal transplant
-> V3F voice-to-articulation integration and cross-driving audit
-> optional V3G adversarial detail only after alignment passes
```

## 11. V3A Implementation Result 2026-08-12

V3A is implemented as a backward-compatible wrapper around the accepted M8
epoch-19 frame renderer. It adds a half-resolution geometry structure tower and
a full-resolution appearance tower. Both towers use spatial geometry
modulation, and their output heads are zero initialized.

Implemented interfaces:

```text
0325/src/lower_face_generator_v2/model_v3.py
0325/src/lower_face_generator_v2/authority.py
0325/scripts/profile_lower_face_generator_v3.py
0325/scripts/verify_lower_face_v3_geometry_authority.py
0325/scripts/verify_lower_face_v3a.ps1
0325/tests/test_lower_face_v3_authority.py
```

Production profile on the RTX 4070 12GB:

| Property | Result |
|---|---:|
| Total parameters | 11,931,211 |
| Accepted M8 renderer | 3,759,102 |
| Structure refinement | 4,085,190 |
| Appearance refinement | 4,086,919 |
| AMP forward/backward peak allocated | 5.273 GiB |
| AMP peak reserved | 5.508 GiB |
| Exact M8 initialization maximum error | 0 |

The first fixed-context authority audit used eight held-out pairs. Source RGB,
five-reference bank, masks, projection, and pose were held fixed while target
geometry changed. Because V3 is zero initialized, this measures the accepted M8
baseline rather than trained V3:

| Metric | M8-initialized V3 baseline |
|---|---:|
| Correct geometry rank accuracy | 0.875 |
| Requested displacement response ratio | 0.249 |
| Correct geometry error | 7.609 px |
| Shuffled geometry error | 7.996 px |
| Geometry rank hinge | 0.613 |

The renderer often distinguishes which condition is more plausible, but realizes
only about one quarter of the requested landmark displacement. This confirms
that V3B must directly train counterfactual displacement response. Sharpness or
parameter scaling alone cannot satisfy the articulation contract.

Artifacts:

```text
0325/runs/lower_face_generator_v3a_authority/profile.json
0325/runs/lower_face_generator_v3a_authority/authority_report.json
0325/runs/lower_face_generator_v3a_authority/authority_sheet.jpg
```

Focused regression result: `14 passed`. V3B remains blocked until its training
harness uses paired fixed-context targets and reports geometry rank, response
ratio, source-copy error, and normal reconstruction together.

## 12. V3B Fixed-Context Overfit Result 2026-08-12

V3B was implemented and executed on eight articulation-diverse frames from
`AdamSmith_0`. One source frame and one five-reference bank were fixed. The
source crop was similarity-registered into each target eye/nose anchor frame so
crop translation was not mistaken for articulation.

The first implementation exposed two invalid shortcuts and was retained as a
failed ablation:

1. sparse landmark displacement splats were incorrectly treated as a dense
   warp, producing colored halos;
2. frozen RGB-probe ranking loss could be reduced by adversarial lip-colored
   pixel changes without accurate reconstruction.

The corrected implementation uses Gaussian dense landmark displacement,
nonnegative geometry mixing, small residual flow, fixed-context GT RGB
reconstruction, and only a small direct geometry calibration term. Probe-based
counterfactual metrics are evaluation-only.

Final calibrated comparison:

| Metric | M8-initialized V3 | Best trained, step 40 | Step 100 |
|---|---:|---:|---:|
| Edit PSNR | 24.314 dB | 24.382 dB | 24.450 dB |
| Geometry error | 4.388 px | 4.405 px | 4.454 px |
| Target retrieval | 1.000 | 1.000 | 1.000 |
| Requested response ratio | 0.932 | 0.893 | 0.889 |
| Source-copy error | 5.947 px | 5.819 px | 5.694 px |

The towers obtain a small pixel-reconstruction gain while moving closer to the
source articulation and reducing requested displacement response. V3B therefore
fails the articulation-authority gate. V3C and full-pool training remain
blocked.

This result changes the next architecture requirement. Geometry cannot remain
only a residual refinement after the M8 completion has selected an articulation.
The next revision must predict an explicit canonical lower-face synthesis field
from target geometry before identity texture decoding. Source/reference RGB may
supply appearance through warped or attended features, but cannot supply the
authoritative spatial mouth layout. Required preflight:

```text
target geometry -> canonical structure field / segmentation / dense coordinates
fixed identity features -> geometry-indexed texture decoding
explicit target contour and jaw supervision
-> RGB lower-face completion
```

Artifacts:

```text
0325/runs/lower_face_generator_v3b_overfit/                  failed sparse-flow ablation
0325/runs/lower_face_generator_v3b_overfit_denseflow/        stopped probe-shortcut ablation
0325/runs/lower_face_generator_v3b_overfit_direct_structure/ direct-structure run
0325/runs/lower_face_generator_v3b_overfit_geometry002/      calibrated final run
```

The successor geometry-first implementation and V4A result are documented in:

```text
0325/docs/LOWER_FACE_GENERATOR_V4_GEOMETRY_FIRST_PLAN.md
```
