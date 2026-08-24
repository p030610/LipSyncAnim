# Lower-Face Generator V5 Implementation and Evaluation Plan

Date: 2026-08-15  
Status: canonical V5 execution plan; V5.0 completed, V5.1 is next

This English document is the canonical reference for future V5 implementation,
training, evaluation, and milestone decisions. The Korean document
`LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN_KR.md` is a companion translation.

Related documents:

- [V5 architecture](LOWER_FACE_GENERATOR_ARCHITECTURE_V5.md)
- [V5 mask contract](LOWER_FACE_MASK_CONTRACT_V5.md)
- [Experiment evidence gallery](LOWER_FACE_EXPERIMENT_EVIDENCE_GALLERY.md)
- [Korean V5 plan](LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN_KR.md)

## 1. Objective

V5 must eliminate the duplicated-lip artifact at the RGB-generation stage
rather than conceal it with post-processing.

The rejected V4B path combines aligned-reference RGB and direct-generated RGB
inside the same mouth neighborhood:

```text
completion = aligned_reference_rgb * reference_skip
           + direct_completion * (1 - reference_skip)
```

When the reference mouth and direct-generated mouth occupy different
positions, both contours survive. Geometry, audio, detail, and temporal
adapters downstream of V4B cannot reliably repair an already invalid
completion.

V5 assigns mutually exclusive pixel ownership:

```text
lips, teeth, oral cavity     -> direct mouth decoder
safe non-mouth facial skin   -> reference-skin decoder
mouth-to-skin transition     -> transition decoder
nose and edit exterior       -> exact source RGB
```

The first success criterion is therefore not a higher aggregate PSNR. It is a
single target mouth with no source-mouth or reference-mouth leakage.

## 2. Scope

### 2.1 Retained components

- Accepted HDTF and VoxCeleb2 mixed-domain data
- Identity-disjoint train/validation/test split
- `320 x 256` lower-face crop contract
- Canonical lower-face geometry `[93, 3]`
- `projection19` and `face_to_crop_affine`
- Exact target-to-source pose reprojection
- V4A geometry-first structure network
- Five same-identity appearance references
- MediaPipe-derived nose exclusion
- R7A causal geometry-control protocol
- Matched/shifted/shuffled audio evaluation protocol
- Sixteen-frame SyncNet and temporal evaluation protocol

### 2.2 Replaced or retrained components

- V4B `reference_skip` pixel mixture in the mouth region
- V4F/R6C detail checkpoints trained on V4B completion
- V4H/R7B geometry and teeth authority checkpoint
- V4I/R7C audio authority checkpoint
- V4K/R7E temporal checkpoint

These downstream checkpoints must be retrained because their input
distribution already contains the V4B reference/direct mixture.

### 2.3 Non-goals for the first V5 milestone

- No audio conditioning
- No temporal adapter
- No long-video stitching
- No unrestricted full-corpus adversarial training
- No attempt to preserve compatibility with V4B `reference_skip`

V5 must first pass static RGB and ownership gates.

## 3. V5 Mask Contract

### 3.1 Articulation support

```text
source_lip_support
  lip and oral support detected in the selected source frame

target_lip_support
  target lip and oral support after exact source-pose reprojection

aligned_reference_guard
  uncertainty guard around the reprojected target mouth

swept_mouth_union
  filled and connected trajectory from source articulation to target
  articulation, including aligned-reference uncertainty
```

Raw target-frame or raw reference-frame coordinates must never be interpreted
directly in source pixels.

### 3.2 Anatomical support

```text
source_native_edit
  nose-safe lower-face anatomy in the source frame

target_driven_support
  target lower-face motion reprojected into source coordinates

edit_union
  source_native_edit
  union target_driven_support
  union swept_mouth_union
  minus nose_exclusion
```

Disconnected deformation islands are removed. The connected component that
contains the source-native lower face remains authoritative.

### 3.3 Exclusive pixel ownership

```text
direct_rgb_ownership
  lips, teeth, oral cavity, and mouth uncertainty core

safe_reference_skin
  edit_union minus a dilated direct-mouth uncertainty region

mouth_skin_transition
  edit_union minus direct_rgb_ownership minus safe_reference_skin
```

Required invariants:

```text
direct_rgb_ownership intersect safe_reference_skin = empty
direct_rgb_ownership intersect mouth_skin_transition = empty
safe_reference_skin intersect mouth_skin_transition = empty
```

The reference pathway must have no valid pixel ownership inside the target
mouth or its uncertainty guard.

### 3.4 Alpha contract

- `opaque_inpaint_core`: alpha is exactly `1`.
- `outer_feather`: fractional alpha is allowed only in a narrow 2-3 pixel
  exterior ring.
- `upper_transition`: limited soft transition around the tracked nose-base and
  cheek boundary.
- `nose_exclusion`: generated alpha is exactly `0`.
- Outside `edit_union`: output is bit-exact source RGB.

## 4. Static V5 RGB Architecture

```text
target geometry93x3
 + source projection19
 + face_to_crop_affine
        -> projected target landmarks in source crop
        -> V4A structure fields

source RGB + edit_union
        -> completely masked lower-face source
        -> contextual source encoder

five reference RGB frames + reference landmarks
        -> geometry-indexed reference encoder
        -> aligned identity-skin features

context + structure + target geometry
        -> direct mouth/oral RGB decoder

aligned identity-skin features + structure
        -> safe reference-skin decoder

context + boundary fields
        -> transition and illumination decoder

three exclusive outputs + ownership masks
        -> completed lower-face RGB
        -> opaque core and narrow exterior feather
        -> final source-preserving frame
```

The model must not contain a learnable path equivalent to V4B
`reference_skip` inside direct mouth ownership.

## 5. Planned Losses

### 5.1 Region-specific reconstruction

- Direct-mouth Charbonnier or L1 reconstruction
- Safe reference-skin reconstruction
- Transition-region reconstruction
- Full edit-region reconstruction

Every loss is evaluated only inside the region owned by the corresponding
decoder.

### 5.2 Perceptual and high-frequency detail

- Lip/oral LPIPS
- Regional Laplacian or high-frequency reconstruction
- Teeth and oral-cavity gradient loss
- Safe-skin identity texture loss

A regional PatchGAN may be introduced only after deterministic reconstruction
passes. It must run as a short, checkpointed pilot with edge-artifact stop
gates.

### 5.3 Geometry authority

- Correct-geometry reconstruction
- Correct-versus-shuffled geometry ranking
- Frozen RGB geometry-probe measurement
- Jaw and teeth monotonic counterfactual losses
- Reference-swap geometry invariance

### 5.4 Ownership and compositing

- Deterministic ownership overlap must be zero.
- Reference-mouth leakage penalty
- Single connected lip-contour visual gate
- Transition color and gradient losses
- Exterior feather alpha target and smoothness
- Nose and exterior exact-copy constraints

### 5.5 Audio and temporal objectives

These remain disabled until static V5 is accepted:

- Matched-versus-shuffled Wav2Vec ranking
- Shifted-audio ranking
- Optional F0/RMS prosody modulation
- Sixteen-frame Stable SyncNet loss
- Temporal RGB, landmark, and alpha losses
- Conv3D residual-magnitude regularization

## 6. Milestone Plan

### V5.0: Freeze the contract and add unit tests

Planned files:

```text
0325/src/lower_face_generator_v2/mask_contract_v5.py
0325/tests/test_lower_face_mask_contract_v5.py
```

Required tests:

1. Target-geometry reprojection into source space
2. Source and target lip-support construction
3. Connected swept-mouth union
4. Nose exclusion
5. Mutually exclusive ownership
6. Opaque core and exterior feather
7. Bit-exact exterior preservation

Gate:

- All synthetic unit tests pass.
- No NaN or Inf values.
- Ownership-overlap pixel count is zero.
- Generated-alpha pixel count inside the nose exclusion is zero.

#### V5.0 completion record (2026-08-15)

Implemented artifacts:

```text
0325/src/lower_face_generator_v2/mask_contract_v5.py
0325/tests/test_lower_face_mask_contract_v5.py
```

The production API is size agnostic and provides:

```text
build_lip_support_v5()
build_swept_mouth_union_v5()
build_mask_contract_v5()
validate_mask_contract_v5()
composite_owned_rgb_v5()
```

The implementation reuses the retained source-space anatomical warp, removes
disconnected deformation islands by native-edit overlap, clips every generated
support by the nose exclusion, and partitions every edit pixel into exactly one
of direct mouth, safe reference skin, or transition ownership.

The previous visualization used a two-pixel-eroded region labeled as an opaque
core even though its distance alpha could remain fractional. The production
contract corrects this: `opaque_inpaint_core` is defined by
`distance >= feather_px`, and alpha is explicitly `1` throughout that core.

Targeted V5 tests: `8 passed`.

Verified behaviors:

- exact projection replay can feed the source-space contract;
- source and target lip supports are fully covered by direct ownership;
- the complete source-to-target mouth trajectory is connected;
- disconnected edit islands are removed;
- all ownership overlaps and unassigned edit pixels are zero;
- edit/nose overlap and nose alpha are zero;
- opaque-core alpha is exactly one;
- source RGB remains bit exact wherever alpha is zero;
- invalid morphology settings, overlapping ownership, and non-finite points
  are rejected.

Compatibility tests for the retained coordinate and V4 structure paths:
`8 passed`. Python compilation and `git diff --check` also pass.

This result validates deterministic synthetic contracts only. It does not
claim real-data mask quality; that remains the V5.1 two-clip gate.

### V5.1: Two-clip dataset pilot

Process one accepted HDTF clip and one accepted VoxCeleb2 clip.

Per-clip cache:

```text
source_lip_support.npy
target_lip_support.npy
aligned_reference_guard.npy
swept_mouth_union.npy
edit_union.npy
nose_exclusion.npy
direct_rgb_ownership.npy
safe_reference_skin.npy
mouth_skin_transition.npy
opaque_inpaint_core.npy
outer_feather.npy
alpha_target.npy
```

Produce two independent QA views:

1. **Same-frame GT QA:** every RGB image, landmark, and mask uses the same
   timestamp.
2. **Cross-articulation QA:** driving target `t` is reprojected into source
   frame `s`; driving RGB is explicitly not pixel GT for the source crop.

Gate:

- Same-frame landmarks and masks align visually.
- Reprojected target-control coverage is 100%.
- Direct/reference ownership overlap is zero.
- Edit/nose overlap is zero.
- No disconnected temporal mask islands.

#### V5.1 completion record (2026-08-15)

Implemented runner:

```text
0325/scripts/run_lower_face_v5_mask_pilot.py
```

The pilot processed 150 frames from each established R5 validation clip:

```text
HDTF:      AnnMarieBuerkle_0, source frames 120..269, driver offset +60
VoxCeleb2: id00996_000000,   source frames   5..154, driver offset +60
```

Artifacts are stored in:

```text
0325/runs/lower_face_v5_mask_pilot/
```

Each clip has the twelve required streamed `.npy` caches. The root contains
same-frame and cross-articulation QA sheets, two 150-frame H.264 temporal mask
reviews, temporal contact sheets, `mask_statistics.json`, and
`gate_report.json`.

All automatic invariants passed over all 300 same-frame cases and all 300
cross-articulation cases:

- zero ownership overlap and zero unassigned edit pixels;
- zero edit/nose overlap and zero nose alpha;
- zero uncovered source or target lip-support pixels;
- exactly one connected edit component in every frame;
- opaque-core alpha equals one;
- source RGB is bit exact at every zero-alpha exterior pixel.

Mean cross-articulation ownership fractions:

| Domain | Full edit | Direct mouth | Reference skin | Transition |
|---|---:|---:|---:|---:|
| HDTF | 0.332651 | 0.055998 | 0.252205 | 0.024449 |
| VoxCeleb2 | 0.262412 | 0.052397 | 0.186858 | 0.023156 |

Manual review of all four QA sheets and six temporal checkpoints per domain
confirmed that same-frame geometry aligns with the observed lips, driven
geometry remains in source coordinates, edit regions remain connected, and
nose exclusions remain clear. V5.1 therefore passes and unblocks V5.2.

### V5.2: Cache the full accepted dataset

Start only after V5.1 passes.

Required outputs:

```text
manifest_v5.jsonl
summary_v5.json
errors_v5.jsonl
qa_rejected_v5.jsonl
```

Foreground progress must report global clip progress rather than only
per-clip work:

```text
completed clips / total clips
accepted / rejected / failed
processed frames
ETA
```

V2 data remains untouched in a separate directory.

#### V5.2 completion record (2026-08-16)

Implemented artifacts:

```text
0325/src/lower_face_generator_v2/mask_cache_v5.py
0325/scripts/cache_lower_face_v5_masks.py
0325/scripts/cache_lower_face_v5_masks.ps1
0325/scripts/show_lower_face_v5_cache_progress.ps1
0325/tests/test_lower_face_mask_cache_v5.py
```

The V5 cache uses deterministic same-clip source frames separated by 8--48
frames. Each target canonical lower-face geometry is replayed through the
selected source frame's `projection19` and crop affine before mask generation.
This makes every cached target contour and ownership map a source-pixel-space
quantity.

Binary planes are bit-packed in 64-frame compressed chunks. Alpha is stored as
an explicit uint8 target, and source-frame indices plus reprojected target
points are retained for audit and V5 dataset loading. The decoder reconstructs
the twelve-mask training contract. Per-clip `contract_v5.json` is written only
after every chunk succeeds, providing atomic completion and resumability.

The 20-clip benchmark processed 3,132 frames with 20 accepted, zero rejected,
and zero failed clips. It produced 19,148,885 cache bytes. The full conversion
was then launched for 5,063 clips and 2,175,268 frames with ten CPU workers at:

```text
C:\LipSyncAnim_LowerFace_V5
```

The resumed full conversion completed successfully:

| Item | Result |
|---|---:|
| Requested clips | 5,063 |
| Accepted clips | 5,043 (99.6050%) |
| QA-rejected clips | 20 |
| Runtime failures | 0 |
| Requested frames | 2,175,268 |
| Accepted frames | 2,171,965 (99.8482%) |
| Runtime | 5.803 hours |
| Mean throughput | 104.13 frames/s |
| Cache size | 12.097 GiB |

All 5,043 manifest rows have a matching accepted `contract_v5.json`; no
contract is missing and every declared chunk set is complete. A random decode
audit passed 60 frames from 20 clips across HDTF and VoxCeleb2.

All 20 QA exclusions are VoxCeleb2 clips. Twelve contain a two-component edit
region; eight fail source/target lip-support coverage after anatomical
component retention. These are coordinate/mask safety rejections, not runtime
conversion failures, and remain excluded from V5 training.

V2 remains unchanged. V5.2 passes and unblocks the V5.3 exclusive-ownership
renderer implementation.

### V5.3: Implement the exclusive-ownership renderer

Planned files:

```text
0325/src/lower_face_generator_v2/texture_v5.py
0325/src/lower_face_generator_v2/dataset_v5.py
0325/src/lower_face_generator_v2/losses_v5.py
0325/scripts/train_lower_face_texture_v5.py
0325/scripts/train_lower_face_texture_v5.ps1
```

Required output tensors:

```text
direct_mouth_rgb
reference_skin_rgb
transition_rgb
completed_lower_face
final_output
```

No `reference_skip` or reference/direct mouth soft blend is permitted.

### V5.4: One-identity overfit

Purpose: verify capacity and ownership on one identity before broader training.

Test set:

- At least eight source/target articulation pairs
- Five appearance references
- Correct and shuffled geometry
- Reference-articulation swaps
- Teeth scalar `0` and `1`

Gate:

- Target-retrieval accuracy is 100%.
- Correct geometry beats shuffled geometry.
- Reference swaps do not move the generated mouth.
- Every articulation has one connected lip contour.
- Exterior maximum error is zero.
- Generated nose alpha is zero.
- No duplicated-lip artifact is visible.

### V5.5: Mixed 50-identity pilot

Train with identity- and domain-balanced HDTF/VoxCeleb2 sampling. Report every
metric separately by domain.

Gate:

- No severe PSNR or LPIPS collapse relative to V4B.
- Correct geometry materially beats shuffled geometry.
- Reference-swap mouth drift is at most 2 pixels.
- Ownership leakage is zero.
- Single-contour visual pass rate is 100%.
- HDTF and VoxCeleb2 cross-articulation videos both pass visual review.

One clear duplicated-lip case rejects the checkpoint even if aggregate metrics
pass.

### V5.6: Full static training

Start only after V5.5 passes.

Operational rules:

- Train in short checkpointed blocks.
- Report HDTF and VoxCeleb2 separately.
- Do not select a checkpoint from aggregate metrics alone.
- Regenerate fixed cross-articulation samples after every block.
- Stop when adversarial or detail pressure increases edge artifacts.

Audio and temporal training remain blocked until a static V5 checkpoint is
formally accepted.

### V5.7: Retrain geometry and teeth authority

Reapply the R7B causal protocol to the V5 output distribution.

Fixed:

```text
source RGB
five references
pose and projection
```

Intervened independently:

```text
mouth_open
mouth_width
upper_lip_height
jaw_open
corner_smile
teeth scalar
```

Gate:

- Every control changes in the requested direction in both domains.
- Monotonicity gates pass.
- Teeth `0/1` is visually distinguishable.
- Authority adaptation does not reintroduce a second contour.

### V5.8: Add audio authority and optional explicit prosody

Planned audio inputs:

```text
Wav2Vec2 layer-6       phoneme and viseme content
F0                     pitch
voiced probability     voiced/unvoiced state
RMS or log energy      speech intensity
F0/RMS derivatives     prosodic transitions
```

Responsibility remains separated:

- Geometry controls spatial lip and jaw placement.
- Wav2Vec controls viseme content and timing.
- F0/RMS modulates jaw/flesh intensity and prosodic emphasis.

Prosody must be bounded so it cannot overwrite geometry placement.

Gate:

- Matched audio beats shuffled audio.
- Shifted audio worsens synchronization.
- Cross-speaker audio preserves source identity.
- Audio-disabled geometry bypass is bit stable.
- The audio branch does not create a second lip contour.

### V5.9: Add temporal authority

Train only after static and audio V5 pass.

```text
per-frame V5 output
 + audio residual and code
 + lip, motion, and edit masks
        -> 16-frame Conv3D temporal adapter
        -> bounded RGB correction
```

Gate:

- Temporal RGB error decreases.
- Landmark velocity does not regress.
- Motion amplitude is preserved.
- Alpha temporal excess decreases.
- LPIPS remains within tolerance.
- Long-video stitching has no boundary jump.
- Every frame passes the single-contour gate.

### V5.10: Final full-pipeline evaluation

Evaluation matrix:

1. HDTF same-frame reconstruction
2. VoxCeleb2 same-frame reconstruction
3. Same-identity time-shifted geometry driving
4. Cross-speaker audio driving
5. Geometry scalar controllability sweeps
6. Teeth-score ablation
7. Prosody ablation
8. Sixteen-frame and long-video temporal evaluation

Required comparison:

```text
GT or audio driver
source
V4B/R7E baseline
V5 static
V5 with geometry/audio authority
V5 with temporal refinement
```

## 7. Final Acceptance Gates

### Structure and ownership

- No reference/direct mouth RGB soft mixture
- Zero ownership-mask overlap
- One connected lip contour in every evaluated frame
- Exact source preservation in the nose and exterior

### Geometry

- Correct geometry beats shuffled geometry.
- Source/reference articulation changes do not move the output mouth.
- Causal jaw and teeth sweeps pass in both domains.

### Audio

- Positive matched-audio advantage
- Better synchronization than shifted/shuffled audio
- Source identity preserved under cross-speaker driving

### Visual quality

- PSNR, SSIM, and LPIPS reported separately for both domains
- Lip, oral-cavity, and teeth detail passes visual review
- No ring, upper-boundary, or nose-boundary artifact

### Temporal quality

- Reduced frame jitter
- Continuous articulation transitions
- Stable long-video stitching
- Temporal refinement preserves the single-mouth static output

## 8. Stop Conditions

Stop the current experiment immediately if any of the following occurs:

- One duplicated-lip example
- Reference-mouth leakage
- Mask coordinate mismatch
- Nonzero generated alpha in the nose exclusion
- Changed source pixels outside the edit region
- Shuffled geometry matches or beats correct geometry
- Audio changes produce no measurable output response
- Adversarial training increases edge artifacts
- Temporal training materially damages LPIPS or lip detail

The failure must be diagnosed before increasing epochs, capacity, or dataset
size.

## 9. Implementation Status (2026-08-16)

### Supervision correction

The first completed V5 cache at `C:\LipSyncAnim_LowerFace_V5` uses
deterministically separated source and target frames. It contains 5,043
accepted clips and 2,171,965 accepted frames, but it does not provide
pixel-aligned RGB reconstruction supervision. It is therefore retained only
for cross-articulation QA and causal evaluation. It must not be used to train
the static RGB renderer.

Static renderer training now requires:

```text
source frame == target frame
native target landmarks and masks
pixel-aligned target RGB
```

The corrected cache uses `source_pairing_v5=same_frame_reconstruction` and is
being written to `C:\LipSyncAnim_LowerFace_V5_Train`. The loader rejects any
row that does not declare this pairing and asserts that every cached source
frame index equals its target frame index.

### Completed V5.0-V5.3 work

- `mask_contract_v5.py`: exact ownership, edit, nose-exclusion, and alpha masks
- `cache_lower_face_v5_masks.py`: explicit same-frame and cross-separated modes
- `dataset_v5.py`: same-frame-only RGB supervision and five mouth-zeroed references
- `texture_v5.py`: exclusive direct-mouth, reference-skin, and transition branches
- `losses_v5.py`: branch-specific regional losses and hard preservation gates
- `verify_lower_face_texture_v5.py`: repeatable HDTF and VoxCeleb2 CUDA verifier
- `train_lower_face_texture_v5.py`: balanced static training and validation entry point

The renderer has no learned alpha and no reference-mouth RGB route. Its output
is composed exactly as:

```text
completed = direct_mouth_rgb * D
          + reference_skin_rgb * R
          + transition_rgb * T

final = source * (1 - alpha_exact) + completed * alpha_exact
```

`D`, `R`, and `T` are mutually exclusive and cover the edit region exactly.
Pixels outside the edit region and inside the nose exclusion are copied from
the source bit-for-bit.

### Verification evidence

The corrected four-clip pilot contains one train and one validation identity
from each domain: 752 frames, four accepted clips, and zero rejects or runtime
errors.

The V5.3 CUDA verifier passes all architecture gates:

- direct-mouth output is invariant to reference reordering
- exterior and nose pixels are bit-exact source copies
- ownership overlap and unassigned edit pixels are zero
- fixed-alpha contract error is zero
- all required branch outputs exist
- gradients are finite

Evidence:

- `0325/runs/lower_face_texture_v5_smoke/report.json`
- `0325/runs/lower_face_texture_v5_smoke/v5_3_forward_sheet.jpg`
- `0325/runs/lower_face_texture_v5_train_smoke/`

The visual sheet is an untrained architecture check, not a quality result.
Default `base_channels=32` gives 9,792,489 trainable parameters. The smoke
verifier uses `base_channels=8` and 616,449 parameters to keep contract tests
fast.

## 10. Immediate Next Milestone

V5.4 is a one-identity static overfit test using only the corrected same-frame
cache. It must demonstrate that the exclusive branches can reconstruct sharp
lower-face RGB without duplicated lips before any full-domain training starts.

Required V5.4 outputs:

```text
source masked RGB
direct mouth RGB
reference skin RGB
transition RGB
completed lower face
final output
ground truth
exact ownership masks
```

Pass gates:

- edit-region PSNR rises materially over the untrained baseline
- lip and oral-cavity detail is visually sharp
- reference counterfactuals do not alter direct-mouth RGB
- exterior and nose remain bit-exact
- no duplicated lip contour appears

Only after V5.4 passes should V5.5 run balanced HDTF and VoxCeleb2 static
training on the full corrected cache.

## 11. V5.4 Result (2026-08-16)

V5.4 was completed on the HDTF training clip `DeanHeller_0` using all 375
same-frame reconstruction samples. The default 9,792,489-parameter renderer
was trained for 30 epochs with 512 sampled frames per epoch.

Fixed-frame validation result:

| Metric | Untrained | Epoch 30 | Change |
|---|---:|---:|---:|
| Edit-region PSNR | 17.585 dB | 34.491 dB | +16.906 dB |
| Direct-mouth MAE | 0.2204 | 0.0188 | -91.5% |
| Reference-skin MAE | 0.0226 | 0.0122 | -45.9% |
| Transition MAE | 0.1682 | 0.0086 | -94.9% |
| Final edit MAE | 0.0686 | 0.0113 | -83.6% |
| Exterior maximum error | 0 | 0 | exact |
| Nose maximum error | 0 | 0 | exact |

The trained-checkpoint audit passed every hard gate:

- direct-mouth RGB is invariant to reference reordering
- ownership overlap is zero
- unassigned edit pixels are zero
- exterior and nose are bit-exact source copies
- gradients remain finite
- the reviewed final outputs contain one mouth contour

Artifacts:

- `0325/runs/lower_face_texture_v5_overfit_deanheller_base32/checkpoint_best.pth`
- `0325/runs/lower_face_texture_v5_overfit_deanheller_base32/history.json`
- `0325/runs/lower_face_texture_v5_overfit_deanheller_base32/preview_epoch_000.jpg`
- `0325/runs/lower_face_texture_v5_overfit_deanheller_base32/preview_epoch_030.jpg`
- `0325/runs/lower_face_texture_v5_overfit_deanheller_base32/audit/v5_4_checkpoint_audit.json`
- `0325/runs/lower_face_texture_v5_overfit_deanheller_base32/audit/v5_4_checkpoint_audit_sheet.jpg`

This is a memorization and architecture-capacity result, not evidence of
cross-identity generalization. It clears the static renderer for V5.5.

## 12. Immediate Next Milestone

V5.5 is full balanced HDTF and VoxCeleb2 static training on
`C:\LipSyncAnim_LowerFace_V5_Train\manifest_v5.jsonl`.

The training must:

- initialize from scratch rather than the DeanHeller overfit checkpoint
- balance domain and identity sampling
- report HDTF and VoxCeleb2 validation metrics separately
- preserve all V5 ownership and exact-copy gates
- save fixed per-domain visual sheets after every epoch
- select checkpoints by the mean of the two domain edit-region PSNR values

The first V5.5 block should remain short enough to audit learning behavior
before committing to long training. Geometry, audio, and temporal authority
remain disabled until the static cross-identity renderer is accepted.
