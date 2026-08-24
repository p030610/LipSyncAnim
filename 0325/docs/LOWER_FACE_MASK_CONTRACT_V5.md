# Proposed Cross-Articulation Lower-Face Mask Contract V5

Status: proposed training contract; visualization implemented, dataset migration
and renderer retraining not yet performed.

Canonical execution plan:
[LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN.md](LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN.md)

## Visualization protocol

The mask contract is visualized in two separate sheets. They must not be mixed
when judging alignment.

### 1. Strict same-frame GT mask QA

![Strict same-frame GT mask QA](assets/lower_face_mask_contract_v5.jpg)

Every RGB image, landmark, and mask in each domain row comes from the same clip
frame (`t=8`). This sheet is the valid reference for checking whether the lip,
nose exclusion, lower-face edit region, inpaint core, and feather boundary are
pixel-aligned with HDTF and VoxCeleb2 GT imagery.

### 2. Cross-articulation placement QA

![Cross-articulation mask placement](assets/lower_face_mask_contract_v5_cross_articulation.jpg)

This sheet deliberately combines a driving target at `t=3` with a source frame
at `t=13`. The driving image is shown only to identify the requested
articulation; it is **not pixel-aligned GT** for the source crop. Target 3D
geometry is reprojected through the source frame's `projection19` and
`face_to_crop_affine`, so this sheet tests the inference coordinate contract,
mask ownership, and source-pose placement. It must not be used to judge a mask
against the driving frame's pixels.

## Coordinate order

Masks must be constructed only after target articulation is placed in source
coordinates:

```text
target canonical geometry93x3
  + source projection19
  + source face-to-crop affine
      -> target landmarks reprojected into source 320x256 crop
```

Raw target-frame or reference-frame landmarks must never be applied directly to
the source crop. Reference RGB is geometry-aligned by the renderer; its spatial
uncertainty is represented by a guard around the reprojected target mouth.

## Articulation supports

| Mask | Meaning |
|---|---|
| `source_lip_support` | Lip/oral hull detected in the selected source frame. |
| `target_lip_support` | Target lip/oral hull after exact source-pose reprojection. |
| `aligned_reference_guard` | Dilated target support covering residual error in geometry-aligned reference texture. It is not built from raw reference-crop coordinates. |
| `swept_mouth_union` | Filled and dilated trajectory joining source and reprojected target mouths, unioned with the aligned-reference guard. |

The swept union removes the old source articulation and prevents a reference
mouth from receiving pixel ownership near the target mouth.

## Anatomical lower-face supports

| Mask | Meaning |
|---|---|
| `source_native_edit` | Native lower-face anatomy detected in the source frame. |
| `target_driven_support` | Source anatomy warped by source-to-target lower-face landmark motion. |
| `edit_union` | Connected union of native and driven support plus the swept mouth, clipped by nose exclusion. |
| `nose_exclusion` | MediaPipe-derived nose safety region. Generation and alpha are zero here. |
| `inpaint_core` | Eroded opaque interior of `edit_union`. |
| `motion_skin` | Editable lower-face flesh outside the target lip/oral support. |
| `outer_feather_ring` | Narrow exterior transition at the edit boundary. |
| `alpha_target` | Distance-transform alpha: opaque inside, fractional only near the exterior boundary. |
| `upper_overlap` | Temporally tracked nose-base/cheek transition band. |
| `upper_alpha_target` | Deterministic soft alpha inside the upper overlap. |

Disconnected deformation islands are removed before `edit_union` is accepted.
The component containing the native lower face remains authoritative.

## Pixel ownership

The new contract separates ownership instead of softly mixing two mouths:

| Region | Owner | Visualization color |
|---|---|---|
| Outside `edit_union` | Exact source RGB | Blue |
| `direct_rgb_ownership` | Direct target-conditioned decoder | Red |
| `safe_reference_skin` | Geometry-aligned identity texture, restricted to skin | Green |
| `mouth_skin_transition` | Learned/generated skin transition without reference-mouth pixels | Yellow |
| `nose_exclusion` | Exact source RGB | Magenta |

Definitions:

```text
direct_rgb_ownership = swept_mouth_union * edit_union

safe_reference_skin = edit_union
                    - dilate(direct_rgb_ownership, uncertainty_radius)

mouth_skin_transition = edit_union
                      - direct_rgb_ownership
                      - safe_reference_skin
```

The network input is:

```text
source_masked = source_rgb * (1 - edit_union) + fill * edit_union
```

The output contract is:

```text
mouth RGB       = direct decoder only inside direct_rgb_ownership
skin texture    = reference-conditioned only inside safe_reference_skin
transition RGB  = generated boundary correction inside mouth_skin_transition
exterior/nose   = exact source copy
```

No convex RGB mixture between an aligned reference mouth and a direct-generated
mouth is permitted.

## Required training tuple

```text
target frame and target geometry
source frame from same identity with different articulation
five references with different articulation coverage
target geometry reprojected through source projection19
all masks above in source pixels
matched wav2vec audio
```

Training must also construct source/reference counterfactuals while keeping the
target fixed. The generated mouth must remain invariant to irrelevant source or
reference articulation.

## Acceptance gates

1. Source and target lips are entirely contained by `swept_mouth_union`.
2. `direct_rgb_ownership` and `safe_reference_skin` do not overlap.
3. `nose_exclusion` has zero generated alpha.
4. Exterior pixels are bit-exact source pixels.
5. Raw reference-crop landmarks are never interpreted in source coordinates.
6. Changing source/reference articulation does not move the output mouth.
7. Each generated frame contains one connected lip contour, not duplicated
   contours from two RGB branches.
