# Lower-Face Generator Architecture V5

Date: 2026-08-14

Canonical execution plan:
[LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN.md](LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN.md)

## Status

This document separates the **retained implementation** from the **V5
replacement that still requires dataset migration and retraining**.

- Implemented and retained: mixed HDTF/VoxCeleb2 data, source-space coordinate
  contract, target-to-source reprojection, geometry-first V4A structure,
  five-reference indexing, geometry/audio authority tests, and 16-frame
  temporal processing.
- Replaced by V5: V4B's soft pixel mixture between aligned-reference mouth RGB
  and direct-generated mouth RGB.
- Implemented as visualization/contract only: exclusive ownership masks in
  `LOWER_FACE_MASK_CONTRACT_V5.md`.
- Not yet trained: the V5 exclusive-ownership RGB renderer and every downstream
  authority/temporal checkpoint adapted to its output distribution.

## End-to-end architecture

```mermaid
flowchart TB
    subgraph P[Dataset and per-frame preprocessing]
        V[HDTF + VoxCeleb2 video] --> C[Face crop 320 x 256]
        V --> MP[MediaPipe 3D face landmarks]
        MP --> G[Canonical lower-face geometry 93 x 3]
        MP --> P19[projection19 + face-to-crop affine]
        V --> A[Audio waveform]
        A --> W[Wav2Vec2 layer-6 temporal features]
    end

    subgraph T[Cross-articulation training tuple]
        G --> TG[Driving target geometry at t]
        C --> SRGB[Source RGB at s]
        C --> R5[Five same-identity references]
        P19 --> SP[Source projection at s]
        TG --> RP[Exact target-to-source reprojection]
        SP --> RP
        RP --> PL[Projected target landmarks in source crop]
    end

    subgraph S[V4A geometry-first structure]
        PL --> RAS[Geometry rasterizer]
        TG --> RAS
        RAS --> V4A[V4A structure U-Net]
        V4A --> SF[Target lip/oral, jaw/flesh motion, edit and confidence fields]
    end

    subgraph M[V5 source-space mask contract]
        SRGB --> SM[Source mouth + native lower-face support]
        PL --> TM[Reprojected target mouth + driven support]
        SM --> UNION[Swept source/target mouth union]
        TM --> UNION
        MP --> NOSE[MediaPipe nose exclusion]
        SF --> EDIT[Connected lower-face edit union]
        UNION --> EDIT
        NOSE --> EDIT
        EDIT --> OWN[Exclusive ownership partition]
        OWN --> DM[Direct RGB mouth ownership]
        OWN --> RS[Safe reference-skin ownership]
        OWN --> TR[Mouth/skin transition ring]
        EDIT --> CORE[Opaque inpaint core]
        EDIT --> FEATHER[Outer distance-transform feather]
    end

    subgraph X[V5 exclusive-ownership RGB renderer]
        SRGB --> HOLE[Source RGB with complete lower-face hole]
        EDIT --> HOLE
        R5 --> ALIGN[Geometry-indexed reference alignment]
        PL --> ALIGN
        HOLE --> DEC[Shared contextual encoder]
        SF --> DEC
        TG --> DEC
        ALIGN --> SKIN[Reference-conditioned skin decoder]
        DEC --> MOUTH[Direct mouth/oral RGB decoder]
        DEC --> TRANS[Boundary/illumination residual decoder]
        W --> AUDIO[Audio authority conditioning]
        AUDIO --> MOUTH
        AUDIO --> TRANS
        MOUTH --> COMP[Hard ownership composition]
        DM --> COMP
        SKIN --> COMP
        RS --> COMP
        TRANS --> COMP
        TR --> COMP
        COMP --> LF[Completed lower-face RGB]
    end

    subgraph Q[Authority and sequence refinement]
        LF --> GA[Geometry + teeth authority]
        TG --> GA
        W --> AA[Matched/shuffled audio authority]
        GA --> AA
        AA --> SYNC[16-frame Stable SyncNet supervision]
        SYNC --> TEMP[16-frame Conv3D temporal refinement]
    end

    subgraph O[Final source-preserving compositor]
        TEMP --> BLEND[One-pass lower-face composite]
        SRGB --> BLEND
        CORE --> BLEND
        FEATHER --> BLEND
        NOSE --> BLEND
        BLEND --> OUT[Final full face/frame]
    end
```

## Inputs seen by the generator

| Input | Shape or count | Role |
|---|---:|---|
| Masked source RGB | `3 x 256 x 320` | Preserves upper face, pose, illumination, and surrounding context. |
| Five reference RGB crops | `5 x 3 x 256 x 320` | Supplies identity-specific skin and texture, not target mouth pixels. |
| Canonical lower-face geometry | `93 x 3` | Specifies target lip, jaw, chin, and lower-face shape. |
| Source projection | `projection19` + affine | Places driving geometry into the source frame's pose and crop. |
| Structure fields | lip, motion, edit, confidence | Gives explicit spatial authority to target geometry. |
| Wav2Vec2 layer-6 window | temporal `768-D` tokens | Supplies phoneme/viseme timing independently of geometry. |
| Nose exclusion | `1 x 256 x 320` | Guarantees exact source ownership around the nose. |

## The architectural change

### Rejected V4B/R7E path

```text
aligned_reference_rgb * reference_skip
+ direct_completion * (1 - reference_skip)
    -> two mouths can both contribute to one pixel neighborhood
    -> detail, geometry, audio, and temporal adapters preserve the ghosting
```

### V5 path

```text
direct mouth decoder      owns direct_rgb_ownership only
reference texture decoder owns safe_reference_skin only
transition decoder        owns mouth_skin_transition only
source RGB                owns nose and everything outside edit_union
```

The masks are mutually exclusive. No learned scalar is allowed to mix a
reference mouth contour with a generated mouth contour.

## Final composition rule

Let `D`, `R`, and `T` be mutually exclusive direct-mouth, reference-skin, and
transition ownership masks. Let `E` be the lower-face edit alpha after nose
exclusion.

```text
completed = D * direct_mouth_rgb
          + R * aligned_reference_skin_rgb
          + T * transition_rgb

final = source_rgb * (1 - E) + completed * E
```

`E = 1` in the opaque inpaint core. Fractional alpha is permitted only in the
narrow exterior feather and upper transition. The nose exclusion and exterior
remain exact source pixels.

## Training supervision

| Objective | Enforcement |
|---|---|
| Remove the old articulation | Source and target mouths are both inside the opaque swept union. |
| Follow target geometry | Structure losses, geometry reconstruction, correct-vs-shuffled geometry ranking, and causal geometry sweeps. |
| Follow speech timing | Matched-vs-shuffled Wav2Vec ranking and 16-frame Stable SyncNet loss. |
| Preserve identity | Five geometry-indexed references restricted to non-mouth skin ownership. |
| Prevent duplicate lips | Exclusive masks, one-connected-lip visual gate, and no reference-mouth RGB path. |
| Preserve detail | Regional perceptual/adversarial losses on direct mouth and safe skin separately. |
| Avoid seams | Context decoder, transition-ring gradient/color loss, opaque core, and 2-3 px exterior feather. |
| Avoid jitter | 16-frame Conv3D refinement plus temporal RGB, landmark, and alpha losses. |

## Training order

1. Regenerate/cache V5 source-space ownership masks for accepted HDTF and
   VoxCeleb2 clips.
2. Retain or warm-start V4A, then verify same-frame and cross-articulation mask
   placement independently.
3. Train the V5 RGB renderer without audio or temporal adapters.
4. Pass single-contour, geometry counterfactual, held-out identity, and visual
   cross-driving gates.
5. Retrain geometry/teeth authority on V5 completions.
6. Retrain Wav2Vec audio authority with matched/shuffled ranking.
7. Apply Stable SyncNet and Conv3D temporal training only after static V5 RGB
   passes visual inspection.

## Acceptance gates

- Reprojection RMSE is measured in source pixels and remains below the declared
  coordinate threshold.
- Source and target mouth supports are fully contained in direct ownership.
- Direct mouth and safe reference skin have zero overlap.
- Generated alpha is zero in the nose exclusion and outside the edit region.
- Exterior source pixels are bit exact.
- Correct geometry beats shuffled geometry.
- Correct audio beats shifted/shuffled audio over 16-frame clips.
- Reference/source articulation swaps do not move the generated mouth.
- Every frame contains one connected lip contour; duplicated contours are an
  automatic visual rejection.
