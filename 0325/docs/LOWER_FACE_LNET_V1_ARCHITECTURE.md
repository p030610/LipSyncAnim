# LowerFaceLNetV1 Architecture

## Scope and identity

`LowerFaceLNetV1` is an independent scratch implementation with architecture ID
`lower_face_lnet_v1_wav2vec_exclusive`. It retains the production
`LowerFaceTextureV5` 256 x 320 crop, five-reference, mask, three-head, and
exclusive-compositor contracts. It does not load original L-Net weights.

The default configuration is `base_channels=36`: 25,416,651 total and trainable
parameters. Reduced-width configurations are test fixtures and must never be
reported as the native capacity result.

## Data flow

```mermaid
flowchart LR
    S[Source RGB and masked source] --> SE[Source pyramid encoder]
    G[93 target points, geometry81, teeth, V5 masks] --> R[Deterministic rasterizer]
    R --> GE[Geometry pyramid encoder]
    RS[5 mouth-safe reference skin tensors] --> RE[Spatial reference encoder]
    RF[5 full RGB references] --> ID[Pooled identity encoder]
    A[Frozen Wav2Vec layer 6, 17 x 768] --> AA[Audio adapter]
    SE --> CA[16 x 20 bottleneck cross-attention]
    GE --> CA
    RE --> CA
    G --> GF[Geometry FiLM]
    ID --> IF[Identity FiLM]
    AA --> AF[Audio AdaIN / FiLM]
    CA --> FFC[4 compact FFC-style residual blocks]
    GF --> FFC
    IF --> FFC
    AF --> FFC
    FFC --> D[Shared decoder]
    D --> H1[Direct mouth RGB]
    D --> H2[Reference skin RGB]
    D --> H3[Transition RGB]
    H1 --> C[Exclusive ownership compositor]
    H2 --> C
    H3 --> C
    S --> C
    C --> O[Completed lower face and final output]
```

The spatial cross-attention occurs only at 16 x 20. Four compact FFC-style
residual blocks receive geometry, pooled reference identity, and audio
conditioning. The shared decoder emits exactly three RGB heads:

- `direct_mouth_rgb` owns the direct mouth support.
- `reference_skin_rgb` owns mouth-safe reference skin.
- `transition_rgb` owns the transition ring.

The externally supplied source, masked-source, reference, and training-target
RGB tensors are finite floating point in `[B,3,256,320]` or
`[B,5,3,256,320]`, normalized to `[0,1]`. The public model boundary rejects
non-finite or out-of-range RGB before rendering; it never silently clamps
invalid input. The ownership masks are mutually exclusive and partition every
editable pixel. The public model boundary range-checks every V5 mask and rejects alpha outside
the exclusive ownership/edit union or over the nose; malformed alpha is never
clamped. Soft alpha remains valid inside owned support.
The public model boundary range-checks every V5 mask and rejects alpha outside
the exclusive ownership/edit union or over the nose; malformed alpha is never
clamped. Soft alpha remains valid inside owned support.
There is no second lip compositor. `final_output` is source RGB outside fixed
`alpha_target_mask`; pixels in `nose_exclusion_mask` and all exterior pixels are
therefore copied bit-exactly.

## Authority contracts

### Spatial authority

`target_points_px[93,2]`, its raster, teeth, and V5 masks determine placement and
editable support. Audio and full-reference identity features cannot change
points, raster tensors, alpha, ownership, or nose exclusion.

### Audio authority

The renderer accepts a centered frozen Wav2Vec layer-6 window of exactly
`[B,17,768]`. Wav2Vec extraction is outside the trainable renderer. Audio may
change appearance within the existing support through bottleneck AdaIN/FiLM;
it has no spatial-mask authority.

### Reference authority

Five full references are reduced to a target-independent pooled identity token.
The spatial reference encoder sees `references_skin_rgb`, where mouth pixels are
removed. Reference order is therefore permutation invariant in evaluation.
Counterfactual references are real files from another identity in the same
split, with paths and hashes frozen in the v2 index.

### Pixel authority

Only the three ownership heads may supply editable pixels. Source RGB owns
everything outside alpha, including the nose exclusion. This is the enforceable
"no double-lip path" contract.

## Dataset v2 schema

The manifest row is a V5 extension of `lower_face_completion_dataset_v2` and
must identify:

- domain, identity, split, clip ID, frame count, and explicit FPS;
- crop root, 93-point lower-face geometry, `geometry81`, and Wav2Vec cache;
- `version_v5`, `mask_cache_format_v5`, `source_pairing_v5`, `mask_cache_v5`,
  and V5 chunk size;
- a real 16 kHz source audio path when sequence16 mel must be built.

The deterministic index schema is `lower_face_lnet_v1_index_v2`. It emits
`reconstruction`, `cross_articulation`, `reference_counterfactual`,
`source_counterfactual`, and `sequence16` records. It stores five temporally
excluded references, explicit supervision-validity flags, and real
counterfactual reference file/mask/geometry paths plus SHA-256 values.
The exact index file SHA-256 is distinct from its source-manifest SHA-256 and is
bound into every safe checkpoint and evaluation protocol before dataset/model
work.
The exact index file SHA-256 is distinct from its source-manifest SHA-256 and is
bound into every safe checkpoint and evaluation protocol before dataset/model
work.

`audio_window` is renderer input. `syncnet_mel` is auxiliary data used only by
the frozen SyncNet loss in M4/M5 and is never passed to the renderer.

## Differences from existing paths

Legacy lip-only paths edit a mouth ROI and then blend it back into an otherwise
static face. Legacy V5 already supplies the broader lower-face crop, anatomical
masks, three appearance branches, and exclusive ownership. L-Net v1 keeps those
V5 pixel contracts but replaces the V5 renderer core with separate
source/geometry/reference encoders, bottleneck cross-attention, FFC-style
blocks, pooled five-reference identity conditioning, and Wav2Vec conditioning.

VideoReTalking is a three-stage system: canonical-expression generation,
audio-driven lip synchronization, then face enhancement/post-processing. This
project does not reproduce that pipeline or its L-Net code. It uses published
ideas as behavioral comparison only, while preserving this repository's
geometry-authoritative lower-face tensor and exclusive compositor.

## Lineage and license facts

The local comparison checkout inspected for T6 is `G:\video-retalking`.
Its README identifies *VideoReTalking: Audio-based Lip Synchronization for
Talking Head Video Editing in the Wild*, SIGGRAPH Asia 2022, and links
<https://arxiv.org/abs/2211.14758> and
<https://github.com/OpenTalker/video-retalking>. Its local `LICENSE` is the
Apache License 2.0 and has SHA-256
`1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6`.

No VideoReTalking source was copied and no VideoReTalking/original L-Net weights
are loaded. No repository-level license file was found in this workspace during
T6, so this document makes no license claim for the surrounding project or its
datasets/checkpoints. Dataset and checkpoint rights must be reviewed separately
before redistribution.

## Code surfaces

- Renderer: [`../src/lower_face_generator_v2/lnet_v1.py`](../src/lower_face_generator_v2/lnet_v1.py)
- Contract: [`../src/lower_face_generator_v2/contract_lnet_v1.py`](../src/lower_face_generator_v2/contract_lnet_v1.py)
- Dataset/index: [`../src/lower_face_generator_v2/dataset_lnet_v1.py`](../src/lower_face_generator_v2/dataset_lnet_v1.py), [`../src/lower_face_generator_v2/index_lnet_v1.py`](../src/lower_face_generator_v2/index_lnet_v1.py)
- Loss/trainer: [`../src/lower_face_generator_v2/losses_lnet_v1.py`](../src/lower_face_generator_v2/losses_lnet_v1.py), [`../src/lower_face_generator_v2/trainer_lnet_v1.py`](../src/lower_face_generator_v2/trainer_lnet_v1.py)
- Safe checkpoint boundary: [`../src/lower_face_generator_v2/checkpoint_lnet_v1.py`](../src/lower_face_generator_v2/checkpoint_lnet_v1.py)
- Safe checkpoint boundary: [`../src/lower_face_generator_v2/checkpoint_lnet_v1.py`](../src/lower_face_generator_v2/checkpoint_lnet_v1.py)
- Legacy V5 remains separate in [`../src/lower_face_generator_v2/texture_v5.py`](../src/lower_face_generator_v2/texture_v5.py) and [`../src/lower_face_generator_v2/dataset_v5.py`](../src/lower_face_generator_v2/dataset_v5.py).
