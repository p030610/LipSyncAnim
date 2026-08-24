# Evidence-Grounded Plan for an Audio-Driven Lower-Face Generator

## 1. Purpose

The current system generates a mouth ROI and then attempts to reconcile it with
an unchanged source face. This representation is too narrow for natural speech.
Speech changes not only the lip contour and oral cavity, but also the jaw,
chin, nasolabial folds, lower cheeks, and the position and tension of the mouth
relative to the nose and eyes.

The proposed replacement is an **audio-driven, geometry-constrained lower-face
motion and appearance generator**. It should generate a coherent lower-face
state first and treat blending as the final boundary operation, rather than ask
postprocessing to repair an anatomically inconsistent mouth insertion.

This document distinguishes three things:

1. What published work directly demonstrates.
2. What we infer from that evidence for this project.
3. Which parts constitute our proposed research contribution rather than a
   reproduction of one paper.

## 2. Evidence Behind the Main Decisions

### 2.1 Generate facial motion beyond the lips

**Evidence.** MeshTalk models full-face 3D animation and explicitly separates
audio-correlated from audio-uncorrelated facial information. Its motivation
includes realistic co-articulation and avoiding static or uncanny facial
motion. FaceFormer uses long-term audio context and self-supervised speech
representations to predict sequences of 3D face meshes. Wu et al. explicitly
argue that speech-driven facial motion has both composite temporal structure and
regional spatial structure, and that local facial regions should not be treated
as one globally correlated signal.

- [MeshTalk: 3D Face Animation from Speech using Cross-Modality Disentanglement, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Richard_MeshTalk_3D_Face_Animation_From_Speech_Using_Cross-Modality_Disentanglement_ICCV_2021_paper.pdf)
- [FaceFormer: Speech-Driven 3D Facial Animation with Transformers, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Fan_FaceFormer_Speech-Driven_3D_Facial_Animation_With_Transformers_CVPR_2022_paper.pdf)
- [Speech-Driven 3D Face Animation with Composite and Regional Facial Movements, 2023](https://arxiv.org/abs/2308.05428)

**Our judgment.** `geometry81` is useful as a lip-specific condition, but it
cannot be the complete motion contract. The new representation must include
jaw and lower-face deformation, while keeping head pose separate from speech
articulation.

### 2.2 Separate motion prediction from appearance rendering

**Evidence.** SadTalker predicts explicit 3D motion coefficients and then maps
them into a 3D-aware renderer. It models expression and head pose separately to
reduce coupling. VideoReTalking divides video editing into canonical expression
generation, audio-driven lip synchronization, and face enhancement. GeneFace++
also separates a generic audio-to-motion model from a motion-to-video renderer
and adds temporal motion regularization.

- [SadTalker: Learning Realistic 3D Motion Coefficients for Stylized Audio-Driven Single Image Talking Face Animation, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_SadTalker_Learning_Realistic_3D_Motion_Coefficients_for_Stylized_Audio-Driven_Single_CVPR_2023_paper.html)
- [VideoReTalking: Audio-based Lip Synchronization for Talking Head Video Editing In The Wild, 2022](https://arxiv.org/abs/2211.14758)
- [GeneFace++: Generalized and Stable Real-Time Audio-Driven 3D Talking Face Generation, 2023](https://arxiv.org/abs/2305.00787)

**Our judgment.** A single network should not be responsible for discovering
speech motion, placing that motion anatomically, recovering identity texture,
and hiding the composite boundary. We should train a temporal lower-face motion
predictor first, then condition a separate image renderer on its output.

### 2.3 Use multiple identity references and feature deformation

**Evidence.** DINet uses five reference facial images, spatially deforms their
features, and combines those features with source-frame attributes in an
inpainting decoder. The paper argues that feature deformation preserves
high-frequency details better than directly generating pixels from a compact
latent embedding.

- [DINet: Deformation Inpainting Network for Realistic Face Visually Dubbing on High Resolution Video, 2023](https://arxiv.org/abs/2303.03988)

**Our judgment.** Retain five identity references, but select them for motion
coverage rather than uniformly at random. Feature-space deformation should
supply identity-specific lips, teeth, chin texture, and wrinkles. A residual
inpainting decoder should synthesize only disoccluded or unsupported pixels.

### 2.4 Model non-rigid flow and occlusion explicitly

**Evidence.** The Thin-Plate Spline Motion Model predicts flexible motion for
feature warping and uses multi-resolution occlusion masks to fuse warped and
generated content. This demonstrates that non-rigid feature transport and
occlusion handling are complementary rather than interchangeable.

- [Thin-Plate Spline Motion Model for Image Animation, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Zhao_Thin-Plate_Spline_Motion_Model_for_Image_Animation_CVPR_2022_paper.html)

**Our judgment.** The lower-face renderer should output multi-scale flow plus
confidence/occlusion. Visible source or reference texture should be warped;
newly exposed oral cavity, stretched lips, and unsupported skin should be
completed by the decoder. Direct opaque RGB replacement should not be the
default operation over the entire lower face.

### 2.5 Enforce audio-video synchronization with a frozen expert

**Evidence.** Wav2Lip showed that a strong, separately trained lip-sync expert
can provide effective supervision for arbitrary-identity lip generation.
SyncTalkFace further uses audio-linked visual lip memory and both audio-visual
and visual-visual synchronization objectives to preserve phoneme-level visual
detail.

- [A Lip Sync Expert Is All You Need for Speech to Lip Generation In The Wild, ACM MM 2020](https://arxiv.org/abs/2008.10010)
- [SyncTalkFace: Talking Face Generation with Precise Lip-Syncing via Audio-Lip Memory, 2022](https://arxiv.org/abs/2211.00924)

**Our judgment.** Reuse the existing frozen Stable SyncNet path as a 16-frame
clip loss, but do not let SyncNet be the only motion supervisor. Synchronization
loss cannot independently guarantee correct jaw displacement, identity, image
sharpness, or temporal skin behavior.

### 2.6 Avoid regression-to-mean motion

**Evidence.** CodeTalker identifies continuous regression-to-mean as a cause of
over-smoothed speech-driven facial motion and learns a discrete motion prior
through self-reconstruction. GeneFace++ uses a motion prior and temporal
regularization to suppress implausible motion outliers.

- [CodeTalker: Speech-Driven 3D Facial Animation with Discrete Motion Prior, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Xing_CodeTalker_Speech-Driven_3D_Facial_Animation_With_Discrete_Motion_Prior_CVPR_2023_paper.pdf)
- [GeneFace++](https://arxiv.org/abs/2305.00787)

**Our judgment.** Begin with a continuous lower-face motion model for a
controlled pilot. If jaw and cheek motion remain damped, add a VQ motion prior
or mixture-density head rather than simply enlarging the RGB renderer.

### 2.7 Preserve context without trusting either a pure hard mask or a mask-free renderer

**Evidence.** Diff2Lip attributes quality degradation partly to incomplete
context and uses an audio-conditioned generative model. The recent UniSync
preprint explicitly identifies local color discrepancies in mask-based methods
and background misalignment in mask-free methods, motivating a hybrid strategy.
Because UniSync is a recent preprint, it is supporting evidence rather than the
sole basis of this design.

- [Diff2Lip: Audio Conditioned Diffusion Models for Lip-Synchronization, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Mukhopadhyay_Diff2Lip_Audio_Conditioned_Diffusion_Models_for_Lip-Synchronization_WACV_2024_paper.html)
- [UniSync: Towards Generalizable and High-Fidelity Lip Synchronization for Challenging Scenarios, 2026](https://arxiv.org/abs/2603.03882)

**Our judgment.** Train with broad lower-face context, but enforce an anatomical
edit support during inference. The renderer should see enough context to match
skin color and tension while the final alpha remains constrained away from the
nose, hair, ears, clothes, and background.

## 3. Proposed Data Representation

### 3.1 Stable image coordinate system

Use the existing aligned `512 x 512` face frame. Define a lower-face crop in
that stable coordinate system rather than deriving a new square from each mouth
box.

Initial pilot resolution:

```text
aligned face:       512 x 512
lower-face crop:    natural rectangular aspect ratio
network input:      320 x 256, padded rather than stretched
high-resolution V2: 384 x 320 after the pilot succeeds
```

The crop extends horizontally across the inner cheeks and vertically from a
nose-base safety line to below the chin. Its transform is stored per frame and
is independent of the current phoneme.

### 3.2 Anatomical edit support

Retain the previously developed set construction:

```text
M_face_lower = facial_skin AND below_nose AND inside_jaw_boundary

M_requested =
    (corner_extended_perioral AND facial_skin)
    OR safe_face_below_nose

M_edit = (M_requested OR M_face_lower) AND NOT M_nose_safe
```

Divide it into functional masks:

```text
M_core:
    lips, oral cavity, central chin
    generated or completed with high confidence

M_motion:
    jaw, lower cheeks, nasolabial and perioral skin
    source/reference feature warping plus residual correction

M_ring:
    narrow outer transition inside valid facial skin
    learned fractional alpha
```

This is not equivalent to replacing one large rectangle. Pixels outside
`M_edit` must be copied exactly from the source frame.

### 3.3 Lower-face motion contract

The first version should use:

```text
lip_geometry81
articulation_anchor3
jaw_hinge_or_opening
jaw_translation3
frontalized chin and jaw-contour landmarks
lower-cheek/nasolabial PCA coefficients
teeth score
pose6
source projection
```

MediaPipe 3D landmarks are inverse-rotated by head pose and normalized by a
rigid facial scale. Lower-face PCA is fitted only on the training identities.
The lip vector remains explicit so that controllability and existing geometry
metrics are preserved.

## 4. Proposed Architecture

### 4.1 Stage A: Temporal Lower-Face Motion Predictor

```text
wav2vec layer-6 sequence
+ pitch/energy features
+ optional speaking-style embedding
        |
        v
temporal encoder
  - non-autoregressive Transformer or temporal convolution pilot
  - long audio context
        |
        +--> frontalized lip geometry81
        +--> articulation anchor3
        +--> jaw parameters
        +--> lower-face PCA motion
        +--> teeth score
```

Head pose is not predicted from speech for video dubbing. Source `pose6` and
source camera projection remain authoritative. Predicted articulation is
reprojected into the source head pose.

### 4.2 Stage B: Spatial Condition Builder

Rasterize the predicted motion in the lower-face crop:

```text
lip contour heatmaps
inner-mouth and teeth maps
jaw/chin landmark heatmaps
lower-face deformation field prior
source and target motion masks
pose maps
```

This gives the renderer local spatial evidence instead of only a global motion
embedding.

### 4.3 Stage C: Multi-Reference Lower-Face Renderer

Inputs:

```text
masked current lower-face RGB
five identity reference lower-face images
reference motion descriptors
target spatial conditions
wav2vec window
source pose/projection
M_core, M_motion, M_ring
```

Network:

```text
source context encoder
five shared-weight reference encoders
target-conditioned multi-scale deformation
reference attention/fusion
occlusion-aware inpainting decoder
```

Outputs:

```text
completed lower-face RGB
multi-scale source/reference flow
occlusion/confidence maps
RGB residual
learned alpha restricted to M_edit
auxiliary reconstructed motion
```

The candidate architecture is DINet-like in its use of multiple references and
deformation/inpainting, but differs by using an explicit lower-face motion
contract, source-frame feature preservation, anatomical masks, and separate
core/motion/ring behavior.

### 4.4 Stage D: Anatomically Constrained Composite

```text
M_core:
    candidate/completion dominates

M_motion:
    confidence-weighted warped source/reference + residual RGB

M_ring:
    learned alpha with boundary color/gradient supervision

outside M_edit:
    exact source copy
```

GFPGAN is optional detail restoration after this stage. It must not determine
motion or anatomical placement.

## 5. Reference Selection

Five references are retained because DINet provides direct evidence for this
multi-reference setting. We should improve selection rather than increase the
count immediately.

Select references by farthest-point sampling over:

```text
lip geometry
jaw opening
lip rounding/stretching
teeth visibility
head pose
```

Desired coverage:

1. Closed or nearly closed mouth.
2. Wide-open jaw.
3. Rounded lips.
4. Horizontally stretched lips.
5. Teeth-visible articulation.

The same five references remain fixed for a rendered sequence to avoid
reference-switch flicker.

## 6. Training Plan

### Phase 0: Data QA

- Build stable lower-face crops and transforms.
- Validate MediaPipe nose exclusion and jaw boundary masks.
- Verify inverse head rotation and reprojection.
- Measure landmark dropout, motion blur, and crop coverage.
- Build identity-disjoint train/validation/test splits.

### Phase 1: Motion representation autoencoding

Train a lower-face motion autoencoder using visual ground truth only. Confirm
that its reconstruction preserves jaw opening, lip placement, and cheek/chin
motion. A discrete VQ prior is deferred until continuous reconstruction is
working.

### Phase 2: Audio-to-motion training

Train audio to the lower-face motion contract with:

```text
landmark/coordinate loss
jaw and articulation-anchor loss
velocity and acceleration loss
teeth loss
correct-audio vs shuffled-audio ranking loss
optional motion-prior/codebook loss
```

### Phase 3: Renderer self-reconstruction

Use intact target lower faces as ground truth. Mask the target articulation from
the source input and render it from target motion plus identity references.

Renderer losses:

```text
region-weighted Charbonnier/L1
LPIPS or VGG perceptual loss
edge and Laplacian detail loss
flow and occlusion consistency
outside-mask exact preservation
alpha-support supervision
identity feature preservation
```

### Phase 4: Counterfactual old-articulation removal

Replace the source lower-face articulation with another frame from the same
identity while retaining the intact current frame as target. This prevents the
network from copying the original jaw and mouth state.

The replacement must cover the complete speech-dependent lower-face support,
not only the lip polygon.

### Phase 5: Temporal and synchronization training

Train 16-frame clips with:

```text
frozen Stable SyncNet loss
temporal feature/flow consistency
motion velocity and acceleration losses
correct-vs-shuffled audio ranking
geometry/motion cycle supervision
```

Adversarial training is added only after reconstruction, control, and temporal
stability are verified. Otherwise, the discriminator can improve texture while
hiding incorrect motion.

## 7. Evaluation

### 7.1 Required test modes

1. Same-frame reconstruction.
2. Same-identity cross-audio.
3. Cross-identity HDTF audio driving.
4. Static portrait driving.
5. Animation-domain adaptation.
6. Motion blur and large-jaw-opening stress tests.

### 7.2 Metrics

Report regions separately:

```text
full aligned face PSNR / SSIM / LPIPS
lower-face PSNR / SSIM / LPIPS
mouth-core PSNR / LPIPS
lip landmark NME
jaw/chin landmark NME
articulation-anchor error in pixels
SyncNet confidence/distance
temporal warping error
outside-mask source-preservation error
boundary color and gradient discrepancy
```

PSNR alone is insufficient because copying the source lower face can score well
while ignoring the driving speech.

### 7.3 Required ablations

```text
mouth-only ROI vs lower-face ROI
geometry81 only vs full lower-face motion
without articulation anchor
without jaw condition
one random reference vs five random references
five random references vs five coverage-selected references
direct RGB generation vs feature deformation
without occlusion/confidence
without SyncNet
without temporal losses
hard alpha vs learned constrained alpha
continuous motion vs discrete motion prior
```

## 8. What We Should Not Do

### Do not simply enlarge the old mouth rectangle

That would increase the artifact area without introducing jaw or flesh motion
supervision.

### Do not hard-replace the complete lower face

It risks identity drift, illumination discontinuity, and visible cheek/jaw
boundaries. The lower face should be a mixture of feature warping, completion,
and constrained alpha.

### Do not use GFPGAN as the motion model

GFPGAN is a restoration prior. Even a condition-aware version cannot replace an
explicit temporal motion representation and anatomically correct projection.

### Do not begin with diffusion

Diff2Lip supports the value of broad context and generative priors, but a
diffusion renderer is unnecessarily expensive for the first controlled pilot
on a 12 GB GPU. It also makes geometry controllability and diagnosis harder.

### Do not train audio directly to RGB without explicit motion probes

The current project already demonstrates that a renderer can reduce pixel loss
while weakly following the requested motion. Motion must be independently
measurable before appearance synthesis.

## 9. Research Contribution We Can Reasonably Claim If It Works

The proposal is not novel merely because it generates a larger crop. A
defensible contribution would be the combination of:

1. A pose-separated, explicit lower-face speech-motion representation that
   includes lips, articulation anchor, jaw, chin, and regional flesh motion.
2. Audio-driven motion prediction with measurable controllability.
3. Multi-reference, occlusion-aware feature deformation and inpainting.
4. Anatomically constrained lower-face compositing using the existing
   nose-excluded facial-skin mask construction.
5. Evaluation across real human and stylized animation domains.

The novelty claim must be revisited after a broader systematic literature
search. The papers above justify the engineering decisions, but combining known
components is publishable only if the lower-face representation, training
contract, or cross-domain result provides a clear empirical advance.

## 10. Recommended First Pilot

```text
Dataset:            HDTF only
Input resolution:   320 x 256 lower-face crop
Motion:             continuous lower-face PCA + explicit lip/jaw/anchor values
Audio:              wav2vec layer-6 + pitch/energy
References:         five coverage-selected frames
Renderer:           multi-scale deformation + occlusion-aware U-Net
Training:           reconstruction, then counterfactual source replacement,
                    then 16-frame temporal/SyncNet tuning
Postprocessing:     no GFPGAN during the first motion/control evaluation
```

Pilot success criteria:

```text
1. Jaw and articulation-anchor predictions beat a zero-motion baseline.
2. Cross-audio output visibly changes lower-face motion with the driver.
3. The generated motion probe matches the requested motion.
4. Outside-mask pixels remain unchanged.
5. Lower-face temporal error improves over the mouth-only pipeline.
6. A human review prefers lower-face generation on jaw-open and stretched-lip
   phonemes without introducing more boundary or identity artifacts.
```

Only after these criteria pass should the model scale to mixed HDTF,
VoxCeleb2, MEAD, animation adaptation, higher resolution, or a discrete/diffusion
motion prior.
