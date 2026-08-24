# Lower-Face Completion Dataset V2

## Why V2 Exists

The earlier RGB pipeline treated the lips as the editable region and preserved
the surrounding jaw, chin, and lower-cheek pixels. That contract prevents the
renderer from jointly changing phoneme-dependent lip position, jaw opening,
chin translation, facial-flesh tension, and perioral appearance.

V2 changes the supervised task from mouth-patch synthesis to broad lower-face
completion:

```text
target lower-face RGB
  -> remove the complete valid facial region below the nose
  -> retain upper-face and nose context
  -> condition on audio, target lower-face motion, pose, and references
  -> reconstruct coherent lips + jaw + chin + lower-cheek skin
```

The old mouth-ROI datasets and checkpoints are not modified.

## Domains And Splits

V2 uses the existing identity-disjoint splits:

| Domain | Available split clips | Source location |
|---|---:|---|
| HDTF | 412 | `D:\LipSyncAnim_HDTF\clips_cfr25` |
| VoxCeleb2 | 4,669 | `C:\LipSyncAnim_VoxCeleb2_Work\raw_clips` |

HDTF contributes longer, high-quality frontal speech. VoxCeleb2 adds identity,
pose, illumination, resolution, compression, and capture-condition diversity.
The datasets retain separate domain labels so sampling ratios and metrics can
be reported independently.

## Image Contract

```text
tracked source frame
  -> temporally stable aligned 512x512 face
  -> stable aspect-preserving 320x256 lower-face crop
  -> reflected padding when chin/jaw reaches outside the aligned face
```

The crop is fixed per clip and contains all 93 contracted points:

```text
40 lip points
21 jaw/chin points
32 cheek/perioral-flesh points
```

No phoneme-dependent mouth rectangle determines this crop.

## Mask Contract

The training hole is:

```text
M_edit = (eroded face oval AND below nose base)
         UNION jaw-boundary support
         MINUS dilated MediaPipe nose hull
```

At dataset load time:

```text
source_masked = target_rgb * (1 - M_edit)
```

Functional channels are retained separately:

| Channel | Purpose |
|---|---|
| `edit` | Complete lower-face hole presented to the inpainting renderer |
| `inpaint_core` | Eroded opaque lower-face interior |
| `lip_oral` | Lip/oral region for weighted geometry and detail loss |
| `motion` | Jaw, chin, and lower-cheek skin outside the lips |
| `ring` | Narrow anatomical boundary for alpha/boundary loss |
| `nose_exclusion` | Region that must remain source-authoritative |
| `soft_rectangle` | Controlled rectangular-support ablation only |

Masks are reconstructed from `face_landmarks_xy.npy`; millions of redundant
mask PNGs are therefore not stored.

## Per-Clip Assets

```text
crops/*.jpg                       untouched 320x256 target RGB
face_landmarks_xy.npy             aligned full-face landmark source
lower_face_geometry_xyz.npy       frontalized 93x3 lower-face geometry
lower_face_projection19.npy       exact source-view replay transform
lower_face_landmarks_face.npy     direct aligned-face QA points
lower_face_landmarks_crop.npy     direct crop-space QA points
face_rotations.npy                framewise head rotations
pose6.npy                         global head-pose condition
valid_frames.npy                  direct MediaPipe detection flags
face_to_crop_affine.npy
crop_to_face_affine.npy
contract.json
qa_f*.jpg
qa_sheet.jpg
_COMPLETE.json
```

The manifest also records the existing wav2vec layer-6 feature path. Audio is
referenced rather than copied.

## Runtime Sample

`LowerFaceCompletionDatasetV2` returns:

```text
source_masked                 [3,256,320]
target                        [3,256,320]
references                    [5,3,256,320]
target_points_px              [93,2]
target_geometry_xyz           [93,3]
projection19                  [19]
pose6                         [6]
edit/inpaint_core/lip_oral/
motion/ring/nose_exclusion    [1,256,320]
domain, identity, clip, frame
```

## QA Gates

A clip enters the training manifest only when all gates pass:

```text
direct MediaPipe detection ratio >= 90%
maximum missing run <= 10 frames
projection replay RMSE < 0.5 px
all 93 points remain inside the padded crop
edit support covers 5-75% of the crop
wav2vec layer-6 features exist
```

## Build Commands

The process is resumable. Existing `_COMPLETE.json` clips are skipped.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

.\0325\scripts\prepare_lower_face_dataset_v2.ps1 `
  -Domain hdtf `
  -Workers 4 `
  -OutputRoot C:\LipSyncAnim_LowerFace_V2

.\0325\scripts\prepare_lower_face_dataset_v2.ps1 `
  -Domain voxceleb2 `
  -Workers 6 `
  -OutputRoot C:\LipSyncAnim_LowerFace_V2
```

To run both domains sequentially, including resume behavior:

```powershell
.\0325\scripts\continue_lower_face_dataset_v2_all.ps1
```

For maximum stable CPU use on the local 12400F, with visible per-worker frame
progress:

```powershell
.\0325\scripts\continue_lower_face_dataset_v2_all.ps1 `
  -HdtfWorkers 10 `
  -VoxWorkers 10 `
  -FrameProgressEvery 100
```

The console keeps three persistent progress bars:

```text
ALL DATASET finalized   HDTF + VoxCeleb2 frames fully written
ALL DATASET work        detect and write passes, including active clips
<domain> clips          completed clips in the current domain
```

HDTF contributes `1,427,622` frames and split-assigned VoxCeleb2 contributes
`750,765`, for a global total of `2,178,387` frames. The VoxCeleb2 invocation
inherits the completed HDTF offset instead of resetting the global bar.
`FrameProgressEvery` controls how often active worker state refreshes the
aggregate display; it does not change preprocessing speed.

Outputs:

```text
C:\LipSyncAnim_LowerFace_V2\manifest_hdtf.jsonl
C:\LipSyncAnim_LowerFace_V2\manifest_voxceleb2.jsonl
C:\LipSyncAnim_LowerFace_V2\manifest_mixed.jsonl
C:\LipSyncAnim_LowerFace_V2\summary_hdtf.json
C:\LipSyncAnim_LowerFace_V2\summary_voxceleb2.json
```

Progress can be inspected without interrupting preprocessing:

```powershell
.\0325\scripts\get_lower_face_dataset_v2_progress.ps1
```

## Pilot Verification

One identity-disjoint validation clip from each domain passed the complete
loader and QA path. In representative frames, `M_edit` covers approximately
44% of the HDTF crop and 36% of the VoxCeleb2 crop, compared with approximately
4-7% for the lip-only support.

```text
C:\LipSyncAnim_LowerFace_V2_Pilot\mixed_hdtf_voxceleb2_qa_sheet.jpg
```

QA sheet columns are:

```text
target | lower-face-masked source | edit overlay | ring/motion/lip channels
```

## Architectural Consequence

The current square mouth-ROI V8 renderer cannot consume this dataset unchanged.
The next renderer must support rectangular feature maps and synthesize the
entire `M_edit` area. Audio motion prediction, 93-point geometry, projection,
and five-reference identity features remain useful, but losses and alpha
support must be defined over jaw/flesh as well as lips.
