# HDTF Lower-Face Data Contract V1

This is Milestone 2 of the lower-face generator plan. It implements and
validates data geometry only. It does not train or invoke a renderer.

## Coordinate Flow

```text
normalized HDTF frame
  -> MediaPipe 468-point xyz
  -> stable aligned 512x512 face transform
  -> inverse head rotation
  -> interocular-scale-normalized lower-face xyz
  -> projection19 replay into the aligned face
  -> stable aspect-preserving 320x256 lower-face crop
```

The crop is fixed for each processed sequence. It may extend slightly outside
the aligned face and uses reflected padding, preventing chin or jaw truncation
without stretching the image.

## Saved Files

Each clip is written below:

```text
C:\LipSyncAnim_HDTF_ProbeData\processed\lower_face_v1\<clip_id>\
```

Files:

```text
lower_face_geometry_xyz.npy   [T,N,3] head-frontalized geometry
lower_face_projection19.npy   [T,19] exact inverse placement contract
lower_face_landmarks_face.npy [T,N,2] direct aligned-face QA coordinates
lower_face_landmarks_crop.npy [T,N,2] direct 320x256 crop coordinates
face_landmarks_xy.npy         [T,478,2] compact mask/raster source
face_rotations.npy            [T,3,3]
face_to_crop_affine.npy       [2,3]
crop_to_face_affine.npy       [2,3]
contract.json                 crop and mask-generation policy
crops/*.jpg                   320x256 lower-face RGB
lower_face_qa_h264.mp4        four-panel QA video
lower_face_qa_sheet.jpg       representative frames
_COMPLETE.json                clip metrics and provenance
```

Dense masks are intentionally derived at dataset load time from
`face_landmarks_xy.npy`. Storing all masks for the complete HDTF dataset would
consume hundreds of gigabytes without adding information.

## Mask Modes

The contract supports both:

```text
soft_rectangle
anatomical_nose_excluded
```

The QA panel visualizes the anatomical channels as:

```text
blue:  boundary ring
green: lower-face motion region
red:   lip/oral core
```

The soft rectangle is the preferred broad smoothing support for the current
pilot. The anatomical support remains available as an ablation and for loss
weighting.

## Pilot Command

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTHONPATH = "$PWD\0325\src"

python 0325\scripts\prepare_hdtf_lower_face_pilot.py `
  --max-frames 300 `
  --qa-stride 5 `
  --overwrite
```

Default pilot clips:

```text
AnnMarieBuerkle_0
DanKildee1_0
JohnKasich3_0
MarkWarner_0
MittRomney_0
```

## Pilot Result

```text
clips:                         5
frames:                        1,500
MediaPipe detection ratio:     1.0 for every clip
minimum landmark coverage:     1.0 for every clip
mean projection replay RMSE:   0.0000061 to 0.0000121 px
maximum projection replay RMSE:0.0000132 to 0.0000201 px
```

Both automated gates pass:

```text
mean reprojection RMSE < 0.5 px
all contracted lower-face landmarks inside the padded crop
```

Aggregate outputs:

```text
0325\runs\lower_face_v1_pilot\summary.json
0325\runs\lower_face_v1_pilot\five_clip_lower_face_qa_concat_h264.mp4
0325\runs\lower_face_v1_pilot\five_clip_lower_face_qa_sheet.jpg
```

## Next Gate

The next milestone is lower-face motion representation validation. It will fit
PCA using training identities only and train a visual reconstruction probe for
explicit lip, jaw, articulation-anchor, chin, and regional flesh motion. No
audio-to-RGB renderer should be trained before that probe beats the
geometry81-only and zero-motion baselines.
