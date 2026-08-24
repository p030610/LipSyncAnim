# Lower-Face Motion Representation Probe V1

## Purpose

This milestone tests whether lower-face speech motion can be represented
compactly and whether `geometry81` alone is sufficient to recover jaw, chin,
and cheek motion. It does not train an RGB renderer or an audio predictor.

## Identity Split

PCA and ridge regression are fitted only on five HDTF training identities:

```text
AdamKinzinger0_0
AdamSchiff_0
AlexandriaOcasioCortez_0
AndyKim_0
BarackObama_0
```

Evaluation uses five disjoint validation identities:

```text
AnnMarieBuerkle_0
DanKildee1_0
JohnKasich3_0
MarkWarner_0
MittRomney_0
```

Each identity contributes 300 frames. Training and validation therefore use
1,500 frames each.

## Motion State

The 93-point lower-face contract is divided into:

```text
40 explicit lip points
21 jaw/chin points
32 cheek/perioral flesh points
```

The saved state contains:

```text
lip_geometry81
articulation_anchor_delta3
chin_delta3
jaw_opening
jaw_opening_delta
teeth_score
regional_pca_coefficients[32]
```

PCA is fitted only on the 53 non-lip regional points after subtracting a
per-identity neutral lower face. Neutral frames are selected from the lowest
20 percent of normalized lip opening.

## Baselines

Three validation reconstructions are compared in crop-space pixels:

```text
PCA-32 oracle:
    validation GT regional motion -> train-only PCA encode/decode

geometry81-only:
    validation geometry81 -> train-only ridge -> regional motion

zero motion:
    identity-neutral regional lower face
```

The PCA coefficients are encoded from validation GT. PCA performance therefore
measures representation capacity, not audio-prediction accuracy.

## Results

Average of the five validation-clip mean errors:

| Method | Regional RMSE |
|---|---:|
| PCA-32 oracle | 0.141 px |
| geometry81-only ridge | 2.668 px |
| zero motion | 2.332 px |

PCA-32 explains `99.9588%` of the regional variance in the training pilot.

Per-clip PCA mean error ranges from `0.106 px` to `0.161 px`. It beats both
baselines on every validation clip. The geometry81-only baseline is often worse
than zero motion, especially in jaw landmarks, demonstrating that lip shape is
not a sufficient lower-face motion contract.

Both automated gates pass:

```text
PCA beats zero motion on every validation clip
PCA beats geometry81-only on every validation clip
```

## Files

Model and metrics:

```text
0325\runs\lower_face_motion_probe_v1\lower_face_motion_probe_v1.npz
0325\runs\lower_face_motion_probe_v1\summary.json
```

Every processed train and validation clip also receives:

```text
lower_face_motion_state_v1.npz
```

Aggregate QA:

```text
0325\runs\lower_face_motion_probe_v1\five_clip_motion_probe_qa_concat_h264.mp4
0325\runs\lower_face_motion_probe_v1\five_clip_motion_probe_qa_sheet.jpg
```

QA colors:

```text
green:   direct GT regional landmarks
orange:  PCA-32 reconstruction
magenta: geometry81-only prediction
blue:    zero-motion identity neutral
```

## Commands

Preprocess the train-only pilot:

```powershell
python 0325\scripts\prepare_hdtf_lower_face_pilot.py `
  --clip-ids "AdamKinzinger0_0,AdamSchiff_0,AlexandriaOcasioCortez_0,AndyKim_0,BarackObama_0" `
  --max-frames 300 `
  --qa-stride 10 `
  --summary-out 0325\runs\lower_face_v1_train_pilot\summary.json `
  --overwrite
```

Fit and evaluate the representation:

```powershell
python 0325\scripts\fit_lower_face_motion_probe.py
```

## Interpretation and Next Step

The pilot supports the architectural decision to predict a separate regional
motion vector. It does not prove that audio can predict that vector.

The next milestone is a temporal audio-to-motion predictor:

```text
wav2vec layer-6 + F0 + energy
    -> temporal encoder
    -> geometry81 + anchor3 + chin3 + jaw opening + PCA32 + teeth
```

Its first gate is to beat zero-motion and geometry81-derived baselines on
identity-disjoint validation data before any lower-face RGB renderer is
trained.
