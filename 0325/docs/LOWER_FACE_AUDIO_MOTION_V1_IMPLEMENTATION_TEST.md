# Lower-Face Audio Motion V1: Implementation and Test Procedure

## Scope

This milestone predicts lower-face motion parameters from audio. It does not
generate RGB pixels and does not invoke GFPGAN, AlignNet, or the lower-face
renderer scaffold.

## Implemented Contract

Input sequence at 25 FPS:

```text
wav2vec layer-6 sampled from 50 Hz at index 2 * video_frame
relative log-F0
voiced flag
voiced probability
relative log-RMS energy
```

Output per frame:

```text
geometry81                  81
articulation anchor delta    3
chin delta                   3
jaw-opening delta            1
regional PCA                32
total                       120
```

The pilot temporal model contains approximately `9.86M` parameters:

```text
input projection
four dilated temporal residual blocks
four Transformer encoder blocks
five semantic output heads
```

## Losses

```text
semantic SmoothL1 with jaw/anchor/PCA weighting
velocity loss
acceleration loss
decoded regional-PCA reconstruction loss
variance anti-collapse loss
correct-vs-shifted/shuffled audio ranking loss
```

The model predicts normalized targets. Checkpoints store the train-only target
mean and scale required for exact inference.

## Test Stages

### Stage 0: Unit and Contract Tests

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTHONPATH = "$PWD\0325\src"

python -m pytest `
  0325\tests\test_lower_face_prosody.py `
  0325\tests\test_lower_face_audio_motion.py `
  0325\tests\test_lower_face_motion_representation.py `
  -q
```

Checks:

```text
F0/RMS outputs are finite and normalized
prosody resampling has the requested length
video frame n maps to audio frame 2n
state packing is exactly 120D
model forward/backward is finite
PCA decoded loss is differentiable
```

### Stage 1: Prosody Pilot Cache

```powershell
.\0325\scripts\cache_hdtf_lower_face_prosody_pilot.ps1
```

Pilot mode caches only the first 300 video frames, or 12 seconds, and therefore
600 audio-rate frames. Use `--max-video-frames 0` only for the later full data
build.

Pass conditions:

```text
ten cache files exist
all arrays have at least 600 frames
all values are finite
voiced fraction is between 0 and 1
cache metadata records four feature names
```

### Stage 2: CUDA Plumbing Smoke

```powershell
.\0325\scripts\train_lower_face_audio_motion_smoke.ps1
```

This runs five train batches and three validation batches using a `0.66M`
parameter model. It tests CUDA, AMP, ranking, checkpoint writing, and resume
contracts. It is not expected to pass research-quality gates.

Observed smoke result:

```text
checkpoint written:                yes
finite train/validation metrics:   yes
aggregate audio advantage:         -0.0032
regional pixel RMSE:                2.72 px
zero-motion regional RMSE:          2.33 px
PCA variance ratio:                 0.486
```

The negative audio advantage and failure to beat neutral motion are expected
after five batches and demonstrate that evaluation does not automatically pass
an untrained model.

### Stage 3: Single-Identity Overfit Test

```powershell
.\0325\scripts\train_lower_face_audio_motion_overfit.ps1 -Epochs 30
```

Then evaluate the same identity:

```powershell
python 0325\scripts\evaluate_lower_face_audio_motion.py `
  --checkpoint 0325\runs\lower_face_audio_motion_v1_overfit\checkpoint_best.pth `
  --clips AdamKinzinger0_0 `
  --out 0325\runs\lower_face_audio_motion_v1_overfit\evaluation.json
```

Overfit pass conditions:

```text
training loss falls by at least 50 percent
audio advantage becomes positive
regional RMSE beats zero motion
PCA variance ratio exceeds 0.8
```

Failure here means the model, normalization, alignment, or losses are broken.
Do not increase dataset size until it passes.

### Stage 4: Ten-Clip Identity-Disjoint Pilot

```powershell
.\0325\scripts\train_lower_face_audio_motion_pilot.ps1 `
  -Epochs 10 `
  -BatchSize 16 `
  -NumWorkers 2
```

Evaluate:

```powershell
python 0325\scripts\evaluate_lower_face_audio_motion.py `
  --checkpoint 0325\runs\lower_face_audio_motion_v1_pilot\checkpoint_best.pth `
  --out 0325\runs\lower_face_audio_motion_v1_pilot\evaluation.json
```

This is still a small-data pipeline test: five training and five validation
identities. It may overfit and is not a final research result.

### Stage 5: Meaningful 50-Identity Pilot

After Stages 0-4 pass:

1. Select one clip from each of 50 training identities.
2. Build lower-face contracts and prosody caches for those clips.
3. Refit PCA using only those training identities.
4. Train the temporal model from scratch.
5. Evaluate on the existing identity-disjoint validation split.

No renderer work starts before this stage passes the research gates.

## Strict Evaluator

The evaluator reports:

```text
correct vs two-second-shifted audio advantage
predicted/GT PCA variance ratio
decoded jaw pixel RMSE
decoded flesh pixel RMSE
combined regional pixel RMSE
zero-motion baseline
new model geometry81 -> regional ridge baseline
frozen existing audio geometry81 -> bounded regional ridge baseline
```

The bounded ridge prevents near-zero-variance geometry coordinates from
amplifying small audio-regressor errors into meaningless 50+ pixel outputs.

## Research Gates

A meaningful checkpoint must satisfy all of the following:

```text
positive shifted-audio advantage
regional RMSE below zero motion
regional RMSE below frozen audio-geometry81 ridge
PCA motion variance ratio >= 0.50
jaw and flesh errors both improve, not only their average
no NaN/Inf metrics
```

For a stronger final claim, require the first three improvements on at least
80 percent of validation identities rather than aggregate values only.

## One-Command Preflight

```powershell
.\0325\scripts\test_lower_face_audio_motion_preflight.ps1
```

This runs unit tests, verifies/caches pilot prosody, trains the five-batch smoke
model, and evaluates it. Research gates are reported but deliberately not
enforced for the smoke checkpoint.
