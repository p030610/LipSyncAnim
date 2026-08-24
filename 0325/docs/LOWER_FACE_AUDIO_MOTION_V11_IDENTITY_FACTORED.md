# Lower-Face Audio Motion V1.1: Identity-Factored Motion

## Motivation

V1 predicted an absolute 120D state from audio alone. The five-identity pilot
showed that this asks audio to recover unseen anatomy as well as articulation.
V1.1 separates the two quantities and preserves the V1 code and checkpoints.

## Contract

For each source clip, low-mouth-opening frames already selected by lower-face
preprocessing define a robust template:

```text
identity_template120 = median(state120[neutral_frames])
dynamic120[t] = state120[t] - identity_template120
```

The checkpoint stores independent train-only normalization statistics for the
identity template and dynamic residual. Unseen identity conditioning is clipped
to five training standard deviations to prevent unstable extrapolation.

## Model

```text
wav2vec layer-6 768D + prosody 4D
                  -> audio projection

source identity_template120
                  -> identity encoder -> FiLM scale/bias

conditioned temporal features
                  -> dilated residual convolutions
                  -> Transformer encoder
                  -> dynamic geometry81
                  -> dynamic anchor3
                  -> dynamic chin3
                  -> dynamic jaw1
                  -> dynamic PCA32

predicted dynamic120 + source identity_template120
                  -> reconstructed absolute state120
```

The default pilot model has `2,110,968` parameters. V1 remains available and
unchanged.

## Physical Consistency

The regional PCA excludes lip landmarks, so a direct lip-to-PCA landmark loss
would be invalid. V1.1 enforces only shared physical quantities:

```text
PCA-decoded chin displacement == explicit chin3 prediction
geometry-derived mouth-opening curve ~= explicit jaw-opening curve
```

The second constraint compares centered, scale-normalized temporal curves. It
therefore enforces timing and direction without equating incompatible units.

## Verification

Preflight:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\test_lower_face_audio_motion_v11_preflight.ps1
```

Observed checks:

```text
unit/contract tests:             5 passed
CUDA smoke:                      passed
checkpoint/evaluator roundtrip:  passed
```

Single-identity overfit:

```text
audio advantage:       +1.790
motion variance:        96.5 percent
regional error:          0.299 px
zero-motion error:       1.889 px
all aggregate gates:    passed
```

Five-train/five-unseen pilot, best epoch 1:

```text
                         V1       V1.1
regional error:          2.529     2.371 px
zero-motion error:       2.332     2.332 px
audio advantage:        +0.107    +0.106
motion variance:        44.2%     28.7%
identities beating zero: 1/5       2/5
```

V1.1 reduces error but the ten-clip experiment remains too small and predicts
conservative motion. It is not a research pass.

## Commands

Overfit:

```powershell
.\0325\scripts\train_lower_face_audio_motion_v11_overfit.ps1 -Epochs 30
```

Identity-disjoint pilot:

```powershell
.\0325\scripts\train_lower_face_audio_motion_v11_pilot.ps1 `
  -Epochs 10 `
  -BatchSize 16 `
  -NumWorkers 2
```

Evaluate either V1 or V1.1 automatically:

```powershell
python 0325\scripts\evaluate_lower_face_audio_motion.py `
  --checkpoint 0325\runs\lower_face_audio_motion_v11_pilot\checkpoint_best.pth `
  --out 0325\runs\lower_face_audio_motion_v11_pilot\evaluation_best.json
```

## Next Data Gate

Do not add epochs to the ten-clip run. Build a pilot with at least 50 training
identities and refit all train-only statistics and the regional motion PCA on
that split. The next checkpoint must:

```text
have positive shifted-audio advantage
beat zero motion for jaw and flesh separately
retain at least 50 percent of GT motion variance
pass all criteria on at least 80 percent of unseen identities
```
