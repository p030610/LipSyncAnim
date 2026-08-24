# Lower-Face V1.1: 50-Identity Controlled Ablation

## Purpose

The 50-identity baseline produced audio-dependent lower-face motion, but only
26.97% of the target PCA motion variance. This experiment isolates two possible
causes:

1. Identity FiLM may suppress motion on unseen identities.
2. The original variance loss weight (`0.05`) may be too weak.

All runs use the same 50 training identities, five held-out validation
identities, train-only PCA basis, sequence sampling, optimizer, and 10-epoch
budget. Only the stated ablation variable changes.

## Variants

| Variant | Identity FiLM | Variance weight | Parameters |
|---|---:|---:|---:|
| Baseline FiLM | enabled | 0.05 | 2,110,968 |
| Residual-only | disabled | 0.05 | 1,976,184 |
| Strong variance | enabled | 0.20 | 2,110,968 |

All three validation curves select epoch 1. Continuing the same runs beyond
epoch 1 reduces training loss but worsens identity-disjoint validation.

## Aggregate Results

Lower regional RMSE is better. Higher audio advantage and PCA variance ratio
are better.

| Variant | Regional RMSE | Audio advantage | PCA motion variance | Beats static baseline | Strict identity pass |
|---|---:|---:|---:|---:|---:|
| Baseline FiLM | **2.255 px** | +0.207 | 26.97% | yes | 0/5 |
| Residual-only | 2.296 px | +0.198 | 26.67% | yes | 0/5 |
| Strong variance | 2.296 px | **+0.221** | **35.64%** | yes | **1/5** |

The fixed zero-motion baseline is 2.332 px. The legacy audio-to-geometry ridge
baseline is 2.703 px.

## Per-Identity Results

Each cell reports `audio RMSE / zero-motion RMSE / PCA variance ratio`.

| Validation clip | Baseline FiLM | Residual-only | Strong variance |
|---|---:|---:|---:|
| AnnMarieBuerkle_0 | 1.573 / 2.016 / 43.1% | 1.637 / 2.016 / 39.7% | 1.645 / 2.016 / 57.8% |
| DanKildee1_0 | 1.982 / 2.169 / 22.9% | 1.979 / 2.169 / 22.9% | 2.009 / 2.169 / 30.9% |
| JohnKasich3_0 | 2.646 / 2.651 / 18.5% | 2.721 / 2.651 / 20.6% | 2.652 / 2.651 / 23.5% |
| MarkWarner_0 | 2.715 / 2.511 / 28.0% | 2.729 / 2.511 / 27.1% | 2.766 / 2.511 / 36.1% |
| MittRomney_0 | 2.359 / 2.312 / 22.3% | 2.415 / 2.312 / 23.0% | 2.410 / 2.312 / 30.0% |

## Interpretation

### Identity FiLM is not causing motion collapse

Removing identity conditioning does not restore motion variance. It slightly
reduces variance, worsens regional RMSE, and lowers audio advantage. The static
identity template plus identity FiLM therefore provides a small but measurable
benefit and should remain enabled.

### Generic variance pressure is insufficient

Increasing the variance weight from 0.05 to 0.20 raises predicted PCA motion
from 26.97% to 35.64%. This confirms that conservative motion is partly an
optimization effect. However, regional RMSE worsens by 0.041 px, three held-out
identities fail to beat zero motion, and only one identity reaches 50% motion
variance.

The current variance loss averages standard-deviation deficits over the full
normalized 120D state. It does not explicitly require correct temporal PCA
motion, phase, or correlation. The model can therefore satisfy more of this
loss by increasing motion in easy dimensions without predicting the correct
jaw and flesh trajectory.

## Decision

Keep identity FiLM. Do not use the strong-variance checkpoint as the new
default, and do not simply increase the same scalar further.

The next controlled model should replace the broad variance term with losses
on the dynamic PCA32 sequence:

1. PCA standard-deviation matching per sequence, not across unrelated batch
   samples.
2. Temporal correlation or velocity loss to preserve audio-aligned phase.
3. Region-aware jaw and flesh velocity supervision.
4. A validation score that requires both lower RMSE than zero motion and at
   least 50% target PCA variance on each held-out identity.

If this focused objective still fails, increase unique temporal coverage per
training identity beyond the current 300-frame excerpt before increasing model
capacity.

## Reproduction

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

.\0325\scripts\train_lower_face_audio_motion_v11_50_ablation.ps1 `
  -Variant residual_only

.\0325\scripts\train_lower_face_audio_motion_v11_50_ablation.ps1 `
  -Variant strong_variance

.\0325\scripts\evaluate_lower_face_audio_motion_v11_50.ps1 `
  -Checkpoint 0325\runs\lower_face_audio_motion_v11_50_strong_variance\checkpoint_best.pth `
  -Out 0325\runs\lower_face_audio_motion_v11_50_strong_variance\evaluation_best.json
```

Evaluation artifacts:

```text
0325/runs/lower_face_audio_motion_v11_50/evaluation_best.json
0325/runs/lower_face_audio_motion_v11_50_residual_only/evaluation_best.json
0325/runs/lower_face_audio_motion_v11_50_strong_variance/evaluation_best.json
```
