# Lower-Face Audio Motion V1.1: 50-Identity Pilot

## Split

The deterministic split is stored in:

```text
0325/runs/lower_face_50_identity/split.json
```

Training uses one 300-frame clip from each of 50 unique identities:

```text
RD:  17
WDA: 17
WRA: 16
```

The five original validation identities remain held out, preserving direct
comparison with the ten-clip experiment. There is no identity overlap.

## Isolated Assets

```text
staged source video:
  C:/LipSyncAnim_HDTF_50_Cache/clips_cfr25

lower-face contracts and motion states:
  C:/LipSyncAnim_HDTF_ProbeData/processed/lower_face_v11_50

prosody:
  C:/LipSyncAnim_HDTF_ProbeData/processed/prosody50_v11_50

train-only PCA/ridge:
  0325/runs/lower_face_motion_probe_v11_50
```

The original ten-clip data and checkpoints were not modified.

## Data QA

```text
training frames:                15,000
validation frames:               1,500
projection and crop gates:      passed
finite 120D state gates:        passed
prosody coverage:               passed
PCA32 explained variance:       99.834 percent
PCA beats zero on all val clips: passed
PCA beats geometry on all clips: passed
```

Full report:

```text
0325/runs/lower_face_50_identity/data_qa.json
```

## Training

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

.\0325\scripts\train_lower_face_audio_motion_v11_50.ps1 `
  -Epochs 10 `
  -BatchSize 64 `
  -NumWorkers 0
```

The dataset caches the selected wav2vec, prosody, and state slices in RAM once.
This avoids reopening files for every overlapping sequence. The full run takes
approximately one minute on the current CUDA device.

## Result

Validation loss is lowest at epoch 1. Later epochs reduce training loss while
increasing validation loss, so `checkpoint_best.pth` correctly contains epoch
1.

```text
                                  5-train V1.1   50-train V1.1
audio advantage:                       +0.106          +0.207
regional error:                         2.371 px        2.255 px
zero-motion error:                      2.332 px        2.332 px
motion variance ratio:                  28.7%           27.0%
aggregate beats zero:                  no              yes
strict identity pass rate:              0/5             0/5
```

The additional identities improve audio dependence and average positional
accuracy, but the model remains conservative. It predicts too little motion,
and validation identities still show different jaw/flesh behavior.

## Evaluation

```powershell
.\0325\scripts\evaluate_lower_face_audio_motion_v11_50.ps1
```

Result:

```text
0325/runs/lower_face_audio_motion_v11_50/evaluation_best.json
```

## Next Controlled Experiment

Do not continue the same checkpoint beyond epoch 10. The next experiment should
separate two causes of conservative motion:

1. Train a residual-only ablation without identity FiLM conditioning.
2. Increase variance supervision while keeping the same split and PCA.
3. Compare both against this epoch-1 checkpoint with identical gates.

If neither recovers at least 50 percent motion variance while retaining the
error improvement, increase unique temporal coverage per identity beyond the
current first 12 seconds.
