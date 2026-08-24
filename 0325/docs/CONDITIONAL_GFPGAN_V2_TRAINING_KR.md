# Conditional GFPGAN V2 Training

## 변경된 계약

V1 파일과 checkpoint는 그대로 유지한다. V2는 다음 파일로 분리되어 있다.

- 모델: `0325/src/conditional_gfpgan/model_v2.py`
- corruption dataset: `0325/src/conditional_gfpgan/dataset_v2.py`
- trainer: `0325/src/conditional_gfpgan/train_v2.py`
- launcher: `0325/scripts/train_conditional_gfpgan_v2.ps1`
- causal audit: `0325/src/conditional_gfpgan/audit_conditions.py`

V2 출력은 다음과 같다.

```text
candidate = raw_face + condition-aware detail residual
alpha = opaque projected mouth core + learned outer ring
enhanced = raw_face * (1-alpha) + candidate * alpha
```

GFPGAN RGB는 최종 얼굴을 직접 덮지 않는다. GFPGAN decoder feature와 prior RGB가 detail head의 복원 prior로 사용된다.

## 16-frame Stable SyncNet supervision

HDTF compact array에서 25fps 연속 16-frame clip을 직접 읽는다. 별도 sync cache 생성은 필요 없다.

```text
target face clip
→ mouth patch를 4 frame shift한 wrong-mouth raw clip
→ geometry81 / projection63 / wav2vec로 16회 GFPGAN V2
→ enhanced 16-frame clip
→ frozen LatentSync Stable SyncNet visual encoder
```

세 가지 감독을 동시에 적용한다.

```text
L_sync = 1 - cosine(enhanced(correct input), correct mel)

L_sync_rank = ReLU(
    margin
  + cosine(enhanced(correct input), shifted mel)
  - cosine(enhanced(correct input), correct mel)
)

L_sync_input_rank = ReLU(
    margin
  + cosine(enhanced(shifted audio input), correct mel)
  - cosine(enhanced(correct audio input), correct mel)
)
```

`L_sync_input_rank`가 중요하다. 같은 raw와 geometry에서 wav2vec input만 4 frame 이동한 두 번째 영상을 만들기 때문에, 모델이 geometry만 사용하고 audio vector를 무시하면 margin loss가 남는다.

12GB VRAM을 위해 16개 GFPGAN forward는 activation checkpointing으로 실행한다. 일반 frame batch 사이에 `SyncEvery` 간격으로 clip step을 삽입하고, 비용이 큰 shifted-audio-input counterfactual은 `SyncCounterfactualEvery` clip마다 실행한다.

## 1. Pilot dataset 생성

현재 full pilot cache는 아직 없다. 먼저 V8 raw ROI를 10,000/1,000장 생성한다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

.\0325\scripts\build_conditional_gfpgan_pilot.ps1 `
  -OutDir "0325\runs\conditional_gfpgan_dataset_v2_pilot10k" `
  -TrainSamples 10000 `
  -ValSamples 1000 `
  -BatchSize 8 `
  -Overwrite
```

이 cache에는 원본 V8 raw ROI만 저장된다. Blur, downsample, erase, same-identity wrong-mouth swap은 `dataset_v2.py`가 학습 중 동적으로 만든다.

## 2. Stage A: condition adapter 학습

12GB VRAM 안전 설정이다. Effective batch는 `1 x 8 = 8`이다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

.\0325\scripts\train_conditional_gfpgan_v2.ps1 `
  -DatasetDir "0325\runs\conditional_gfpgan_dataset_v2_pilot10k" `
  -OutDir "0325\runs\conditional_gfpgan_v2_stage_a" `
  -Stage adapters `
  -Epochs 5 `
  -BatchSize 1 `
  -GradientAccumulationSteps 8 `
  -NumWorkers 0 `
  -LearningRate 0.0001 `
  -RankEvery 2 `
  -SyncWeight 0.10 `
  -SyncRankWeight 0.10 `
  -SyncInputRankWeight 0.10 `
  -SyncReconstructionWeight 1.0 `
  -SyncEvery 8 `
  -SyncCounterfactualEvery 4 `
  -SyncTrainClips 2000 `
  -SyncValClips 8
```

Stage A는 GFPGAN backbone을 고정하고 geometry/audio/teeth path, spatial adapter, detail head, boundary-alpha head만 학습한다.

## 3. Stage A 중단 재개

동일 stage와 동일 output directory에서 optimizer까지 이어갈 때 사용한다. 예를 들어 epoch 5 이후 총 epoch 10까지 연장한다.

```powershell
.\0325\scripts\train_conditional_gfpgan_v2.ps1 `
  -DatasetDir "0325\runs\conditional_gfpgan_dataset_v2_pilot10k" `
  -OutDir "0325\runs\conditional_gfpgan_v2_stage_a" `
  -Stage adapters `
  -Epochs 10 `
  -BatchSize 1 `
  -GradientAccumulationSteps 8 `
  -NumWorkers 0 `
  -LearningRate 0.0001 `
  -RankEvery 2 `
  -ResumeCheckpoint "0325\runs\conditional_gfpgan_v2_stage_a\checkpoint_last.pth"
```

## 4. Stage B: GFPGAN SFT decoder 미세조정

Stage를 바꿀 때는 optimizer를 이어받지 않고 `InitCheckpoint`로 model weight만 전달한다.

```powershell
.\0325\scripts\train_conditional_gfpgan_v2.ps1 `
  -DatasetDir "0325\runs\conditional_gfpgan_dataset_v2_pilot10k" `
  -OutDir "0325\runs\conditional_gfpgan_v2_stage_b_sft" `
  -Stage sft `
  -Epochs 5 `
  -BatchSize 1 `
  -GradientAccumulationSteps 8 `
  -NumWorkers 0 `
  -LearningRate 0.00002 `
  -RankEvery 2 `
  -InitCheckpoint "0325\runs\conditional_gfpgan_v2_stage_a\checkpoint_best.pth"
```

## 5. Stage C: 고해상도 StyleGAN block 선택적 미세조정

Stage B 결과에서 입술/치아 texture가 여전히 흐릴 때만 진행한다.

```powershell
.\0325\scripts\train_conditional_gfpgan_v2.ps1 `
  -DatasetDir "0325\runs\conditional_gfpgan_dataset_v2_pilot10k" `
  -OutDir "0325\runs\conditional_gfpgan_v2_stage_c_high" `
  -Stage decoder_high `
  -Epochs 3 `
  -BatchSize 1 `
  -GradientAccumulationSteps 8 `
  -NumWorkers 0 `
  -LearningRate 0.000005 `
  -RankEvery 2 `
  -InitCheckpoint "0325\runs\conditional_gfpgan_v2_stage_b_sft\checkpoint_best.pth"
```

## 6. Condition causal audit

각 stage가 끝날 때 반드시 실행한다.

```powershell
$env:PYTHONPATH = "$PWD\0325\src;$PWD\0325\vendor\videoretalking\GFPGAN"

python -u -m conditional_gfpgan.audit_conditions `
  --checkpoint "0325\runs\conditional_gfpgan_v2_stage_a\checkpoint_best.pth" `
  --manifest "0325\runs\conditional_gfpgan_dataset_v2_pilot10k\manifest_val.jsonl" `
  --probe-checkpoint "0325\runs\hdtf_geometry_image_probe_frontal2d_v2\checkpoint_best.pth" `
  --out-dir "0325\runs\conditional_gfpgan_v2_stage_a_audit" `
  --max-samples 64
```

초기 pilot 통과 기준:

```text
geometry opening response ratio > 0.10
geometry correct direction       > 0.75
teeth 0->1 probe delta           > 0.05
teeth correct direction          > 0.75
correct audio advantage          > 0
outside-mouth leakage            < 1e-3
```

## VRAM 조정

- OOM: `BatchSize 1`, `GradientAccumulationSteps 8~16`, `RankEvery 4`
- 여유 있음: `BatchSize 2`, `GradientAccumulationSteps 4`
- `RankEvery 1`은 모든 batch에 negative forward를 추가해 조건 학습은 강하지만 시간이 늘어난다.
- `SyncEvery 8`은 일반 frame batch 8개마다 16-frame SyncNet update를 한 번 수행한다.
- `SyncCounterfactualEvery 4`는 sync update 네 번마다 shifted-audio-input clip까지 생성한다.
- audio input effect가 계속 0이면 `SyncCounterfactualEvery 2`, 이후 `1`로 강화한다.
- Windows page-file error 1455가 다시 나오면 `NumWorkers 0`을 유지한다.

## Smoke 검증

GFPGANv1.3 strict load, CUDA forward, AMP backward, negative-condition forward, frozen probe loss, checkpoint save/load를 통과했다.

```text
Stage-A trainable parameters: 1,843,982
smoke val PSNR: 38.018 dB
audio encoder parameter delta L2: 0.10258
geometry/audio MLP delta L2: 0.05044
spatial adapter delta L2: 0.03137
teeth path delta L2: 0.00129
16-frame sync CUDA train step: about 7.4 seconds
smoke correct-mel similarity: 0.1183
smoke shifted-mel similarity: 0.0067
smoke sync advantage: +0.1117
```

Smoke는 두 training sample뿐이므로 condition-following 성능을 의미하지 않는다. 10k pilot의 causal audit 결과로 구조의 성공 여부를 판정한다.
