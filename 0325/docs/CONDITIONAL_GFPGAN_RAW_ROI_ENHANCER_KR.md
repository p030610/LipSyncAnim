# Conditional GFPGAN Raw ROI Enhancer

## 목적

V8 raw mouth ROI의 입 모양은 유지하면서 입술, 치아, 구강의 고주파 디테일과 주변 피부 색 경계를 복원한다. GFPGAN이 새로운 lip motion을 만들게 하지 않고, `geometry81 + projection63 + teeth + wav2vec layer-6`를 조건으로 사용하는 복원기로 제한한다.

## 입력과 출력

```text
GT/source 512 face에 V8 raw ROI를 alpha composite
  + frontalized geometry81
  + projection63
  + pose6
  + wav2vec layer-6 temporal window
      -> conditional GFPGAN
      -> mouth RGB residual + learned alpha
      -> enhanced 512 face
```

`projection63`으로 geometry를 192 ROI 좌표에 복원하고, `lip_rois.npy`의 native box를 이용해 512 face condition map에 배치한다. canonical geometry를 face 좌표에 직접 그리지 않는다.

## 모델

- GFPGANv1.3 512 clean backbone과 StyleGAN2 prior를 초기값으로 사용한다.
- geometry raster는 zero-initialized spatial adapter로 각 U-Net up block에 주입한다.
- wav2vec temporal embedding과 geometry81은 near-identity FiLM으로 각 해상도를 조절한다.
- 최종 출력은 full-face replacement가 아니라 mouth support 안의 residual/alpha composite다.
- StyleGAN noise는 고정하여 프레임별 texture flicker를 막는다.

## Pilot pair 구축

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\build_conditional_gfpgan_pilot.ps1 `
  -TrainSamples 2000 `
  -ValSamples 200 `
  -BatchSize 8
```

HDTF identity split을 그대로 사용하고, mouth opening quartile과 teeth score 4개 구간을 교차한 bin에서 round-robin으로 추출한다. V8 checkpoint로 raw ROI와 replace alpha를 미리 생성한다.

## 단계별 학습

### Stage A: adapters

```powershell
.\0325\scripts\train_conditional_gfpgan.ps1 `
  -Stage adapters -Epochs 3 -BatchSize 1 `
  -GradientAccumulationSteps 4
```

GFPGAN backbone 전체를 고정하고 condition adapter와 residual/alpha head만 학습한다.

### Stage B: SFT fine-tuning

```powershell
.\0325\scripts\train_conditional_gfpgan.ps1 `
  -Stage sft -Epochs 10 -LearningRate 0.00002 `
  -InitCheckpoint "0325\runs\conditional_gfpgan_enhancer_v1\checkpoint_best.pth" `
  -OutDir "0325\runs\conditional_gfpgan_enhancer_v1_sft"
```

U-Net up blocks와 기존 SFT scale/shift만 추가로 연다. `InitCheckpoint`는 모델만 가져오고 optimizer는 새로 만든다.

### Stage C: 선택적 high-resolution decoder

Stage B에서 디테일이 부족할 때만 마지막 StyleGAN resolution을 낮은 LR로 연다.

```powershell
.\0325\scripts\train_conditional_gfpgan.ps1 `
  -Stage decoder_high -Epochs 13 -LearningRate 0.000002 `
  -InitCheckpoint "0325\runs\conditional_gfpgan_enhancer_v1_sft\checkpoint_best.pth" `
  -OutDir "0325\runs\conditional_gfpgan_enhancer_v1_decoder"
```

## Loss

- full-face Charbonnier
- mouth-support weighted Charbonnier
- mouth edge 및 Laplacian loss
- mouth 밖 raw identity 보존
- alpha sparsity
- frozen RGB geometry probe의 geometry80 및 teeth consistency

GAN과 SyncNet은 pilot에 포함하지 않는다. 기본 복원과 geometry 보존이 검증된 다음 별도 단계로 추가한다.

## Review inference

```powershell
$env:PYTHONPATH = "$PWD\0325\src;$PWD\0325\vendor\videoretalking\GFPGAN"
python -m conditional_gfpgan.infer `
  --checkpoint 0325\runs\conditional_gfpgan_enhancer_v1\checkpoint_best.pth `
  --manifest 0325\runs\conditional_gfpgan_dataset_v1\manifest_val.jsonl `
  --out-dir 0325\runs\conditional_gfpgan_enhancer_v1_review
```

출력 sheet 순서는 `raw face | vanilla GFPGAN prior | conditional enhanced | GT`다.
