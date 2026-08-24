# LatentSync Stable SyncNet Loss 통합

## 목적

기존 V5 DINet-style ROI generator는 각 프레임의 RGB 복원 오차를 주로 최소화한다. 이 loss만으로는 생성 입이 `geometry81 + pose6`와 시각적으로 비슷해 보여도, 해당 시점의 음성과 실제로 동기화됐는지를 직접 감독하지 못한다.

새 경로는 ByteDance LatentSync가 공개한 `stable_syncnet.pt`를 frozen audio-visual critic으로 사용한다.

```text
29.97fps 원본 데이터
  -> 시간축 기준 25fps 16프레임 선택
  -> V5 ROI generator를 16프레임에 적용
  -> 각 generated ROI를 원본 256x256 face crop의 실제 lip_rois bbox에 불투명 삽입
  -> full-face clip의 하반부를 Stable SyncNet visual encoder에 입력

동일 시작 시점의 원음
  -> 16kHz mono
  -> LatentSync 규격 80-bin mel [1, 80, 52]
  -> Stable SyncNet audio encoder

visual embedding + audio embedding
  -> 1 - cosine similarity
  -> V5 generator에만 역전파
```

Stable SyncNet 파라미터는 전부 freeze한다. 생성 ROI에서 full-face 합성 및 visual encoder까지의 연산 그래프만 유지하므로 sync loss gradient는 V5 generator로 전달된다.

## 중요한 정렬 규칙

공개 checkpoint는 25fps 연속 16프레임용이다. 현재 데이터는 약 29.97fps이므로 frame 수를 단순히 16장 연속 선택하지 않고 다음 시간 대응을 사용한다.

```text
source_frame_offset[i] = round(i * 29.97 / 25.0), i=0..15
mel_start = floor(80 * source_start_frame / 29.97)
mel_window = 52
```

예를 들어 source frame 0에서 시작하면 시각 입력 frame ID는 다음과 같다.

```text
0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18
```

ROI, geometry81, pose6, full-face metadata 중 하나라도 빠진 window는 학습 목록에서 제외한다. `linspace`로 누락 frame을 메우지 않는다.

## 구현 파일

- clip dataset 및 mel: `0325/src/pose_aware_roi_generator/dataset.py`
- frozen critic 및 differentiable ROI composite: `0325/src/pose_aware_roi_generator/stable_syncnet_loss.py`
- V5 loss 통합: `0325/src/pose_aware_roi_generator/train_v5_dinet.py`
- offset calibration: `0325/scripts/evaluate_stable_syncnet_alignment.py`
- fine-tuning launcher: `0325/scripts/train_roi_generator_v5_dinet_stable_syncnet.ps1`

공식 구현은 `0325/vendor/LatentSync`에 두며, checkpoint는 Git에 넣지 않고 `0325/checkpoints/latentsync/stable_syncnet.pt`에서 읽는다.

## 설치와 checkpoint

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
python -m pip install -r 0325\requirements-stable-syncnet.txt
python 0325\scripts\download_latentsync_syncnet.py
```

checkpoint 크기는 약 1.61GB이다.

## 먼저 실행할 calibration

공개 Stable SyncNet은 실제 사람 얼굴 중심 데이터로 학습됐으므로 애니메이션에 사용하기 전에 반드시 offset curve를 확인한다.

```powershell
python 0325\scripts\evaluate_stable_syncnet_alignment.py `
  --video-id P1_1 `
  --max-clips 12
```

현재 로컬 P1_1 8개 clip 측정 결과:

| 항목 | 값 |
|---|---:|
| best offset | 0 source frame |
| zero-offset mean cosine | 0.3430 |
| best nonzero mean cosine | 0.2584 |
| zero vs best-nonzero margin | +0.0846 |

최고점이 0 frame이고 margin도 양수이므로 P1_1에서는 시간 정렬 critic으로 작동한다. 결과 원본은 `0325/runs/stable_syncnet_calibration/P1_1_offset_curve.json`과 `.csv`에 저장된다.

## Fine-tuning

기존 epoch 37 best checkpoint에서 낮은 learning rate로 새 run을 시작한다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

.\0325\scripts\train_roi_generator_v5_dinet_stable_syncnet.ps1 `
  -InitCheckpoint 0325\runs\pose_aware_roi_generator_v5_dinet\checkpoint_best.pth `
  -OutDir 0325\runs\pose_aware_roi_generator_v5_dinet_stable_syncnet `
  -Epochs 15 `
  -BatchSize 1 `
  -GradientAccumulationSteps 4 `
  -SyncWeight 0.05
```

RTX 3060 Ti 8GB 기본값은 clip batch 1, FP16, Stable SyncNet gradient checkpointing이다. 한 sample이 ROI 16프레임을 포함하므로 frame 기준 실제 generator batch는 16이다.

`--lambda-sync 0`이면 기존 독립 프레임 DataLoader와 loss 경로가 그대로 사용된다. 중단된 Stable SyncNet run은 `-ResumeCheckpoint`를 사용하고, 기존 V5를 새 optimizer로 fine-tune할 때만 `-InitCheckpoint`를 사용한다.

## Loss

```text
L_total =
    L_recon
  + 2.0 L_hole
  + 0.5 L_edge
  + 0.8 L_laplacian
  + 0.8 L_high_frequency
  + 0.03 L_perceptual
  + 2.0 L_outside
  + 0.25 L_alpha_sparse
  + 0.10 L_confidence_sparse
  + 0.02 L_deformation
  + lambda_sync * ramp(epoch) * (1 - cosine(v, a))
```

기본 `lambda_sync`는 0.05이고 3 epoch 동안 ramp한다. SyncNet loss가 픽셀 디테일을 대신하지 않으며, 기존 reconstruction/high-frequency loss와 함께 사용한다.

## 해석상 한계

- Stable SyncNet은 `geometry81`을 직접 보지 않는다. 음성과 생성 영상의 동기화만 감독한다.
- 애니메이션 도메인에서 절대 similarity가 사람 얼굴보다 낮을 수 있으므로 절대값보다 0-offset peak와 offset margin을 먼저 본다.
- 원본 face crop의 입 bbox에 생성 ROI를 넣은 뒤 평가한다. 입 ROI만 256px로 확대한 입력은 공개 checkpoint의 학습 분포와 맞지 않아서 사용하지 않는다.
- sync score가 오르면서 PSNR, 입술 모양 추종, 치아 디테일이 나빠질 수 있다. checkpoint 선택 시 sync similarity 하나만 사용하지 않고 기존 visual metric과 side-by-side 영상을 함께 본다.
