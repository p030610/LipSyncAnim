# Geometry-conditioned DINet-style Raw ROI Generator

## 목적

V1~V4 raw generator는 reference ROI와 geometry condition으로 사각 ROI 전체 RGB를 직접 생성한다. 이 방식은 입술 모양뿐 아니라 주변 피부도 다시 그리기 때문에 입꼬리 위쪽에 pink chroma artifact가 생길 수 있다.

V5는 DINet의 deformation-inpainting 원리를 현재 데이터 계약에 맞게 적용한다.

```text
현재 원본 프레임의 source ROI
  -> 고정 사각 mouth hole
  -> source context feature

reference ROI
  -> reference appearance feature
  -> geometry81 + pose6 conditioned AdaAT deformation

source context feature + deformed reference feature
  -> learned feature confidence fusion
  -> mouth inpainting decoder
  -> rectangular core + outer feather composite
  -> raw generated ROI
```

raw landmark 또는 canonical outer-lip contour는 hole, alpha target, 합성 경계를 만드는 데 사용하지 않는다. `geometry81 + pose6`는 reference feature의 변형을 제어하는 motion condition으로만 사용한다.

## DINet에서 유지한 원리

- reference appearance를 RGB로 처음부터 다시 그리지 않고 feature deformation으로 재사용한다.
- 현재 프레임의 source context feature와 deformed reference feature를 decoder에서 결합한다.
- source에 없는 새로운 구강/치아 픽셀은 inpainting decoder가 생성한다.
- channel-wise affine deformation을 사용해 unconstrained dense flow보다 변형 자유도를 제한한다.

## 현재 프로젝트에 맞춘 변경

| DINet 원본 | V5 구현 |
|---|---|
| DeepSpeech audio feature | geometry81 + pose6 |
| 5개 reference face | 1개 reference mouth ROI |
| face crop의 mouth rectangle | tight mouth ROI 내부의 비율 기반 rectangle |
| SyncBatchNorm | GroupNorm |
| 기존 AdaAT 3D grid trick | PyTorch channel-wise `affine_grid/grid_sample` |
| 전체 face decoder | ROI synthesis + source-preserving feather composite |

## 입력 계약

- `source_roi`: 출력 시점과 동일한 원본 프레임의 mouth ROI
- `reference_roi`: 동일 인물의 appearance reference ROI
- `geometry81`: target canonical mouth geometry 80D + teeth score 1D
- `pose6`: target pose의 sin/cos representation

학습에서는 target ROI를 복사한 뒤 중앙 사각 hole을 만들어 `source_roi`로 사용한다. 따라서 모델은 hole 밖에서 target pixel을 직접 볼 수 있지만 hole 내부의 원래 입은 볼 수 없다.

## 주요 파일

- 모델: `0325/src/pose_aware_roi_generator/model_v5_dinet.py`
- 학습: `0325/src/pose_aware_roi_generator/train_v5_dinet.py`
- 추론: `0325/src/pose_aware_roi_generator/infer_v5_dinet.py`
- PowerShell launcher: `0325/scripts/train_roi_generator_v5_dinet.ps1`
- 테스트: `0325/tests/test_pose_aware_roi_generator_v5_dinet.py`

## 학습

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_roi_generator_v5_dinet.ps1 `
  -OutDir "0325\runs\pose_aware_roi_generator_v5_dinet" `
  -Epochs 40 `
  -BatchSize 8
```

중단된 checkpoint에서 재개:

```powershell
.\0325\scripts\train_roi_generator_v5_dinet.ps1 `
  -OutDir "0325\runs\pose_aware_roi_generator_v5_dinet" `
  -Epochs 40 `
  -BatchSize 8 `
  -ResumeCheckpoint "0325\runs\pose_aware_roi_generator_v5_dinet\checkpoint_last.pth"
```

## 추론

현재 프레임별 source ROI가 있는 일반적인 경우:

```powershell
$env:PYTHONPATH = "$PWD\0325\src"

python -m pose_aware_roi_generator.infer_v5_dinet `
  --checkpoint 0325\runs\pose_aware_roi_generator_v5_dinet\checkpoint_best.pth `
  --source-sequence-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --source-video-id P1_1 `
  --reference-roi C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image\P1_roi\P1_1_f0.jpg `
  --geometry-sequence PATH_TO_GEOMETRY81.npy `
  --pose-sequence PATH_TO_POSE6.npy `
  --wav-path PATH_TO_AUDIO.wav `
  --out-dir 0325\runs\p1_1_v5_dinet `
  --fps 25 `
  --save-diagnostics
```

정지 영상처럼 source가 한 장이면 `--source-sequence-root/--source-video-id` 대신 `--source-roi PATH`를 사용한다.

## 검증 상태

- model forward/backward 검증 완료
- rectangle mask가 geometry와 독립적인지 검증 완료
- feather support 밖의 최종 pixel이 source와 정확히 동일한지 검증 완료
- RTX 3060 Ti 8GB에서 `192x192`, `base_channels=48`, `batch=8`, FP16 training smoke test 완료

Smoke test는 실행 가능성과 메모리 경로만 검증한다. visual quality 판단에는 full training 후 V4와 동일한 clip/reference/geometry를 사용한 ablation이 필요하다.
