# ROI Generator V4: Semantic Raw ROI

## 목적

V4는 Face AI Blender나 후처리 mask로 분홍색 artifact를 가리는 모델이 아니다.
raw ROI generator 자체를 재학습해 입 바깥 피부에 lip chroma가 생성되는 원인을 줄인다.

## 발견한 기존 구조 문제

기존 rasterizer는 geometry81의 `0:20`을 outer lip, `20:40`을 inner lip으로
간주했다. 실제 geometry topology는 연속 구간이 아니며 outer contour 순서는 다음과
같다.

```text
[0, 4, 5, 6, 20, 7, 17, 15, 19, 12,
 3, 30, 37, 33, 35, 25, 38, 24, 23, 22]
```

따라서 기존 outer/inner heatmap은 입술 안팎이 아니라 잘못된 vertex 묶음을
표현했다. V4만 올바른 topology를 사용하고 V1/V2/V3의 기본 동작은 유지한다.

## V4 구조

```text
reference rectangular ROI
geometry81 + pose6
  -> topology-correct outer/inner heatmaps
  -> V3 RGB candidate renderer (전체 재학습)

ordered outer-lip vertices
  -> differentiable soft polygon core

reference RGB + candidate RGB + geometry condition
  -> learned replacement alpha
  -> differentiable closing + smoothing
  -> generated core union learned reference-mouth expansion

raw ROI = reference * (1 - alpha) + candidate * alpha
```

rectangle ROI 입출력 형식은 유지한다. 다만 새 입 RGB가 피부 전체를 자유롭게
칠하는 대신, 학습된 연속 mouth replacement field 안에서만 raw ROI에 기여한다.

## Supervision

- target/reference geometry의 올바른 outer contour union으로 alpha를 감독한다.
- alpha BCE, Dice, outside leakage loss를 사용한다.
- 최종 raw ROI와 RGB candidate를 모두 target으로 학습한다.
- 입 바깥 skin reconstruction과 positive red spill을 모두 측정한다.
- `R-G`, `B-G` opponent chroma matching으로 단순 desaturation 회피를 막는다.
- lip 외곽 perioral ring을 별도 가중해 입꼬리의 분홍색 pixel을 직접 줄인다.
- best checkpoint는 PSNR뿐 아니라 alpha IoU, skin, candidate chroma와 ring 오차를
  포함한 `semantic_score`로 선택한다.

## 학습

PowerShell에서 repository root로 이동한 뒤 실행한다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
powershell -ExecutionPolicy Bypass -File 0325\scripts\train_roi_generator_v4_semantic.ps1
```

기본값은 batch 8, 24 epochs이며 V3.1 best checkpoint에서 초기화한다. V3
checkpoint를 그대로 사용하는 것이 아니라 topology-correct condition에 맞춰 RGB
renderer 전체와 semantic alpha head를 함께 fine-tune한다.

학습 결과는 다음 경로에 저장된다.

```text
0325/runs/pose_aware_roi_generator_v4_semantic_raw/
  checkpoint_best.pth
  checkpoint_epoch_*.pth
  history.json
  previews/epoch_*.jpg
```

preview 열 순서는 다음과 같다.

```text
reference | RGB candidate | GT mouth union | learned alpha | V4 raw ROI | target
```

## 추론

```powershell
$env:PYTHONPATH = "$PWD\0325\src"
python -m pose_aware_roi_generator.infer_v4 `
  --checkpoint 0325\runs\pose_aware_roi_generator_v4_semantic_raw\checkpoint_best.pth `
  --reference-sequence-root <ROI_ROOT> `
  --reference-video-id <VIDEO_ID> `
  --geometry-sequence <GEOMETRY81_NPY> `
  --pose-sequence <POSE6_NPY> `
  --out-dir <OUTPUT_DIR> `
  --fps 29.97 `
  --batch-size 32 `
  --save-diagnostics
```

`--save-diagnostics`는 최종 raw ROI 외에도 RGB candidate와 learned alpha 영상을
저장한다. 이후 Blender/GFPGAN을 연결하기 전에 raw ROI artifact가 실제로 줄었는지
직접 검사할 수 있다.

## Legacy 보존

- 기존 `model.py`, `model_v3.py`, `infer_v3.py` checkpoint 입출력은 유지된다.
- `GeometryRasterizer(use_mouth_topology=False)`가 기본값이므로 legacy 결과는 바뀌지
  않는다.
- V4는 별도 `model_v4.py`, `train_v4.py`, `infer_v4.py`로 실행한다.
