# ROI Generator V6: Spatial Geometry Conditioning

## 목적

V5에서는 `geometry81 + pose6`를 MLP로 압축한 전역 motion vector만 DINet deformation에 전달했다. 따라서 geometry가 출력에 영향을 주기는 하지만, predicted lip contour와 raw ROI의 입 경계가 같은 위치에 있어야 한다는 공간 제약은 약했다.

V6는 V5의 전역 deformation 경로를 유지하면서 geometry를 ROI 좌표계의 raster map으로 변환해 feature map에 직접 주입한다.

## 구조

```text
geometry81 + pose6
    ├─ global MLP condition ──────────────> channel-wise DINet deformation
    └─ pose-adapted rasterization
          ├─ outer-lip heatmap
          ├─ inner-lip heatmap
          ├─ all-landmark heatmap
          ├─ mouth bounding support
          ├─ ordered outer-lip topology mask
          ├─ teeth-score map
          └─ yaw / pitch / roll maps
                       ↓
              SpatialConditionEncoder
                       ↓
          source feature + reference feature
                       ↓
             DINet fusion decoder
                ├─ raw ROI RGB
                └─ auxiliary lip occupancy
```

핵심 차이는 40개 canonical mouth point를 pose6로 view-adapt한 뒤 192x192 ROI 좌표로 투영한다는 점이다. V5의 전역 벡터는 유지되므로 identity/reference deformation 능력을 버리지 않는다.

## 학습 손실

기존 V5 RGB reconstruction, hole, edge, Laplacian, high-frequency, perceptual, outside-preservation 손실에 다음 항을 추가한다.

- `geometry_bce`: class-balanced BCE로 작은 lip 영역이 배경 픽셀에 묻히지 않게 한다.
- `geometry_dice`: 예측 lip occupancy와 투영 contour mask의 겹침을 직접 최적화한다.
- `geometry_rgb`: 투영된 lip support 주변에서 synthesis RGB와 GT ROI를 비교한다.
- `lip_iou`: validation에서 geometry 준수 여부를 별도 기록한다.

학습 입력 geometry에는 작은 좌표/teeth noise를 주고 target raster는 clean geometry로 만든다. landmark regressor의 작은 예측 오차가 renderer에서 큰 픽셀 artifact로 증폭되는 것을 줄이기 위한 설정이다.

## V5 초기화

새 spatial adapter는 0으로 초기화된다. 따라서 V5 체크포인트를 로드한 직후 V6 RGB는 V5 RGB와 동일하고, 학습하면서만 spatial correction이 점진적으로 열린다.

## 학습 명령

PowerShell에서 저장소 루트 `C:\LipSyncAnim_EC2_Restore\LipSyncAnim` 기준으로 실행한다.

```powershell
$env:PYTHONPATH = "$PWD\0325\src"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

python -m pose_aware_roi_generator.train_v6_spatial `
  --roi-root "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image" `
  --geometry-root "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets" `
  --pose-root "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose" `
  --split-path "0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json" `
  --out-dir "0325\runs\pose_aware_roi_generator_v6_spatial" `
  --init-v5-checkpoint "0325\runs\pose_aware_roi_generator_v5_dinet\checkpoint_best.pth" `
  --image-size 192 `
  --base-channels 48 `
  --batch-size 8 `
  --num-workers 4 `
  --epochs 30 `
  --lr 0.0001 `
  --geometry-noise-std 0.01 `
  --teeth-noise-std 0.03 `
  --lambda-geometry-bce 0.8 `
  --lambda-geometry-dice 1.0 `
  --lambda-geometry-rgb 1.0 `
  --amp `
  --amp-dtype fp16 `
  --channels-last `
  --save-every 1
```

`checkpoint_best.pth`는 validation total loss가 가장 낮은 epoch로 저장된다. PSNR만 높고 geometry를 무시하는 모델이 best로 선택되는 것을 피하기 위한 기준이다.

## 추론 및 진단

```powershell
$env:PYTHONPATH = "$PWD\0325\src"

python -m pose_aware_roi_generator.infer_v6_spatial `
  --checkpoint "0325\runs\pose_aware_roi_generator_v6_spatial\checkpoint_best.pth" `
  --source-sequence-root "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image" `
  --source-video-id P1_1 `
  --reference-roi "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image\P1_roi\P1_1_f0.jpg" `
  --geometry-sequence "0325\runs\p1_1_visual_p5_56_audio_v5_greenfixed_v2\inputs\P5_56_audio_geometry81_first140.npy" `
  --pose-sequence "0325\runs\p1_1_visual_p5_56_audio_v5_greenfixed_v2\inputs\P1_1_pose6_140.npy" `
  --out-dir "0325\runs\p1_1_visual_p5_56_audio_v6_spatial" `
  --batch-size 16 `
  --save-diagnostics
```

`--save-diagnostics`는 raw ROI 외에 geometry lip/mouth mask, outer/inner heatmap, predicted lip mask, alpha, masked source와 synthesis 영상을 저장한다. 최종 평가는 다음을 함께 본다.

1. `val/lip_iou`가 V5 proxy보다 안정적으로 상승하는가.
2. geometry contour와 raw ROI의 입술 중심, 폭, opening이 같은 방향으로 움직이는가.
3. PSNR 및 입 내부 디테일이 V5보다 악화되지 않는가.
4. geometry를 고정하거나 교란한 sensitivity test에서 raw ROI가 공간적으로 대응하는가.

## 현재 검증 상태

- 192x192 forward/backward 통과
- V5 가중치 이식 시 unexpected key 0
- V5 초기 RGB와 V6 초기 RGB 일치 (`atol=1e-7`)
- 실제 데이터 4 train / 4 val, CUDA 1 epoch smoke 학습 통과
- topology-mask 및 balanced BCE 적용 smoke: validation PSNR 28.98, lip IoU 0.3399
- P1_1 visual + P5_56 geometry/pose 8-frame 진단 추론 통과

smoke 수치는 성능 결론이 아니라 실행 경로 검증값이다. 최종 품질 비교는 전체 split 학습 후 동일한 P1_1/P5_56 조건에서 V5와 V6를 나란히 렌더링해 판단해야 한다.
