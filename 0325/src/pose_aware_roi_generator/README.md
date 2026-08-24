# Pose-Aware ROI Generator

새로 작성한 독립 ROI generator 코드다. 기존 `0406_roionly`, `0409_roionly_quality_plus`, `multimodal_embedding`의 ROI renderer 클래스를 재사용하지 않는다.

## 입력과 출력

입력:

```text
reference ROI image
canonical geometry81
pose angular 6D = [sin(yaw), cos(yaw), sin(pitch), cos(pitch), sin(roll), cos(roll)]
```

출력:

```text
RGB mouth ROI sequence
```

pose 파일이 없으면 neutral pose `[0, 1, 0, 1, 0, 1]`을 사용한다.

## 학습

```bash
cd /home/ubuntu/LipSyncAnim
PYTHONPATH=0325/src 0325/.venv/bin/python -m pose_aware_roi_generator.train \
  --roi-root /home/ubuntu/data/lipsync/processed/Image \
  --geometry-root /home/ubuntu/data/lipsync/processed/frontalized_facial81_with_only_trainsets \
  --pose-root /home/ubuntu/data/lipsync/processed/pose \
  --split-path /home/ubuntu/LipSyncAnim/0325/runs/roi_train_a3_arch_plus_independent_teeth_scalar/roi_av_clip_split_v1.json \
  --out-dir /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v1 \
  --image-size 192 \
  --batch-size 16 \
  --epochs 60 \
  --allow-missing-pose
```

## 추론

```bash
cd /home/ubuntu/LipSyncAnim
PYTHONPATH=0325/src 0325/.venv/bin/python -m pose_aware_roi_generator.infer \
  --checkpoint /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v1/checkpoint_best.pth \
  --reference-roi /home/ubuntu/data/lipsync/processed/Image/P5_roi/P5_56_f83.jpg \
  --geometry-sequence /path/to/pred_geometry81_sequence.npy \
  --pose-sequence /path/to/pose6_sequence.npy \
  --wav-path /path/to/audio.wav \
  --out-dir /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_infer/P5_56
```

`--pose-sequence`를 생략하면 neutral pose로 렌더링한다.

## V2: detail enhancer + high-frequency losses

V2는 V1 renderer를 coarse stage로 사용하고, 그 위에 mouth/teeth-gated residual detail enhancer를 붙인다.

구조:

```text
reference ROI + geometry81 + pose6
  -> V1 coarse renderer
  -> coarse RGB ROI
  -> detail enhancer(reference texture, condition map, mouth/teeth mask)
  -> sharper RGB ROI
```

학습 loss:

```text
weighted Charbonnier
+ coarse auxiliary reconstruction
+ masked gradient loss
+ Laplacian pyramid loss
+ masked high-frequency loss
+ optional VGG perceptual loss
```

V2는 architecture와 loss가 다르므로 별도 학습이 필요하다. 단, 기존 V1 checkpoint를 coarse renderer 초기값으로 사용할 수 있다.

권장 시작 커맨드:

```bash
cd /home/ubuntu/LipSyncAnim
PYTHONPATH=0325/src 0325/.venv/bin/python -m pose_aware_roi_generator.train_v2 \
  --out-dir /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v2 \
  --image-size 192 \
  --batch-size 12 \
  --epochs 60 \
  --no-allow-missing-pose \
  --v1-init-checkpoint /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v1/checkpoint_best.pth \
  --freeze-coarse-epochs 3 \
  --lambda-laplacian 0.30 \
  --lambda-high-frequency 0.20 \
  --lambda-edge 0.12
```

VGG perceptual loss를 켜려면 torchvision VGG16 weights가 필요하다. 서버에서 weight 다운로드/캐시가 가능한 상태에서 다음 옵션을 추가한다.

```bash
  --lambda-perceptual 0.02
```

V2 추론:

```bash
cd /home/ubuntu/LipSyncAnim
PYTHONPATH=0325/src 0325/.venv/bin/python -m pose_aware_roi_generator.infer_v2 \
  --checkpoint /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v2/checkpoint_best.pth \
  --reference-roi /home/ubuntu/data/lipsync/processed/Image/P8_roi/P8_57_f133.jpg \
  --geometry-sequence /path/to/geometry81.npy \
  --pose-sequence /path/to/pose6.npy \
  --wav-path /path/to/audio.wav \
  --out-dir /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v2_infer/P8_57 \
  --fps 29.97 \
  --save-coarse
```

GT 비교는 기존 `compare_gt`가 V2 checkpoint를 자동 인식한다.

```bash
PYTHONPATH=0325/src 0325/.venv/bin/python -m pose_aware_roi_generator.compare_gt \
  --checkpoint /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v2/checkpoint_best.pth \
  --video-id P8_57 \
  --reference-roi /home/ubuntu/data/lipsync/processed/Image/P8_roi/P8_57_f133.jpg \
  --out-dir /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v2_gt_compare/P8_57 \
  --fps 29.97 \
  --interpolate-missing-pose
```
