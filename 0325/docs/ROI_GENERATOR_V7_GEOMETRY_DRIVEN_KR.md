# ROI Generator V7: Geometry-Driven Renderer

## 1. 변경 목적

V6는 `geometry81 + pose6`를 spatial condition과 lip-mask auxiliary head로 사용했지만, RGB decoder가 source/reference texture만으로 손실을 낮출 수 있었다. 실제 sensitivity 검사에서도 source 변화가 geometry 변화보다 약 8.5배 강했다. 따라서 predicted lip contour가 맞아도 raw ROI의 입 모양이 contour를 충분히 따르지 않는 문제가 있었다.

V7은 geometry를 다음 세 경로에 강제로 연결한다.

```text
target geometry81 + pose6
  + reference geometry81 + pose6
        |
        +--> dense landmark warp --> geometry-aligned reference RGB
        |
        +--> outer/inner lip raster mask --> RGB layer composition
        |
        +--> generated RGB --> frozen EMA geometry probe --> cycle loss
```

## 2. 모델 구조

### 2.1 V6 backbone

V6 checkpoint를 그대로 읽어 masked source, reference, spatial geometry condition으로 1차 RGB를 생성한다. 기존 학습 결과를 버리지 않는 초기값이다.

### 2.2 Dense landmark warp

40개 target/reference mouth landmark 쌍으로 RBF displacement field를 만들고 reference RGB를 target mouth 위치로 warp한다. 따라서 reference texture를 쓰더라도 입의 위치와 형태는 target geometry를 따라야 한다.

### 2.3 Geometry-coupled composition

refiner는 `skin`, `lip`, `inner-mouth` RGB layer를 각각 예측한다. 최종 합성 weight는 네트워크가 임의로 만든 alpha가 아니라 geometry에서 rasterize한 outer/inner mask다.

```text
lip_band   = outer_lip_mask - inner_mouth_mask
skin_area  = 1 - outer_lip_mask

S = skin_rgb * skin_area
  + lip_rgb * lip_band
  + inner_rgb * inner_mouth_mask
```

Warped reference는 lip layer에 최소 25%가 섞이도록 하며, 나머지는 학습 residual이 보정한다.

### 2.4 Spatial geometry probe와 cycle loss

별도 probe가 real ROI와 pose6에서 canonical geometry81을 회귀한다. `1x1 global pooling` 대신 `6x6 spatial feature`를 유지해 입꼬리 위치, 개구량, 곡률을 보존한다.

생성기 학습 시 EMA probe를 고정된 판별 함수처럼 사용한다.

```text
generated RGB --EMA probe--> recovered geometry81
                                 |
                                 +--> target geometry81과 Smooth-L1
```

같은 source/reference에 batch 내 다른 geometry를 넣은 counterfactual 출력에도 같은 cycle loss를 적용한다. source의 원래 입을 복사해서는 이 손실을 낮출 수 없다.

## 3. 구현 파일

- `src/pose_aware_roi_generator/model_v7_geometry_driven.py`: warp, refiner, probe, V7 generator
- `src/pose_aware_roi_generator/train_geometry_image_probe.py`: probe 사전학습
- `src/pose_aware_roi_generator/train_v7_geometry_driven.py`: V7 학습
- `src/pose_aware_roi_generator/infer_v7_geometry_driven.py`: V7 ROI inference
- `scripts/evaluate_v7_geometry_sensitivity.py`: geometry/source 영향도 분리 평가
- `tests/test_model_v7_geometry_driven.py`: identity warp, geometry RGB coupling, gradient 검사

## 4. Probe 사전학습

PowerShell에서 저장소 루트를 기준으로 실행한다.

```powershell
$env:PYTHONPATH = "$PWD\0325\src"

python -m pose_aware_roi_generator.train_geometry_image_probe `
  --roi-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --geometry-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets `
  --pose-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose `
  --split-path 0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json `
  --out-dir 0325\runs\geometry_image_probe_spatial_v2 `
  --image-size 192 --base-channels 24 `
  --batch-size 64 --num-workers 4 --epochs 8 --lr 0.0002 `
  --amp --amp-dtype fp16 --channels-last --save-every 2
```

현재 8 epoch validation 결과는 coordinate `0.012896`, teeth `0.058178`이다.

## 5. V7 전체 학습

현재 전체 데이터 1 epoch bootstrap 학습을 완료했다.

```text
checkpoint: 0325/runs/pose_aware_roi_generator_v7_geometry_driven/checkpoint_best.pth
train samples: 17,356
val samples: 2,116
epoch 1 val loss: 0.41702
epoch 1 val PSNR: 25.51 dB
epoch 1 cycle coordinate loss: 0.01080
```

이 checkpoint는 전체 실행 경로와 초기 geometry coupling을 검증한 상태다. 최종 화질 비교에는 아래 명령으로 장기 학습을 이어가야 한다.

```powershell
$env:PYTHONPATH = "$PWD\0325\src"

python -m pose_aware_roi_generator.train_v7_geometry_driven `
  --roi-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --geometry-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets `
  --pose-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose `
  --split-path 0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json `
  --out-dir 0325\runs\pose_aware_roi_generator_v7_geometry_driven `
  --init-v6-checkpoint 0325\runs\pose_aware_roi_generator_v6_spatial\checkpoint_best.pth `
  --init-probe-checkpoint 0325\runs\geometry_image_probe_spatial_v2\checkpoint_best.pth `
  --image-size 192 --base-channels 48 --refiner-channels 32 `
  --batch-size 4 --num-workers 4 --epochs 30 --lr 0.0001 --probe-lr 0.00005 `
  --cycle-warmup-epochs 0 --counterfactual-every 4 `
  --lambda-geometry-cycle 3.0 --lambda-counterfactual-cycle 1.0 `
  --minimum-warp-mix 0.25 `
  --amp --amp-dtype fp16 --channels-last --save-every 2
```

중단 후에는 초기 checkpoint 옵션 대신 아래 옵션을 사용한다.

```powershell
--resume-checkpoint 0325\runs\pose_aware_roi_generator_v7_geometry_driven\checkpoint_last.pth
```

`--epochs`는 재개 후 추가 epoch 수가 아니라 최종 epoch 번호다.

## 6. Sensitivity 평가

좋은 RGB metric만으로 geometry 사용 여부를 판단하지 않는다. 다음 명령으로 geometry-only와 source-only 출력 변동을 함께 측정한다.

```powershell
python 0325\scripts\evaluate_v7_geometry_sensitivity.py `
  --checkpoint 0325\runs\pose_aware_roi_generator_v7_geometry_driven\checkpoint_best.pth `
  --roi-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --geometry-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets `
  --pose-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose `
  --split-path 0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json `
  --samples 32 --batch-size 32
```

128-frame 파일럿 best checkpoint에서 source/geometry std ratio는 `2.72`였다. V6의 약 `8.5`보다 크게 낮아져 geometry의 RGB 영향이 증가했다. 이 값은 낮을수록 geometry 지배력이 상대적으로 강하지만, source identity/texture도 보존해야 하므로 0을 목표로 하지는 않는다.

## 7. Inference 입력 차이

V7은 `--reference-roi` 외에 그 reference frame과 정확히 대응하는 `--reference-geometry`, `--reference-pose`가 필요하다. 서로 다른 frame의 파일을 섞으면 dense warp가 잘못된다.

```powershell
python -m pose_aware_roi_generator.infer_v7_geometry_driven `
  --checkpoint 0325\runs\pose_aware_roi_generator_v7_geometry_driven\checkpoint_best.pth `
  --source-roi path\to\source_roi.jpg `
  --reference-roi path\to\reference_roi.jpg `
  --reference-geometry path\to\reference_geometry.npy `
  --reference-pose path\to\reference_pose.npy `
  --geometry-sequence path\to\predicted_geometry81.npy `
  --pose-sequence path\to\pose6.npy `
  --wav-path path\to\audio.wav `
  --out-dir 0325\runs\v7_inference_example `
  --save-diagnostics
```

이 entrypoint는 raw ROI 생성까지만 담당한다. 얼굴 원위치 paste, GFPGAN, clean plate, seamless blending은 기존 후처리 단계에서 이어 붙인다.
