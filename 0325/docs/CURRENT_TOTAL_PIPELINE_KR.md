# 현재 전체 LipSync 파이프라인 정리

작성 기준: 2026-05-24  
프로젝트 루트: `/home/ubuntu/LipSyncAnim`

이 문서는 현재 repo에서 실제로 구현되어 있고 학습/추론까지 진행된 전체 파이프라인을 한국어로 정리한 README입니다. 핵심 목표는 VideoReTalking처럼 RGB를 바로 생성하는 black-box lip-sync가 아니라, `audio -> controllable mouth geometry + teeth scalar -> pose-aware ROI -> face-level AI blending`으로 이어지는 **제어 가능한 mouth representation 기반 파이프라인**을 유지하는 것입니다.

## 1. 전체 구조

```text
Custom or GT audio
  -> 16k mono wav
  -> Wav2Vec2 layer6 feature (*.npy, [T, 768])
  -> A3_arch_control geometry model
  -> coords80 = 40 mouth vertices x/y

same audio feature
  -> independent teeth scalar regressor
  -> teeth scalar = [0, 1]

coords80 + teeth scalar
  -> geometry81 = [T_video, 81]

geometry81 + pose6 + reference ROI
  -> pose-aware ROI generator V22
  -> generated RGB mouth ROI sequence

generated ROI + original face crop + masked face crop + mouth mask maps
  -> Face AI Blender V1
  -> final face crop video
```

## 2. 현재 최종 추천 경로

현재 기준으로 가장 안정적인 경로는 다음입니다.

```text
A3_arch_control geometry
+ independent teeth scalar
+ pose-aware ROI generator V22
+ face_ai_blender_v1
```

이 경로의 의미는 다음과 같습니다.

| 단계 | 역할 | 현재 추천 모델 |
|---|---|---|
| Geometry regression | audio에서 canonical mouth shape 예측 | `A3_arch_control` |
| Teeth scalar regression | geometry와 분리된 치아 노출 scalar 예측 | `teeth_scalar_a3_arch` |
| ROI rendering | geometry81 + pose + reference ROI를 RGB mouth ROI로 렌더링 | `pose_aware_roi_generator_v22_gan_texture` |
| Face blending | ROI를 face crop에 자연스럽게 합성 | `face_ai_blender_v1` |

## 3. 핵심 체크포인트

### 3.1 Geometry 80D

```text
/home/ubuntu/LipSyncAnim/0325/runs/a3_learned_fusion_compare/a3_arch_control__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_g3_t2_bs64_lr2e-4/best.pt
```

Config:

```text
/home/ubuntu/LipSyncAnim/0325/configs/ablations/a3_arch_control.yaml
```

역할:

```text
audio feature [T, 768] -> coords80 [T, 80]
```

### 3.2 Independent Teeth Scalar

```text
/home/ubuntu/LipSyncAnim/0325/runs/teeth_scalar_a3_arch__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_bs64_lr2e-4/best.pt
```

Config:

```text
/home/ubuntu/LipSyncAnim/0325/configs/teeth_scalar_a3_arch.yaml
```

역할:

```text
audio feature [T, 768] -> teeth scalar [T, 1]
```

중요한 설계점:

```text
teeth scalar regressor는 geometry model과 parameter/gradient를 공유하지 않는다.
따라서 teeth scalar는 geometry 성능에 직접 영향을 주지 않고, inference/export 단계에서 81번째 scalar로 결합된다.
```

### 3.3 Pose-aware ROI Generator V22

```text
/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v22_gan_texture/checkpoint_best.pth
```

Config:

```text
/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v22_gan_texture/config.json
```

역할:

```text
reference ROI + geometry81 + pose6 -> RGB mouth ROI sequence
```

현재 V22는 coarse renderer를 기반으로 detail enhancer, high-frequency/laplacian/perceptual/GAN 계열 loss를 강화한 버전입니다. 단, GT ROI 자체의 해상도 한계 때문에 ROI generator만으로 무한히 sharp한 결과를 얻기는 어렵습니다.

### 3.4 Face AI Blender V1

```text
/home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1/best.pt
```

Run directory:

```text
/home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1
```

역할:

```text
original face crop
+ masked face crop
+ generated ROI paste draft
+ hard mouth mask
+ soft mouth mask
+ edge ring
-> final face crop
```

중요한 설계점:

```text
모델은 전체 얼굴 RGB를 새로 생성하지 않는다.
draft face crop에 local residual을 더하고, 그 residual은 soft mouth mask 안에서만 적용된다.
즉 identity/background를 최대한 유지하면서 mouth seam, 색상, 대비, 경계만 보정한다.
```

## 4. 데이터 루트

현재 코드가 기대하는 주요 데이터 경로입니다.

| 데이터 | 경로 | 설명 |
|---|---|---|
| Wav2Vec2 layer6 feature | `/home/ubuntu/data/lipsync/processed/features_layer6` | `*_c.npy`, shape `[T, 768]` |
| Raw audio | `/home/ubuntu/data/lipsync/raw/audio` | GT wav |
| GT geometry81 | `/home/ubuntu/data/lipsync/processed/frontalized_facial81_with_only_trainsets` | frame-level landmark root |
| Pose | `/home/ubuntu/data/lipsync/processed/pose` | pose angular 정보 |
| Processed ROI image | `/home/ubuntu/data/lipsync/processed/Image` | `P8_roi/P8_57_f133.jpg` 형태 |
| Masked face crop | `/home/ubuntu/LipSyncAnim/data/processed/masked_landmark_out` | `masked`, `original` subdir |

## 5. Stage 1: Audio to Geometry + Teeth

### 5.1 실험적 배경

초기 ablation은 A0부터 A6까지 구성했습니다.

| Scenario | 의미 |
|---|---|
| A0 | fixed ctx5 baseline |
| A1 | rounded vowel tail loss |
| A2 | multi-window audio |
| A3 | speed/adaptive window 계열 |
| A4 | rounded tail + speed-aware |
| A5 | explicit teeth score |
| A6 | rounded latent disentanglement |

현재 최종적으로 사용하는 geometry는 기존 A3 speed-aware mean fusion이 아니라, **A3_arch_control**입니다.

```text
A3_arch_control:
  short/mid/long multi-window branch를 사용한다.
  learned gate/fusion 구조는 사용한다.
  speed adaptation은 끈다.
  따라서 성능 향상이 speed scalar 자체 때문인지 capacity/fusion 구조 때문인지 분리해서 볼 수 있다.
```

### 5.2 A3_arch + independent teeth 결과

Shared validation 기준 핵심 metric:

| 모델 | Coord MSE ↓ | A0 대비 | Teeth MAE ↓ | Teeth Corr ↑ | Teeth AUC ↑ |
|---|---:|---:|---:|---:|---:|
| A0 baseline ctx5 | 0.000598933 | 기준 | 0.540521 | NaN | 0.5000 |
| A3_arch_control | 0.000391206 | -34.68% | 0.540521 | NaN | 0.5000 |
| A5_scalar_only | 0.000633262 | +5.73% | 0.155481 | 0.8185 | 0.9005 |
| A3_arch + independent teeth | 0.000391206 | -34.68% | 0.168016 | 0.7628 | 0.8779 |

해석:

```text
A3_arch + independent teeth는 geometry 성능이 A3_arch_control과 동일하다.
이는 teeth scalar가 geometry graph 밖에서 독립적으로 예측되기 때문이다.
따라서 논문 주장은 "teeth scalar가 geometry MSE를 낮춘다"가 아니라
"geometry를 망가뜨리지 않고 teeth visibility를 독립 scalar로 표현할 수 있다"가 안전하다.
```

### 5.3 단일 audio feature에서 coords80 예측

```bash
cd /home/ubuntu/LipSyncAnim/0325
export PYTHONPATH=$PWD/src
export DATA_ROOT=$HOME/data/lipsync/processed

export GEOM_CKPT=$PWD/runs/a3_learned_fusion_compare/a3_arch_control__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_g3_t2_bs64_lr2e-4/best.pt

$PWD/.venv/bin/python -m stage1_0319.infer \
  --checkpoint "$GEOM_CKPT" \
  --config configs/ablations/a3_arch_control.yaml \
  --audio "$DATA_ROOT/features_layer6/P5_16khz/P5_56_c.npy" \
  --output-dir runs/manual_infer/P5_56_geometry
```

출력 예시:

```text
runs/manual_infer/P5_56_geometry/P5_56_c/pred_coords.npy
```

### 5.4 단일 audio feature에서 teeth scalar 예측

```bash
cd /home/ubuntu/LipSyncAnim/0325
export PYTHONPATH=$PWD/src
export DATA_ROOT=$HOME/data/lipsync/processed

export TEETH_CKPT=$PWD/runs/teeth_scalar_a3_arch__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_bs64_lr2e-4/best.pt

$PWD/.venv/bin/python -m stage1_0319.infer_teeth_scalar \
  --checkpoint "$TEETH_CKPT" \
  --config configs/teeth_scalar_a3_arch.yaml \
  --audio "$DATA_ROOT/features_layer6/P5_16khz/P5_56_c.npy" \
  --output-dir runs/manual_infer/P5_56_teeth
```

출력 예시:

```text
runs/manual_infer/P5_56_teeth/P5_56_c/pred_teeth_scalar.npy
```

### 5.5 coords80 + teeth scalar를 geometry81로 합치기

```bash
cd /home/ubuntu/LipSyncAnim/0325
export PYTHONPATH=$PWD/src

$PWD/.venv/bin/python -m stage1_0319.combine_geometry_teeth_scalar \
  --coords runs/manual_infer/P5_56_geometry/P5_56_c/pred_coords.npy \
  --teeth runs/manual_infer/P5_56_teeth/P5_56_c/pred_teeth_scalar.npy \
  --output runs/manual_infer/P5_56_geometry81.npy \
  --wav-path "$HOME/data/lipsync/raw/audio/P5_16khz/P5_56.wav" \
  --fps 29.97
```

출력:

```text
shape = [T_video, 81]
0:80 = 40 mouth vertices x/y
80 = teeth scalar
```

## 6. Custom Audio 입력

### 6.1 m4a/wav를 16k mono wav로 변환

기본 noise reduction:

```bash
mkdir -p /home/ubuntu/LipSyncAnim/0325/runs/custom_inference/my_audio/audio

ffmpeg -y \
  -i /home/ubuntu/LipSyncAnim/inference.m4a \
  -ac 1 \
  -ar 16000 \
  -af "highpass=f=80,lowpass=f=7800,afftdn=nf=-25,dynaudnorm=f=75:g=7" \
  /home/ubuntu/LipSyncAnim/0325/runs/custom_inference/my_audio/audio/inference_denoised_16k.wav
```

### 6.2 Demucs vocals-only 분리

배경음이나 잡음이 있으면 Demucs로 voice stem만 분리할 수 있습니다.

```bash
cd /home/ubuntu/LipSyncAnim

0325/.venv/bin/python -m demucs.separate \
  --two-stems vocals \
  -n htdemucs \
  -d cuda \
  -o 0325/runs/custom_inference/my_audio/demucs \
  /home/ubuntu/LipSyncAnim/inference.m4a
```

Demucs 출력 vocals를 다시 16k mono로 맞춥니다.

```bash
ffmpeg -y \
  -i 0325/runs/custom_inference/my_audio/demucs/htdemucs/inference/vocals.wav \
  -ac 1 \
  -ar 16000 \
  0325/runs/custom_inference/my_audio/audio/inference_vocals_16k.wav
```

### 6.3 Wav2Vec2 layer6 feature 추출

```bash
cd /home/ubuntu/LipSyncAnim/0325

$PWD/.venv/bin/python scripts/wav2npy_layer6.py \
  --input-wav runs/custom_inference/my_audio/audio/inference_vocals_16k.wav \
  --output-npy runs/custom_inference/my_audio/audio/inference_vocals_16k_c.npy \
  --local-files-only
```

이후 `infer`, `infer_teeth_scalar`, `combine_geometry_teeth_scalar` 순서로 `geometry81`을 생성합니다.

## 7. Stage 2: Pose-aware ROI Generator

### 7.1 입력과 출력

입력:

```text
reference ROI image or reference ROI sequence
geometry81 sequence
pose6 sequence
optional wav for muxing
```

출력:

```text
pred_roi_rgb.npy
pred_roi_silent.mp4
pred_roi_with_audio.mp4
preview_first_frame.jpg
```

### 7.2 V22 inference 예시

```bash
cd /home/ubuntu/LipSyncAnim

PYTHONPATH=/home/ubuntu/LipSyncAnim/0325/src \
/home/ubuntu/LipSyncAnim/0325/.venv/bin/python -m pose_aware_roi_generator.infer_v3 \
  --checkpoint /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v22_gan_texture/checkpoint_best.pth \
  --reference-roi /home/ubuntu/data/lipsync/processed/Image/P8_roi/P8_57_f133.jpg \
  --geometry-sequence /path/to/geometry81.npy \
  --pose-sequence /home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_infer/P8_57_a3_teeth_pose6/P8_57_pose6_resampled_to_geometry.npy \
  --wav-path /path/to/audio_16k.wav \
  --out-dir /home/ubuntu/LipSyncAnim/0325/runs/custom_inference/my_audio/roi_generation_v22 \
  --fps 29.97 \
  --batch-size 32
```

### 7.3 현재 확인된 P8_57 English Demucs ROI 결과

```text
/home/ubuntu/LipSyncAnim/0325/runs/custom_inference/english_test_audio_demucs_vocals_p8_57_ref_pose_a3_teeth/roi_generation_v22/pred_roi_rgb.npy
/home/ubuntu/LipSyncAnim/0325/runs/custom_inference/english_test_audio_demucs_vocals_p8_57_ref_pose_a3_teeth/roi_generation_v22/pred_roi_with_audio.mp4
```

## 8. Stage 3A: Deterministic Exact-face Blending

이 단계는 AI blender 이전에 사용하던 deterministic blending입니다.

스크립트:

```text
/home/ubuntu/LipSyncAnim/0325/scripts/blend_roi_to_exact_face.py
```

기존 방식:

```text
generated ROI를 mouth mask bbox 크기에 맞게 resize
mouth hole mask 안쪽에 paste
alpha/laplacian/seamless blending 적용
```

개선된 안정화 옵션:

```bash
--roi-fit-mode keep_aspect_crop \
--bbox-smooth-window 9 \
--bbox-expand-scale 1.08 \
--bbox-contain-mask \
--safe-color-match \
--color-match-gain-max 1.25 \
--color-match-strength 0.35 \
--color-match-shift-limit 18
```

주의:

```text
legacy --color-match는 일부 프레임에서 contrast를 과하게 증폭했다.
따라서 color seam이 아주 거슬리지 않으면 color-match를 끄거나 safe-color-match를 사용한다.
```

현재 deterministic stable 결과:

```text
/home/ubuntu/LipSyncAnim/0325/runs/exact_face_blending/P8_57_english_test_audio_demucs_v22_stable_aspect_bbox/P8_57_laplacian_blend_with_audio.mp4
```

## 9. Stage 3B: Face AI Blender V1

현재 최종 추천 face-level 합성 단계입니다.

### 9.1 학습 방식

학습 입력:

```text
original face crop context
masked face crop
generated or GT ROI paste draft
hard mouth mask
soft expanded mouth mask
mouth edge ring
```

학습 target:

```text
original face crop
```

출력:

```text
final = draft + predicted residual * learned alpha * soft mouth mask
```

이 구조의 장점:

```text
전체 얼굴을 새로 hallucination하지 않는다.
입 주변 seam, color mismatch, contrast jump, edge artifact만 보정한다.
geometry81과 teeth scalar의 controllability는 유지된다.
```

### 9.2 학습 결과

Run:

```text
/home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1
```

Best checkpoint:

```text
/home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1/best.pt
```

학습 완료:

```text
epochs = 40
best epoch = 39
best val loss = 0.0061832519
best val PSNR = 38.987856
last epoch = 40
last val PSNR = 38.959016
```

### 9.3 Face AI Blender inference 예시

```bash
cd /home/ubuntu/LipSyncAnim

PYTHONPATH=/home/ubuntu/LipSyncAnim/0325/src \
/home/ubuntu/LipSyncAnim/0325/.venv/bin/python -m face_ai_blender.infer \
  --checkpoint /home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1/best.pt \
  --video-id P8_57 \
  --face-root /home/ubuntu/LipSyncAnim/data/processed/masked_landmark_out \
  --roi-npy /home/ubuntu/LipSyncAnim/0325/runs/custom_inference/english_test_audio_demucs_vocals_p8_57_ref_pose_a3_teeth/roi_generation_v22/pred_roi_rgb.npy \
  --wav-path /home/ubuntu/LipSyncAnim/0325/runs/custom_inference/english_test_audio_demucs_vocals_p8_57_ref_pose_a3_teeth/audio/english_test_audio_demucs_vocals_16k.wav \
  --out-dir /home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1_infer/P8_57_english_demucs \
  --save-compare
```

### 9.4 현재 생성된 최종 AI blending 결과

```text
/home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1_infer/P8_57_english_demucs/P8_57_face_ai_blend_with_audio.mp4
```

비교 영상:

```text
/home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1_infer/P8_57_english_demucs/P8_57_face_ai_blend_compare_with_audio.mp4
```

비교 영상 구성:

```text
original | masked | draft | ai_blend
```

## 10. 학습 명령

### 10.1 Face AI Blender 학습 상태 확인

```bash
cd /home/ubuntu/LipSyncAnim
0325/runs/face_ai_blender_v1/train_detached.sh status
```

로그 확인:

```bash
0325/runs/face_ai_blender_v1/train_detached.sh log
```

재시작:

```bash
0325/runs/face_ai_blender_v1/train_detached.sh start
```

중단:

```bash
0325/runs/face_ai_blender_v1/train_detached.sh stop
```

### 10.2 Face AI Blender 학습 스크립트

```text
/home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1/run_train.sh
```

주요 설정:

```text
image_size = 384
batch_size = 8
epochs = 40
base_channels = 48
residual_scale = 0.35
roi_fit_mode = keep_aspect_crop
bbox_expand = 1.08
use_gan = true
use_perceptual = false
```

## 11. 현재 한계와 주의점

### 11.1 ROI 자체가 흐릿한 문제

GT ROI 이미지 자체가 원본 crop 대비 제한된 해상도와 blur를 가지고 있습니다. V2/V22 enhancer와 GAN texture 학습을 붙였지만, GT에 없는 high-frequency detail을 안정적으로 복원하는 데는 한계가 있습니다.

현재 결론:

```text
ROI generator의 sharpness는 어느 정도까지 개선했지만,
최종 품질은 face-level AI blender에서 seam/color/contrast를 보정하는 방향이 더 현실적이다.
```

### 11.2 VideoReTalking과의 차이

VideoReTalking은 photo-realism 측면에서는 강하지만, mouth width/aperture/roundness/teeth scalar 같은 explicit controllability가 약합니다.

우리 파이프라인은 다음 중간 표현을 유지합니다.

```text
geometry81:
  0:80 = canonical mouth geometry
  80 = teeth scalar
```

따라서 논문 방향은 다음처럼 잡는 것이 안전합니다.

```text
단순 audio-to-RGB generation이 아니라,
controllable canonical mouth geometry와 independent teeth scalar를 중심으로
lip-sync rendering과 face blending을 분리한 구조
```

### 11.3 Face parsing은 아직 미구현

현재 Face AI Blender의 mouth mask는 true semantic face parsing이 아니라, masked crop에서 dark hole region을 추출하고 soft mask/edge ring을 만든 방식입니다.

향후 개선:

```text
face parsing 기반 lip/inner-mouth/lower-face semantic mask 도입
landmark/pose 기반 affine alignment 도입
temporal neural blender 또는 optical-flow consistency loss 도입
```

### 11.4 NVML 경고

최근 실행에서 다음 경고가 관찰되었습니다.

```text
UserWarning: Can't initialize NVML
```

이 경고는 `nvidia-smi` driver/library mismatch와 관련된 모니터링 문제일 수 있습니다. 실제 PyTorch CUDA inference는 동작했습니다. GPU 상태 확인이 필요하면 드라이버/NVML mismatch를 별도로 정리해야 합니다.

## 12. 주요 파일 인덱스

### 12.1 Stage1 geometry/teeth

```text
0325/src/stage1_0319/train.py
0325/src/stage1_0319/infer.py
0325/src/stage1_0319/infer_teeth_scalar.py
0325/src/stage1_0319/combine_geometry_teeth_scalar.py
0325/src/stage1_0319/export_a3_arch_plus_teeth_geometry_root.py
0325/docs/GEOMETRY_TEETH_REGRESSION_USAGE.md
```

### 12.2 ROI generator

```text
0325/src/pose_aware_roi_generator/model.py
0325/src/pose_aware_roi_generator/model_v2.py
0325/src/pose_aware_roi_generator/model_v3.py
0325/src/pose_aware_roi_generator/train.py
0325/src/pose_aware_roi_generator/train_v2.py
0325/src/pose_aware_roi_generator/train_v3.py
0325/src/pose_aware_roi_generator/infer_v3.py
0325/docs/ROI_GENERATOR_ACCURACY_SUMMARY.md
```

### 12.3 Deterministic blending

```text
0325/scripts/blend_roi_to_exact_face.py
0325/runs/roi_artifact_diagnostics/english_test_audio_blending/README.md
```

### 12.4 Face AI Blender

```text
0325/src/face_ai_blender/dataset.py
0325/src/face_ai_blender/model.py
0325/src/face_ai_blender/train.py
0325/src/face_ai_blender/infer.py
0325/runs/face_ai_blender_v1/README.md
```

## 13. 가장 짧은 최종 추론 요약

이미 `pred_roi_rgb.npy`가 있다면 최종 face video는 Face AI Blender만 실행하면 됩니다.

```bash
cd /home/ubuntu/LipSyncAnim

PYTHONPATH=/home/ubuntu/LipSyncAnim/0325/src \
/home/ubuntu/LipSyncAnim/0325/.venv/bin/python -m face_ai_blender.infer \
  --checkpoint /home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1/best.pt \
  --video-id P8_57 \
  --face-root /home/ubuntu/LipSyncAnim/data/processed/masked_landmark_out \
  --roi-npy /path/to/pred_roi_rgb.npy \
  --wav-path /path/to/audio_16k.wav \
  --out-dir /home/ubuntu/LipSyncAnim/0325/runs/face_ai_blender_v1_infer/my_run \
  --save-compare
```

raw custom audio부터 끝까지 새로 돌릴 때는 다음 순서입니다.

```text
1. audio -> 16k wav
2. wav -> Wav2Vec2 layer6 *_c.npy
3. *_c.npy -> coords80
4. *_c.npy -> teeth scalar
5. coords80 + teeth -> geometry81
6. geometry81 + pose6 + reference ROI -> pred_roi_rgb.npy
7. pred_roi_rgb.npy + face crops -> face_ai_blend_with_audio.mp4
```

