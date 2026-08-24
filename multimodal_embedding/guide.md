# Training & Inference Guide

## 목적

이 문서는 **현재 코드 기준으로 실제로 무엇을 실행해야 학습과 추론까지 갈 수 있는지** 정리한 실행 가이드다.

현재 권장 파이프라인은 다음이다.

`audio feature -> geometry(landmark + teeth) -> reference-conditioned RGB ROI`

즉, 지금 최종 추론 경로는 direct `audio -> RGB`가 아니라 **2-stage geometry bottleneck** 구조다.

---

## 1. 현재 권장 엔트리 포인트

### 최종 reconstruction에 필요한 스크립트

1. visual teacher 생성
- `multimodal_embedding/image_embedding/cluster_landmark_moco_overfit_with_only_trainsets.py`

2. ROI autoencoder 학습
- `multimodal_embedding/train_rgb_roi_autoencoder.py`

3. Stage 1 학습: `audio -> geometry`
- `multimodal_embedding/train_audio_to_landmark_teeth.py`

4. Stage 2 학습: `geometry + reference ROI -> RGB ROI`
- `multimodal_embedding/train_landmark_ref_to_rgb_roi.py`

5. 최종 추론
- `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`

### 연구/분석용 스크립트

이 스크립트들은 reconstruction 최종 경로에 필수는 아니지만, viseme latent 분석이나 시각화에 사용한다.

- `multimodal_embedding/train_cluster_v8_viseme_teacher.py`
- `multimodal_embedding/visualize_cross_modal_cluster_v7.py`

### 이전 baseline 스크립트

현재 권장하지 않는 direct baseline:

- `multimodal_embedding/train_audio_to_rgb_roi.py`
- `multimodal_embedding/infer_audio_to_rgb_roi.py`

이 경로는 direct `audio -> RGB ROI`이고, appearance flicker와 blur 때문에 현재 운영 경로는 아니다.

---

## 2. 어떤 순서로 실행해야 하나

### 가장 권장하는 현재 순서

1. train-only teacher artifact 준비
2. visual teacher 생성
3. ROI AE 학습
4. Stage 1 학습
5. Stage 2 학습
6. inference

### 이미 teacher artifact가 있으면?

다음을 이미 가지고 있으면 Step 1, 2는 건너뛸 수 있다.

- `data/processed/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/final_all_labels.npy`
- `data/processed/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/final_all_embeds.npy`

### Stage 2 checkpoint가 이미 있으면?

Stage 1 geometry만 다시 실험하고 싶으면:

1. `train_audio_to_landmark_teeth.py`
2. `infer_audio_landmark_ref_to_rgb_roi.py`

만 돌려도 된다.

---

## 3. 데이터 전제

현재 코드가 기대하는 주요 입력은 다음이다.

### audio feature

- 경로: `data/processed/features_layer6`
- 예: `data/processed/features_layer6/P5_16khz/P5_56_c.npy`
- shape: 보통 `(T, 768)`

### geometry GT

- 경로: `data/processed/landmarks_final_fix`
- frame-level `81D`
- `80D landmark + 1D teeth`

### RGB ROI GT

- 경로: `data/processed/Image`
- 예: `data/processed/Image/P5_roi/P5_56_f0.jpg`

### GT full video

- 경로: `gt_videoclip`
- 예: `gt_videoclip/P5_056.mp4`

이건 학습 입력이 아니라 compare/sync 평가용이다.

---

## 4. Step-by-step 실행 방법

## Step 1. train-only teacher artifact 준비

이 단계는 full-data teacher leakage를 줄이기 위해 사용한다.

실행:

```powershell
.\venv\Scripts\python multimodal_embedding\export_train_only_teacher_artifacts.py --overwrite
```

출력:

- `data/processed/moco_landmark_out_teeth_overfit_k_64_train_only/final_all_labels.npy`
- `data/processed/moco_landmark_out_teeth_overfit_k_64_train_only/final_all_embeds.npy`

주의:

- 현재 reconstruction 실험에서는 `with_only_trainsets` suffix 경로를 많이 사용하고 있다.
- 이미 `with_only_trainsets` teacher를 만들어둔 경우 이 단계를 생략하고 해당 경로를 그대로 써도 된다.

---

## Step 2. visual teacher 생성

### 목적

- visual viseme teacher를 train-only landmark subset으로 다시 만든다.

### 실행

```powershell
.\venv\Scripts\python multimodal_embedding\image_embedding\cluster_landmark_moco_overfit_with_only_trainsets.py
```

### 출력

- `data/processed/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets`

핵심 산출물:

- `final_all_labels.npy`
- `final_all_embeds.npy`

---

## Step 3. ROI autoencoder 학습

### 목적

- RGB ROI를 latent로 encode/decode하는 backbone을 학습한다.
- Stage 2에서 decoder와 visual encoder를 재사용한다.

### 실행

```powershell
.\venv\Scripts\python multimodal_embedding\train_rgb_roi_autoencoder.py `
  --teacher-label-path data/processed/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/final_all_labels.npy `
  --teacher-embed-path data/processed/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/final_all_embeds.npy `
  --ckpt-dir checkpoints/roi_rgb_ae_v1_with_only_trainsets `
  --preview-dir outputs/roi_rgb_ae_v1_with_only_trainsets
```

### 출력

- checkpoint:
  - `checkpoints/roi_rgb_ae_v1_with_only_trainsets/checkpoint_best.pth`
- preview:
  - `outputs/roi_rgb_ae_v1_with_only_trainsets`

---

## Step 4. Stage 1 학습: `audio -> geometry`

### 목적

- audio feature sequence로부터 `landmark + teeth` geometry를 예측한다.

### 현재 특징

- sequence GRU
- PCA geometry target
- GT smoothing
- clip offset correction
- aperture / width / roundness / outer-lip loss 포함

### 실행

```powershell
.\venv\Scripts\python multimodal_embedding\train_audio_to_landmark_teeth.py `
  --teacher-label-path data/processed/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/final_all_labels.npy `
  --teacher-embed-path data/processed/moco_landmark_out_teeth_overfit_k_64_with_only_trainsets/final_all_embeds.npy `
  --ckpt-dir checkpoints/audio_to_landmark_teeth_v3_roundness_with_only_trainsets `
  --preview-dir outputs/audio_to_landmark_teeth_v3_roundness_with_only_trainsets
```

### 출력

- checkpoint:
  - `checkpoints/audio_to_landmark_teeth_v3_roundness_with_only_trainsets/checkpoint_best.pth`
- preview / metrics:
  - `outputs/audio_to_landmark_teeth_v3_roundness_with_only_trainsets`

### 먼저 확인할 것

- geometry preview
- `test_metrics.json`
- 이후 inference에서 `gt_vs_pred_geometry_with_audio.mp4`

Stage 1 geometry가 아직 무너지면 Stage 2를 다시 학습해도 효과가 제한적이다.

---

## Step 5. Stage 2 학습: `geometry + reference ROI -> RGB ROI`

### 목적

- geometry를 reference-conditioned RGB ROI로 렌더링한다.

### 실행

```powershell
.\venv\Scripts\python multimodal_embedding\train_landmark_ref_to_rgb_roi.py `
  --roi-ae-checkpoint checkpoints/roi_rgb_ae_v1_with_only_trainsets/checkpoint_best.pth `
  --ckpt-dir checkpoints/landmark_ref_to_rgb_roi_v2_temporal_with_only_trainsets `
  --preview-dir outputs/landmark_ref_to_rgb_roi_v2_temporal_with_only_trainsets
```

### 출력

- checkpoint:
  - `checkpoints/landmark_ref_to_rgb_roi_v2_temporal_with_only_trainsets/checkpoint_best.pth`
- preview:
  - `outputs/landmark_ref_to_rgb_roi_v2_temporal_with_only_trainsets`

### 주의

Stage 2는 renderer다. geometry가 틀리면 Stage 2가 semantic을 복구하지 못한다.

따라서 다음 경우에만 재학습 의미가 크다.

- Stage 1 geometry가 꽤 맞고
- RGB ROI만 blur / flicker가 남는 경우

---

## Step 6. Inference

### 목적

- audio feature 하나를 넣고
- geometry sequence와 RGB ROI sequence를 생성한다.

### 실행

```powershell
.\venv\Scripts\python multimodal_embedding\infer_audio_landmark_ref_to_rgb_roi.py `
  --audio-feature-path data/processed/features_layer6/P5_16khz/P5_56_c.npy `
  --geometry-checkpoint-path checkpoints/audio_to_landmark_teeth_v3_roundness_with_only_trainsets/checkpoint_best.pth `
  --roi-checkpoint-path checkpoints/landmark_ref_to_rgb_roi_v2_temporal_with_only_trainsets/checkpoint_best.pth `
  --gt-video-root gt_videoclip `
  --out-dir outputs/audio_landmark_ref_to_rgb_infer_v3_roundness/P5_56
```

### inference 출력

핵심 파일:

- `pred_geometry_sequence.npy`
- `pred_sequence.npy`
- `P5_56_pred_with_audio.mp4`
- `P5_56_geometry_with_audio.mp4`
- `P5_56_gt_geometry_with_audio.mp4`
- `P5_56_gt_vs_pred_geometry_with_audio.mp4`
- `P5_56_gt_full_compare_with_audio.mp4`

### 어떤 파일을 먼저 봐야 하나

1. `*_gt_vs_pred_geometry_with_audio.mp4`
- Stage 1 geometry quality 확인

2. `*_gt_full_compare_with_audio.mp4`
- GT full video와 sync/동작 비교

3. `*_pred_with_audio.mp4`
- 최종 mouth ROI 생성 품질 확인

---

## 5. 한 번에 전체 재학습하고 싶을 때

all-in-one wrapper:

- `multimodal_embedding/retrain_with_only_trainsets.py`

실행:

```powershell
.\venv\Scripts\python multimodal_embedding\retrain_with_only_trainsets.py
```

이 스크립트는 아래를 순서대로 실행한다.

1. `prepare_subset`
2. `visual_teacher`
3. `cross_modal`
4. `roi_ae`
5. `audio_to_geometry`
6. `geometry_to_rgb`

주의:

- 파일 수가 많아서 subset materialization이 오래 걸릴 수 있다.
- 실험 제어는 개별 실행이 더 낫고, 재현성은 wrapper가 더 편하다.

---

## 6. 현재 무엇이 필수이고 무엇이 선택인가

### 최종 reconstruction에 필수

- `cluster_landmark_moco_overfit_with_only_trainsets.py`
- `train_rgb_roi_autoencoder.py`
- `train_audio_to_landmark_teeth.py`
- `train_landmark_ref_to_rgb_roi.py`
- `infer_audio_landmark_ref_to_rgb_roi.py`

### 선택적

- `train_cluster_v8_viseme_teacher.py`
- `visualize_cross_modal_cluster_v7.py`

이 둘은 viseme latent 연구/시각화용이다. 최종 RGB reconstruction inference에는 직접 필수는 아니다.

---

## 7. 현재 기준 권장 실행 시나리오

### 시나리오 A. 처음부터 새로

1. `cluster_landmark_moco_overfit_with_only_trainsets.py`
2. `train_rgb_roi_autoencoder.py`
3. `train_audio_to_landmark_teeth.py`
4. `train_landmark_ref_to_rgb_roi.py`
5. `infer_audio_landmark_ref_to_rgb_roi.py`

### 시나리오 B. geometry만 다시 실험

1. `train_audio_to_landmark_teeth.py`
2. `infer_audio_landmark_ref_to_rgb_roi.py`

### 시나리오 C. geometry는 괜찮고 RGB만 다시

1. `train_landmark_ref_to_rgb_roi.py`
2. `infer_audio_landmark_ref_to_rgb_roi.py`

---

## 8. 현재 기준으로 보지 말아야 할 것

다음 스크립트는 현재 최종 운영 경로가 아니다.

- `train_audio_to_rgb_roi.py`
- `infer_audio_to_rgb_roi.py`

이들은 direct baseline 확인용으로만 보는 것이 맞다.

---

## 9. 요약

현재 코드 기준으로 **실제로 training과 inference까지 가는 메인 스크립트는 아래 5개**다.

1. `multimodal_embedding/image_embedding/cluster_landmark_moco_overfit_with_only_trainsets.py`
2. `multimodal_embedding/train_rgb_roi_autoencoder.py`
3. `multimodal_embedding/train_audio_to_landmark_teeth.py`
4. `multimodal_embedding/train_landmark_ref_to_rgb_roi.py`
5. `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`

지금 가장 중요한 기준은:

- Stage 1 geometry가 맞는가
- 그 다음에 Stage 2 RGB가 예쁘게 나오는가

즉 실행 순서는 항상 **geometry를 먼저 확인하고 RGB를 본다**가 맞다.
