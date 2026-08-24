# 현재 아키텍처 설명

## 1. 목표

현재 파이프라인의 목표는 다음과 같습니다.

- 오디오와 시각적 발음 정보 사이에 공유 표현 공간을 학습한다.
- 오디오만으로 mouth ROI를 생성한다.
- 구조를 너무 복잡하게 만들지 않으면서 lipsync, semantic 정확도, temporal stability를 개선한다.

현재 운영 중인 최종 추론 경로는 direct `audio -> RGB`가 아닙니다.

현재 경로는 다음과 같습니다.

`audio feature -> geometry(landmark + teeth) -> reference-conditioned RGB ROI`

여기서 핵심은 다음 두 가지를 분리하는 것입니다.

- 발음과 관련된 동작 정보: geometry
- 사람 고유의 색, 입술 질감, 피부색, 치아 appearance: reference ROI

---

## 2. 전체 구조

현재 시스템은 크게 두 층으로 나뉩니다.

1. 표현 학습 / 클러스터링 층
2. 재구성 / 추론 층

### 2.1 표현 학습 / 클러스터링 층

이 층의 목적은 viseme 친화적인 latent space를 만드는 것입니다.

주요 역할은 다음과 같습니다.

- visual landmark 기반 MoCo 학습
- viseme pseudo-label 생성
- audio embedding과 visual viseme space 정렬

주요 파일:

- `multimodal_embedding/image_embedding/cluster_landmark_moco_overfit.py`
- `multimodal_embedding/image_embedding/cluster_landmark_moco_overfit_actual_views.py`
- `multimodal_embedding/train_cluster_v8_viseme_teacher.py`
- `multimodal_embedding/visualize_cross_modal_cluster_v7.py`

주요 산출물:

- `data/processed/moco_landmark_out_teeth_overfit_k_64/final_all_labels.npy`
- `data/processed/moco_landmark_out_teeth_overfit_k_64/final_all_embeds.npy`

의미:

- `final_all_labels.npy`: pseudo-viseme cluster id
- `final_all_embeds.npy`: visual teacher embedding

이 층은 reconstruction을 직접 수행하지 않습니다. 이 층은 발음 구조를 정리한 teacher를 제공하는 역할입니다.

### 2.2 재구성 / 추론 층

이 층이 실제 mouth ROI 생성 경로입니다.

현재 구조는 2-stage입니다.

#### Stage 1

`audio -> 81D geometry`

geometry 정의:

- 앞 `80`차원: mouth landmark 좌표
- 마지막 `1`차원: teeth score

#### Stage 2

`geometry + reference ROI -> RGB ROI`

즉 Stage 1은 입 모양을 예측하고, Stage 2는 그 입 모양을 RGB 이미지로 렌더링합니다.

주요 파일:

- `multimodal_embedding/geometry_roi_models.py`
- `multimodal_embedding/train_audio_to_landmark_teeth.py`
- `multimodal_embedding/train_landmark_ref_to_rgb_roi.py`
- `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`

---

## 3. 데이터 의존성

현재 파이프라인은 다음 데이터를 사용합니다.

### 3.1 Audio Feature

경로:

- `data/processed/features_layer6`

형식:

- clip 단위 `.npy`
- 예: `data/processed/features_layer6/P1_16khz/P1_1_c.npy`

shape 예시:

- `(T, 768)`

중요:

- 이 입력은 raw wav가 아닙니다.
- wav2vec2 layer-6 feature를 미리 추출한 결과입니다.

관련 스크립트:

- `scripts/wav2npy_layer6.py`

### 3.2 Geometry Ground Truth

경로:

- `data/processed/landmarks_final_fix`

형식:

- frame-level `.npy`
- 차원: `81`

정의:

- `0:80`: mouth landmark coordinate
- `80`: teeth score

이 값은 Stage 1 학습의 정답이며, Stage 2 학습 시에는 geometry 입력으로도 사용됩니다.

### 3.3 RGB ROI Ground Truth

경로:

- `data/processed/Image`

형식:

- frame-level ROI image
- 예: `data/processed/Image/P1_roi/P1_1_f0.jpg`

이 데이터가 최종 RGB reconstruction target입니다.

### 3.4 GT Video

경로:

- `gt_videoclip`

예:

- `gt_videoclip/P1_001.mp4`

이 데이터는 학습 입력이 아니라 비교와 sync 점검용입니다.

중요:

- ROI-only compare는 preprocessing 과정에서 frame skip이 있을 수 있습니다.
- sync 평가는 가급적 GT full video compare를 기준으로 보는 것이 맞습니다.

### 3.5 Train / Val / Test Split

기본 split 파일:

- `data/splits/roi_av_clip_split_v1.json`

현재 split은 clip-disjoint 방식입니다. 즉 같은 clip은 train, val, test 중 하나에만 속합니다.

이 split은 다음 스크립트들이 공유합니다.

- `train_rgb_roi_autoencoder.py`
- `train_audio_to_landmark_teeth.py`
- `train_landmark_ref_to_rgb_roi.py`
- `train_audio_to_rgb_roi.py`

---

## 4. 현재 모델 구성요소

### 4.1 AudioGeometrySequenceRegressor

파일:

- `multimodal_embedding/geometry_roi_models.py`

역할:

- 입력: audio sequence에서 만든 local context window sequence
- 출력:
  - audio latent sequence
  - predicted geometry sequence
  - viseme logits

현재 방식:

- framewise MLP가 아니라 sequence GRU regressor
- 한 시점의 audio feature만 보는 것이 아니라, 주변 context와 시간축 변화를 함께 본다.
- frame별로 `81D geometry`를 예측한다.

이 모델이 semantic accuracy와 lipsync 정확도의 핵심입니다.

### 4.2 GeometryRefToLatent

파일:

- `multimodal_embedding/geometry_roi_models.py`

역할:

- 입력:
  - `z_ref`: reference ROI에서 뽑은 latent
  - `geometry`: predicted or GT geometry vector
- 출력:
  - geometry-conditioned latent

해석:

- reference ROI는 appearance anchor를 제공한다.
- geometry는 motion / articulation signal을 제공한다.
- 두 정보를 합쳐 ROI decoder가 사용할 latent를 만든다.

### 4.3 LipAE

파일:

- `src/models/Mapping_network.py`

역할:

- encoder: image -> latent
- decoder: latent -> RGB image

현재 사용 방식:

- ROI autoencoder backbone
- Stage 2 decoder
- reference ROI latent 추출 encoder

현재 decoder는 `96x96` RGB 복원 기준입니다.

---

## 5. 현재 학습 파이프라인

현재 파이프라인은 아래 순서로 동작합니다.

### Step A. Visual Teacher / Cross-Modal Space

목적:

- viseme 중심 teacher space 생성
- audio embedding과 visual embedding을 viseme 수준에서 정렬

주요 스크립트:

- `multimodal_embedding/train_cluster_v8_viseme_teacher.py`
- `multimodal_embedding/visualize_cross_modal_cluster_v7.py`

이 단계의 의미:

- exact frame-level alignment를 강하게 학습하는 단계는 아님
- viseme-level semantic structure를 학습하는 단계임

즉 이 단계만으로 stable RGB reconstruction이 되지는 않습니다.

### Step B. ROI Autoencoder

목적:

- latent가 RGB mouth ROI를 복원할 수 있게 만든다.

주요 스크립트:

- `multimodal_embedding/train_rgb_roi_autoencoder.py`

출력:

- Stage 2에서 재사용하는 ROI AE checkpoint

이 단계는 reconstruction backbone을 학습하는 단계입니다.

### Step C. Audio to Geometry

목적:

- audio feature sequence로부터 mouth geometry를 예측한다.

주요 스크립트:

- `multimodal_embedding/train_audio_to_landmark_teeth.py`

현재 v2 기준 특징:

- sequence GRU 사용
- viseme supervision 사용
- articulation-aware loss 사용
- temporal geometry loss 사용

현재 주요 loss:

- coordinate loss
- teeth loss
- teacher latent alignment
- viseme classification loss
- aperture loss
- width loss
- velocity loss
- acceleration loss

의미:

- 단순히 좌표 숫자만 맞추는 것이 아니라
- 발음적으로 중요한 입의 열림/닫힘과 시간적 변화까지 맞추려는 단계입니다.

중요:

- 이 단계의 출력 품질이 최종 lipsync 품질을 거의 결정합니다.
- Stage 2는 이 geometry를 받아서 이미지를 만들 뿐, 틀린 geometry를 semantic하게 복구하지는 못합니다.

### Step D. Geometry + Reference to RGB ROI

목적:

- geometry와 reference ROI를 이용해서 RGB ROI를 복원한다.

주요 스크립트:

- `multimodal_embedding/train_landmark_ref_to_rgb_roi.py`

현재 주요 loss:

- RGB L1
- RGB MSE
- latent consistency
- anchor reconstruction
- edge loss
- temporal delta loss

현재 방식:

- sequence window 기반 학습
- edge loss로 blur 완화
- temporal delta loss로 frame-to-frame consistency 보강

중요:

- Stage 2는 appearance를 안정화하고 geometry를 RGB로 번역하는 역할이다.
- geometry가 흔들리면 Stage 2 출력도 흔들린다.

---

## 6. 추론 파이프라인

메인 스크립트:

- `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`

입력:

- audio feature `.npy`
- Stage 1 checkpoint
- Stage 2 checkpoint
- optional reference ROI

추론 절차:

1. audio feature path에서 clip id를 해석한다.
2. audio feature sequence를 로드한다.
3. Stage 1로 geometry sequence를 예측한다.
4. 필요하면 geometry smoothing을 적용한다.
5. reference ROI를 encoder로 latent화한다.
6. geometry + reference latent를 합쳐 RGB ROI를 frame sequence로 복원한다.
7. frame, `.npy`, mp4, compare video를 저장한다.
8. GT video가 있으면 GT video audio를 우선 사용해서 mux한다.

대표 출력:

- `pred_geometry_sequence.npy`
- `pred_sequence.npy`
- `*_pred.mp4`
- `*_compare.mp4`
- `*_gt_full_compare_with_audio.mp4`

---

## 7. Reference ROI의 의미

reference ROI는 같은 clip 또는 같은 identity에서 고정으로 제공하는 mouth ROI 한 장입니다.

역할:

- 입술 색
- 피부색
- 치아 appearance
- 조명 / texture bias

를 고정하는 anchor 역할을 합니다.

즉 현재 구조는 다음과 같이 역할을 분리합니다.

- audio: 움직임을 설명
- geometry: 입 모양을 표현
- reference ROI: appearance를 고정

이 설계를 쓰는 이유는 direct `audio -> RGB`에서 다음 문제가 심했기 때문입니다.

- appearance flicker
- blur
- frame마다 입술색, 피부색이 흔들리는 현상

---

## 8. Ground Truth가 어디에 사용되는가

### 8.1 Stage 1 학습

GT geometry를 직접 사용합니다.

즉 다음 정보를 정답으로 사용합니다.

- landmark 좌표
- teeth score
- 입 벌어짐 정도
- 입 폭
- 시간에 따른 geometry 변화량

### 8.2 Stage 2 학습

GT geometry를 입력으로 사용합니다.

즉 학습 시 Stage 2는 다음 입력을 받습니다.

- GT geometry
- reference ROI

그리고 GT RGB ROI를 복원하도록 학습됩니다.

### 8.3 Inference

GT geometry는 사용하지 않습니다.

추론 시 Stage 2는 Stage 1이 예측한 geometry를 입력으로 받습니다.

즉 현재 구조에는 train-inference mismatch가 있습니다.

- train 시 Stage 2 입력: clean GT geometry
- inference 시 Stage 2 입력: noisy predicted geometry

이 mismatch는 최종 품질 저하의 중요한 원인 중 하나입니다.

---

## 9. 왜 direct audio-to-RGB를 버리고 geometry bottleneck을 쓰는가

기존 direct path는 다음과 같았습니다.

`audio -> latent -> RGB ROI`

이 구조의 장점은 단순하다는 점입니다. 하지만 실제 결과는 다음 문제가 컸습니다.

- 입술색과 피부색이 프레임마다 흔들림
- reconstruction이 흐림
- lipsync가 안정적이지 않음
- 왜 틀렸는지 해석하기 어려움

geometry bottleneck 구조는 다음으로 바뀝니다.

`audio -> geometry -> reference-conditioned RGB`

이 구조의 장점은 다음과 같습니다.

- articulation과 appearance를 분리할 수 있음
- 문제 원인을 Stage 1과 Stage 2로 나눠서 볼 수 있음
- reference ROI로 appearance를 고정할 수 있음
- semantic mismatch와 blur를 서로 다른 단계에서 따로 개선할 수 있음

즉 현재 구조는 direct audio-to-RGB보다 훨씬 해석 가능하고 디버깅 가능성이 높은 구조입니다.

---

## 10. 현재 알려진 한계

### 10.1 View / Angle 정보가 없다

현재 geometry target은 mouth-centered 81D입니다.

이 안에는 다음 정보가 없습니다.

- head pose
- camera view
- face orientation code

결과:

- 출력 view가 reference-driven 하거나 평균화됨
- GT clip의 정확한 angle을 재현할 수 없음

즉 현재 구조는 strict하게 말하면 talking head reenactment가 아니라 mouth ROI generation에 가깝습니다.

### 10.2 Stage 1이 여전히 가장 중요하고 가장 어렵다

v2에서 temporal / viseme / articulation supervision을 넣었지만, 아직도 최종 semantic 품질은 Stage 1 품질에 크게 좌우됩니다.

문제:

- geometry jitter가 남을 수 있음
- 발음 timing mismatch가 남을 수 있음
- audio-video alignment 오차가 있으면 geometry 예측 상한이 낮아짐

### 10.3 Stage 2 sharpness 한계

현재 decoder는 여전히 다음 한계가 있습니다.

- low resolution `96x96`
- transpose-conv 기반
- pixel loss 비중이 큼

결과:

- output이 soft하거나 blurry할 수 있음
- lip edge, teeth boundary가 충분히 선명하지 않을 수 있음

### 10.4 ROI-only compare는 sync 평가에 한계가 있다

preprocessing에서 frame skip이 발생했으면 ROI GT frame 수가 full GT video frame 수와 다를 수 있습니다.

따라서 sync 평가는 다음 기준을 우선 사용해야 합니다.

- `*_gt_full_compare_with_audio.mp4`

---

## 11. 현재 시스템의 가장 정확한 정의

현재 시스템은 full talking-head renderer라고 보기 어렵습니다.

현재 가장 정확한 표현은 다음입니다.

`audio-conditioned, reference-appearance mouth ROI generator`

구체적으로는 다음 성격을 갖습니다.

- viseme-oriented shared representation 사용
- geometry bottleneck 사용
- reference-conditioned RGB decoder 사용
- mouth ROI 중심 생성기

---

## 12. 앞으로의 개선 우선순위

### Priority 1. Stage 1 semantic accuracy 강화

현재 가장 큰 병목은 Stage 1입니다.

개선 후보:

- audio-video alignment 보정
- viseme supervision 강화
- articulation weighting 개선
- 더 큰 temporal model
- better context design

기대 효과:

- lipsync timing 개선
- mouth opening / closure 정확도 개선
- viseme confusion 감소

### Priority 2. View / Pose conditioning 추가

만약 목표가 GT clip angle 유지라면 다음이 추가되어야 합니다.

- pose code
- camera/view code
- head orientation signal

기대 효과:

- reference-driven 평균 view에서 벗어남
- clip의 시점 정보를 더 보존할 수 있음

### Priority 3. Sharpness 개선

후보:

- perceptual loss
- stronger decoder
- higher resolution output
- reference skip feature

기대 효과:

- blur 감소
- lip edge와 치아 경계 품질 향상

### Priority 4. Stage 2의 train-inference mismatch 줄이기

현재 Stage 2는 GT geometry로 학습하지만 inference에서는 predicted geometry를 사용합니다.

이 mismatch를 줄이는 방법:

- scheduled sampling 형태의 noisy geometry training
- predicted geometry를 섞어 Stage 2를 학습
- end-to-end fine-tuning 일부 도입

기대 효과:

- inference robustness 향상
- geometry noise에 덜 민감한 decoder 학습

---

## 13. 주요 파일 요약

### 표현 학습 / 클러스터링

- `multimodal_embedding/image_embedding/cluster_landmark_moco_overfit.py`
- `multimodal_embedding/image_embedding/cluster_landmark_moco_overfit_actual_views.py`
- `multimodal_embedding/train_cluster_v8_viseme_teacher.py`
- `multimodal_embedding/visualize_cross_modal_cluster_v7.py`

### 재구성

- `multimodal_embedding/geometry_roi_models.py`
- `multimodal_embedding/train_audio_to_landmark_teeth.py`
- `multimodal_embedding/train_landmark_ref_to_rgb_roi.py`
- `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`

### 공용 유틸

- `multimodal_embedding/roi_av_utils.py`
- `src/models/Mapping_network.py`

### 보조 스크립트

- `multimodal_embedding/train_rgb_roi_autoencoder.py`
- `scripts/wav2npy_layer6.py`

---

## 14. 한 줄 요약

현재 아키텍처는 다음과 같습니다.

`audio feature -> geometry(landmark + teeth) -> reference-conditioned latent -> RGB mouth ROI`

그리고 현재 남아 있는 핵심 과제는 다음 세 가지입니다.

- view를 명시적으로 제어하지 못함
- Stage 1 geometry 품질이 아직 충분하지 않음
- Stage 2 sharpness와 temporal robustness가 더 필요함
