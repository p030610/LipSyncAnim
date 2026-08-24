# Research Note: Audio-Driven Mouth ROI Reconstruction Pipeline

## 1. 연구 목적

본 프로젝트의 목표는 다음과 같다.

1. 오디오로부터 입 모양의 의미론적 변화(articulation)를 안정적으로 추정한다.
2. 추정된 입 모양과 기준 얼굴 appearance를 결합하여 RGB mouth ROI를 복원한다.
3. 최종적으로는 `reference-conditioned dubbing` 시나리오에 적합한 입술 동기화 출력을 만든다.

중요한 점은 본 문제가 `strict audio-only face generation`이 아니라는 점이다. 현재 목표는 다음과 같은 조건부 생성 문제로 정의하는 것이 정확하다.

`audio-conditioned, reference-appearance mouth ROI generation`

즉, 오디오는 motion source이고, reference image는 identity/appearance source이다.

---

## 2. 전체 아키텍처 개요

현재 파이프라인은 크게 네 개 층위로 나뉜다.

1. visual teacher 학습
2. cross-modal shared space 정렬
3. Stage 1: `audio -> geometry`
4. Stage 2: `geometry + reference ROI -> RGB ROI`

핵심 아이디어는 다음과 같다.

- audio가 직접 RGB를 생성하게 하면 appearance와 motion이 latent 하나에 뒤섞여 불안정해진다.
- 따라서 먼저 audio에서 articulation에 해당하는 저차 구조를 geometry 형태로 예측한다.
- 그 다음 별도의 renderer가 reference ROI의 appearance를 유지하면서 geometry를 RGB mouth ROI로 변환한다.

이 구조는 motion과 appearance를 분리한다는 점에서 direct audio-to-RGB보다 이론적으로 더 타당하다.

---

## 3. visual teacher 및 cross-modal 정렬 단계

### 3.1 visual teacher의 목적

visual teacher는 mouth landmark 기반의 self-supervised / clustering 결과를 통해 `viseme-like latent structure`를 제공한다.

관련 파일:

- `multimodal_embedding/image_embedding/cluster_landmark_moco_overfit.py`
- `multimodal_embedding/train_cluster_v8_viseme_teacher.py`
- `multimodal_embedding/visualize_cross_modal_cluster_v7.py`

주요 산출물:

- `final_all_labels.npy`
- `final_all_embeds.npy`

이 teacher의 역할은 두 가지였다.

1. visual mouth geometry 공간을 viseme 단위로 정리한다.
2. audio embedding을 이 viseme-friendly latent space 쪽으로 약하게 정렬한다.

### 3.2 관찰된 장점과 한계

장점:

- viseme label 단위 centroid alignment는 비교적 잘 형성되었다.
- audio와 visual이 viseme class 수준에서는 같은 공간으로 모였다.

한계:

- exact frame-level alignment는 약했다.
- 즉, `same viseme`은 가깝지만 `same frame`까지 정확하게 정렬되지는 않았다.

이 결과는 이후 reconstruction 파이프라인 설계에 중요한 시사점을 주었다. shared latent만으로는 곧바로 정확한 RGB를 복원하기 어렵고, 별도의 geometry bottleneck이 필요하다는 결론으로 이어졌다.

---

## 4. 초기 시도 1: direct audio -> RGB ROI

관련 파일:

- `multimodal_embedding/train_rgb_roi_autoencoder.py`
- `multimodal_embedding/train_audio_to_rgb_roi.py`
- `multimodal_embedding/infer_audio_to_rgb_roi.py`

구조:

`audio -> latent -> RGB ROI`

### 4.1 이 접근을 시도한 이유

가장 단순한 baseline이기 때문이다. 오디오에서 직접 RGB mouth ROI를 복원하도록 하면 end-to-end 경로가 짧고 구현이 단순하다.

### 4.2 관찰된 문제

그러나 실제 결과는 다음과 같은 구조적 문제를 보였다.

1. appearance flicker
2. blur
3. temporal inconsistency
4. mouth motion과 appearance가 latent 하나에 얽혀 불안정

### 4.3 이론적 해석

audio는 articulation 정보는 강하게 제공하지만, lip color / skin tone / teeth texture / illumination 같은 appearance 정보는 제공하지 않는다. 그런데 direct audio-to-RGB 구조는 이 둘을 동일 latent에서 동시에 설명하려고 한다. 이 경우 학습은 다음 두 목적 사이에서 불안정해진다.

- motion fidelity
- appearance fidelity

이론적으로 이는 ill-posed problem에 가깝다. 따라서 appearance anchor를 분리하지 않은 direct mapping은 reference-conditioned dubbing 문제에는 적합하지 않다고 판단했다.

---

## 5. geometry bottleneck v1

관련 파일:

- `multimodal_embedding/train_audio_to_landmark_teeth.py`
- `multimodal_embedding/train_landmark_ref_to_rgb_roi.py`
- `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`
- `multimodal_embedding/geometry_roi_models.py`

구조:

`audio -> landmark/teeth(81D) -> reference ROI conditioned RGB ROI`

여기서 `81D`는 다음을 의미한다.

- `80D`: mouth landmark `40 x 2`
- `1D`: teeth score

### 5.1 이 구조를 도입한 이유

direct audio-to-RGB의 핵심 문제는 motion과 appearance가 섞인다는 점이었다. 이를 해결하기 위해 다음의 factorization을 도입했다.

- Stage 1: audio가 articulation만 설명
- Stage 2: reference ROI가 appearance만 설명

즉 geometry bottleneck은 `motion code`의 역할을 한다.

### 5.2 기대한 효과

1. 오디오가 입 모양 변화만 책임지게 함
2. reference ROI가 identity / color / texture를 안정적으로 제공
3. Stage 2가 geometry만 입력받아 rendering하도록 분리

### 5.3 실제로 나타난 문제

이 구조는 direct audio-to-RGB보다 확실히 더 타당했지만, Stage 1 geometry 자체가 충분히 좋지 않았다.

관찰된 문제:

- opening magnitude 오류
- contour shape 오류
- geometry jitter
- semantic mismatch

즉 Stage 2 이전 단계에서 이미 articulation representation이 무너지고 있었다.

---

## 6. opening magnitude와 contour shape 문제의 정의

Stage 1 분석을 위해 geometry 오류를 두 축으로 분리했다.

### 6.1 opening magnitude 문제

정의:

- 입을 얼마나 열고 닫는가의 양적 오류

예시:

- 닫혀야 할 frame이 닫히지 않음
- 크게 벌어져야 할 모음이 충분히 벌어지지 않음
- teeth exposure가 약하거나 과도함

관련 지표:

- aperture
- teeth score

구현 디테일:

- 현재 geometry는 `40 x 2 + teeth` 구조이며, 코드상 `20:40` 구간을 inner lip으로 본다.
- Stage 1에서 사용하는 opening magnitude proxy는 inner lip의 `y` 좌표 범위이다.
- 구현상 다음과 같이 계산한다.

```text
pts = geometry[:80].reshape(40, 2)
inner_y = pts[20:40, 1]
aperture = max(inner_y) - min(inner_y)
```

- 학습 시에는 predicted geometry와 GT geometry 각각에 대해 이 aperture를 계산한 뒤 `SmoothL1`로 맞춘다.

수식으로 쓰면:

```text
A(g) = max_y(g_inner) - min_y(g_inner)
L_aperture = SmoothL1(A(g_pred), A(g_gt))
```

이 loss를 넣는 이유는 단순 coordinate regression만으로는 다음 현상이 자주 나타나기 때문이다.

- 전체 좌표는 평균적으로 비슷하지만 실제 입 벌어짐 크기는 틀림
- 닫혀야 할 프레임이 덜 닫힘
- 크게 벌어져야 할 모음이 과도하게 평균화됨

즉 aperture loss는 `opening magnitude`를 직접 관측 가능한 scalar로 분리해서 제약하는 역할을 한다.

### 6.2 contour shape 문제

정의:

- 입술 윤곽선의 형태적 오류

예시:

- lip corner 위치가 이상함
- upper/lower lip shape가 찌그러짐
- rounded vowel이 충분히 둥글지 않음
- spread vowel이 옆으로 퍼지지 않음

관련 지표:

- full landmark coordinate
- width
- outer lip contour geometry

이 구분은 중요하다. aperture만 맞는 geometry는 입이 열고 닫히는 타이밍만 맞을 수 있지만, 실제 발음별 shape distinction은 contour에서 결정된다.

---

## 7. geometry visualization 및 디버깅 기능 확장

geometry 병목을 정확히 보기 위해 inference 디버깅 출력을 크게 늘렸다.

관련 파일:

- `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`

추가한 출력:

- `pred_geometry_sequence.npy`
- `geometry_frames/`
- `gt_geometry_frames/`
- `gt_vs_pred_geometry_frames/`
- `*_geometry.mp4`
- `*_gt_geometry.mp4`
- `*_gt_vs_pred_geometry.mp4`
- 각 mp4의 `*_with_audio.mp4`

### 7.1 왜 필요한가

RGB 결과만 보면 Stage 1 문제와 Stage 2 문제를 분리하기 어렵다. geometry compare를 따로 보면 다음이 가능하다.

- Stage 1이 어디서 틀리는지 직접 확인
- timing / opening / contour 문제를 분해
- Stage 2 재학습이 의미 있는지 판단

### 7.2 contour rendering 수정 이유

처음에는 40점을 단순히 배열 순서대로 연결했으나, 현재 geometry ordering은 contour traversal 순서를 보장하지 않았다. 그래서 선이 임의로 꼬여 보였다.

수정:

- outer contour: point set의 convex hull
- inner contour: outer hull 제외점의 convex hull

표시 색:

- outer lip: yellow
- inner lip: green

이는 exact legacy topology 복원은 아니지만, 현재 point cloud를 시각적으로 안정적으로 이해하기 위한 디버깅 렌더링으로 더 적합하다.

추가로 geometry 영상에는 `GT Geometry`, `Pred Geometry` 레이블을 오버레이해 어떤 패널이 무엇인지 즉시 알 수 있도록 했다.

---

## 8. train-only teacher artifact 관리

evaluation leakage를 줄이기 위해 teacher artifact를 train split 기준으로 별도 관리하도록 변경했다.

관련 파일:

- `multimodal_embedding/export_train_only_teacher_artifacts.py`
- `multimodal_embedding/retrain_with_only_trainsets.py`
- `multimodal_embedding/roi_av_utils.py`

핵심:

- 기존 full-data teacher는 test clip 정보를 간접 포함할 수 있다.
- reference ROI conditioning은 deployment 조건과 맞으면 leak로 볼 필요가 없지만,
- teacher artifact는 train-only로 분리하는 편이 엄밀하다.

따라서 suffix 기반 경로를 도입했다.

예:

- `*_with_only_trainsets`

이 변경은 reconstruction 평가를 더 엄밀하게 만들기 위한 조치였다.

---

## 9. Stage 1 개선 시도: sequence model, semantic loss, temporal loss

Stage 1이 병목이라고 판단한 뒤, 기존 framewise geometry 회귀기를 sequence model로 바꾸었다.

관련 파일:

- `multimodal_embedding/train_audio_to_landmark_teeth.py`
- `multimodal_embedding/geometry_roi_models.py`

주요 변경:

1. `AudioGeometrySequenceRegressor` 도입
2. bidirectional GRU 사용
3. viseme classification head 추가
4. aperture / width / velocity / acceleration loss 추가

### 9.1 기대한 이론적 효과

- sequence context를 통해 coarticulation 반영
- viseme supervision을 통해 semantic structure 강화
- temporal derivative loss로 jitter 감소

### 9.2 관찰된 실패 사례

한 차례 공격적으로 하이퍼를 올렸을 때 geometry가 거의 움직이지 않는 mean-shape collapse가 발생했다.

원인 해석:

- velocity / acceleration / viseme / teacher loss가 너무 강해지면
- 모델은 “움직이지 않는 평균 shape”를 출력하는 편이 전체 손실을 줄이기 쉽다.

이는 sequence regularization의 대표적인 부작용이다. 즉 temporal stability를 과하게 밀면 motion expressiveness가 사라질 수 있다.

그래서 이후 loss 가중치를 다시 낮췄다.

---

## 10. Stage 1 개선 시도: PCA geometry target + GT smoothing + clip offset 보정

이 단계는 현재 핵심 개선 라운드이다.

관련 파일:

- `multimodal_embedding/train_audio_to_landmark_teeth.py`
- `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`

### 10.1 GT smoothing을 도입한 이유

원래 target geometry는 landmark detector 및 teeth estimator의 noise를 포함한다. 만약 이 noisy target을 그대로 raw regression target으로 쓰면, 모델은 articulation이 아니라 target noise까지 학습한다.

따라서 clip 내부 contiguous run 단위로 geometry sequence를 smoothing했다.

적용:

- coordinate smoothing
- teeth smoothing

이론적으로 이는 label denoising 효과를 가진다. 특히 Stage 1처럼 regression 기반 articulation model에서는 target noise가 성능을 크게 깎기 때문에, denoised supervision 자체가 중요한 개선이다.

### 10.2 clip offset 보정을 도입한 이유

기존 frame-to-audio mapping은 고정 `5/3` scale에 크게 의존했다. 그러나 실제 clip마다 small lag가 존재할 수 있다. 이 offset 오차가 있으면 Stage 1은 사실상 잘못 짝지어진 supervision을 본다.

그래서 다음 proxy를 사용해 clip별 lag를 추정했다.

- geometry side: aperture 기반 signal
- audio side: feature norm signal

이 둘의 correlation을 작은 정수 범위에서 탐색해 best lag를 clip마다 저장했다.

의미:

- 고정 매핑의 거친 정렬 오차를 줄임
- 같은 audio window에 더 일관된 geometry를 대응시킴

구현 디테일:

1. 먼저 video frame index를 고정 scale로 audio step에 매핑한다.

```text
base_pos[t] = round(frame_idx[t] * video_to_audio_scale)
```

현재 기본 scale은 `5/3` 이다. 이것은 “대략적인 비율”만 반영한 값이고, clip별 세밀한 lag는 반영하지 못한다.

2. geometry 쪽 proxy signal을 만든다.

- geometry `40 x 2` 중 inner lip의 `y` 범위로 aperture를 계산
- teeth score가 있으면 `0.15 * teeth`를 더해 weak cue로 사용
- 이후 1D smoothing 적용

즉:

```text
geom_signal[t] = aperture[t] + 0.15 * teeth[t]
```

3. audio 쪽 proxy signal을 만든다.

- 각 audio feature vector의 L2 norm을 사용
- 이후 같은 smoothing 적용

즉:

```text
audio_signal[s] = ||audio_feat[s]||_2
```

4. 작은 정수 범위의 offset을 탐색한다.

```text
offset in [-search_radius, ..., +search_radius]
sampled_audio[t] = audio_signal[ clip(base_pos[t] + offset) ]
```

5. 각 offset에 대해 두 종류의 correlation을 계산한다.

- `corr_main`: `geom_signal` 과 `sampled_audio` 의 correlation
- `corr_delta`: `diff(geom_signal)` 과 `diff(sampled_audio)` 의 correlation

최종 score는 다음과 같이 계산한다.

```text
score(offset) = corr_main + 0.35 * corr_delta
```

그리고 score가 가장 큰 offset을 해당 clip의 `clip_audio_offset`으로 저장한다.

이때 `corr_delta`를 섞은 이유는 단순한 절대 크기 유사성만 보는 것이 아니라, “열리고 닫히는 변화 방향”까지 반영하기 위해서다. 즉 signal amplitude만 비슷한 잘못된 offset보다, 시간 변화 패턴이 더 잘 맞는 offset을 선호하도록 설계한 것이다.

### 10.2.1 학습 시 offset이 실제로 쓰이는 위치

중요한 점은 offset이 “학습 이전 preprocessing용 통계”가 아니라, 실제 dataset sampling에 직접 들어간다는 점이다.

Stage 1 dataset은 각 GT frame에 대응하는 audio position을 다음처럼 만든다.

```text
audio_idx = round(frame_idx * video_to_audio_scale + clip_audio_offset)
```

그리고 그 `audio_idx`를 중심으로 local context window를 만들어 모델 입력으로 사용한다.

즉 offset 보정의 실질적 효과는 다음과 같다.

- GT geometry sequence와 audio window sequence의 짝을 더 정확히 맞춤
- 잘못된 supervision pair를 줄임

이것은 Stage 1처럼 regression 기반 모델에서 매우 중요하다. alignment가 어긋나면 모델은 같은 audio에 대해 서로 다른 geometry를 보게 되어 평균 shape 쪽으로 collapse하기 쉽다.

### 10.2.2 추론 시 offset이 실제로 쓰이는 위치

추론에서는 약간 다르게 동작한다.

현재 inference는 audio sequence 전체를 넣고, **audio step마다 geometry를 하나씩 전부 예측**한다. 따라서 geometry 생성 자체에는 offset이 직접 필요하지 않다.

즉:

- `pred_geometry_sequence.npy`는 audio-step time base에서 생성된다.
- 이 단계에서는 `clip_audio_offset`이 geometry prediction network 내부에 다시 들어가지 않는다.

그렇다면 추론에서 offset은 어디에 쓰이는가?

offset은 **GT frame / GT video와 predicted geometry를 맞춰 비교할 때** 사용된다.

예를 들어 GT frame index가 `f`일 때 comparison용 predicted geometry는 다음처럼 고른다.

```text
audio_idx = round(f * video_to_audio_scale + clip_audio_offset)
pred_geometry_for_frame_f = pred_geometry_sequence[audio_idx]
```

즉 inference에서 offset의 역할은:

1. GT ROI frame과 predicted geometry를 더 정확히 매칭
2. GT full video compare에서 video frame과 predicted audio-step 결과를 더 잘 정렬

이다.

정리하면:

- 학습에서는 `clip_audio_offset`이 supervision pair 생성에 직접 들어간다.
- 추론에서는 geometry 생성 그 자체보다, GT와의 비교/정렬 단계에 직접 들어간다.

이 구분을 명확히 해야 한다. 그렇지 않으면 “offset이 inference에서 모델을 바꾸는 것인지”, “단지 evaluation alignment를 바꾸는 것인지”가 혼동되기 쉽다.

### 10.2.3 현재 방식의 한계

현재 clip offset 방식은 pragmatic한 1차 보정이다. 다음 한계가 있다.

1. global clip-level 정수 offset만 추정한다.
- clip 내부의 local timing drift는 반영하지 못한다.

2. audio signal proxy가 feature norm이다.
- 이것은 phonetic content를 완전하게 표현하지 않는다.

3. geometry signal proxy가 aperture 중심이다.
- rounded contour나 protrusion 같은 정보는 약하다.

따라서 현재 방식은 “완전한 A/V alignment 모델”이 아니라, 고정 scale만 쓰는 것보다 더 나은 clip-level correction으로 이해하는 것이 정확하다.

### 10.3 PCA geometry target을 도입한 이유

가장 중요한 구조 변경이다.

기존:

- raw `81D` geometry 직접 회귀

변경 후:

- smoothed train geometry에 PCA fitting
- 모델은 저차 PCA coefficient를 예측
- 이후 raw geometry로 inverse transform

이론적 이유:

1. raw coordinate는 high-dimensional이고 noisy함
2. geometry manifold는 실제로 저차 structure를 가질 가능성이 높음
3. PCA space에서 예측하면 모델이 articulation의 저차 구조를 우선 학습하고, noise 민감도가 낮아짐

즉 이는 regression target reparameterization에 해당한다.

중요한 점:

- loss는 target space에서만 계산하지 않는다.
- decode된 raw geometry에 대해서도 coordinate / aperture / width / temporal loss를 계속 건다.

즉 현재 Stage 1은 다음 구조를 가진다.

`audio -> normalized PCA geometry code -> raw geometry 복원 -> articulation-aware losses`

---

## 11. `"오"` 계열 발음에서의 문제와 roundness 강화

최근 분석에서 `"오"` 같은 rounded vowel이 잘 표현되지 않는 문제가 확인되었다.

### 11.1 왜 `"오"`가 어려운가

`"오"`는 단순 opening magnitude 문제가 아니다. 핵심은 다음 두 가지다.

1. lip rounding
2. lip protrusion

현재 representation은 사실상 2D frontal mouth contour + teeth score이다. 따라서 protrusion은 거의 직접 관측되지 않으며, roundness도 aperture나 width만으로 충분히 설명되지 않는다.

### 11.2 이에 따른 수정

관련 파일:

- `multimodal_embedding/train_audio_to_landmark_teeth.py`

추가한 항:

1. `outer-lip coordinate loss`
   - outer lip 좌표를 별도 항으로 더 강하게 반영

2. `roundness loss`
   - outer lip bounding box의 `height / width` 비율을 맞추는 손실

3. `PCA dim` 상향
   - `24 -> 32`
   - rounded contour variation이 PCA에서 과도하게 눌리지 않게 함

4. smoothing 강도 재조정
   - oversmoothing이 rounded shape를 neutral 쪽으로 밀어버리지 않도록 완화

### 11.3 이론적 해석

aperture loss는 “얼마나 벌어졌는가”를 잘 반영하지만, “어떤 모양으로 벌어졌는가”는 충분히 설명하지 못한다. rounded vowel은 contour compactness / aspect ratio / outer lip geometry가 중요하다. 따라서 별도의 roundness/outer-lip 항을 넣는 것이 맞다.

구현 디테일:

- 현재 코드에서는 `0:20` 구간을 outer lip으로 본다.
- roundness는 outer lip 전체의 bounding box에서 `height / width` 비율로 계산한다.

```text
pts = geometry[:80].reshape(40, 2)
outer = pts[0:20]
outer_w = max(outer[:,0]) - min(outer[:,0])
outer_h = max(outer[:,1]) - min(outer[:,1])
roundness = outer_h / max(outer_w, eps)
```

- 학습에서는 predicted geometry와 GT geometry 각각에 대해 이 값을 계산한 뒤 `SmoothL1`를 적용한다.

수식으로 쓰면:

```text
R(g) = H(g_outer) / max(W(g_outer), eps)
L_roundness = SmoothL1(R(g_pred), R(g_gt))
```

여기서

- `H(g_outer)`는 outer lip bounding box의 세로 길이
- `W(g_outer)`는 outer lip bounding box의 가로 길이

를 의미한다.

의도는 다음과 같다.

- `아`류처럼 단순히 크게 벌어진 입과
- `오/우`류처럼 상대적으로 좁지만 둥글게 모이는 입을

coordinate 평균값이 아니라 contour aspect ratio 차이로 분리하도록 유도하는 것이다.

또한 `outer-lip coordinate loss`를 별도 항으로 추가한 이유는 roundness scalar 하나만으로는 contour 전체 shape를 충분히 제약하지 못하기 때문이다.

즉 현재 Stage 1의 contour 관련 supervision은 두 층으로 구성된다.

1. `L_outer_coord`
   - outer lip point 자체를 직접 맞춤
2. `L_roundness`
   - outer contour의 전역적 aspect ratio를 맞춤

이 둘을 함께 쓰는 이유는 다음과 같다.

- `L_outer_coord`만 쓰면 local point 오차는 줄어들어도 rounded vowel의 전역 shape가 약할 수 있음
- `L_roundness`만 쓰면 전체 비율은 맞아도 실제 corner 위치나 arc shape가 흐려질 수 있음

따라서 현재 loss 설계는 local geometry와 global mouth-shape statistic을 동시에 맞추려는 구조다.

---

## 12. Stage 2의 역할과 한계

관련 파일:

- `multimodal_embedding/train_landmark_ref_to_rgb_roi.py`
- `multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py`

Stage 2는 다음을 한다.

`geometry + reference ROI -> RGB ROI`

### 12.1 Stage 2가 해결할 수 있는 것

- blur 일부 완화
- appearance consistency 개선
- reference-conditioned rendering 안정화

### 12.2 Stage 2가 해결할 수 없는 것

- 잘못된 opening magnitude
- 잘못된 contour shape
- 잘못된 viseme semantics

즉 geometry bottleneck이 무너지면 Stage 2는 그것을 복구할 수 없다. Stage 2는 renderer이지 articulatory predictor가 아니다.

이 점 때문에 현재 연구 우선순위는 일관되게 Stage 1 개선에 두고 있다.

---

## 13. information leakage에 대한 정리

현재 평가에서 구분해야 할 항목은 두 가지다.

### 13.1 reference ROI conditioning

이는 deployment 조건과 일치하면 leak라고 부를 필요가 없다.

최종 시나리오가:

- 원본 얼굴 reference 제공
- 새로운 오디오 입력
- mouth ROI 생성

이라면, reference image 사용은 정상적인 조건 입력이다.

### 13.2 teacher artifact

반면 teacher artifact가 full-data 기준이면 test clip 정보가 간접 반영될 수 있다. 따라서 이는 train-only 관리가 더 엄밀하다.

즉 현재 프로젝트에서 “leak 방지”는 주로 teacher artifact와 split protocol에 관한 문제이고, reference ROI 자체와는 구분해서 다뤄야 한다.

---

## 14. 현재까지의 핵심 결론

지금까지의 시도에서 얻은 결론은 다음과 같다.

1. direct audio-to-RGB는 구조적으로 불안정하다.
2. geometry bottleneck은 올바른 방향이다.
3. 전체 품질의 핵심 병목은 Stage 1 geometry prediction이다.
4. Stage 1 개선은 단순 하이퍼 튜닝보다
   - target denoising
   - alignment correction
   - target reparameterization(PCA)
   - articulatory loss 설계
   에 더 크게 좌우된다.
5. Stage 2 재학습은 Stage 1 geometry가 충분히 좋아진 뒤에야 의미가 크다.

---

## 15. 현재 코드 기준 Stage 1 생성 경로 요약

inference에서 `pred_geometry_sequence.npy`가 만들어지는 경로는 다음과 같다.

1. audio feature sequence 로드
2. context window 생성
3. sequence GRU 통과
4. normalized PCA geometry target 예측
5. target mean/std 복원
6. PCA inverse transform으로 raw geometry 복원
7. optional smoothing
8. `pred_geometry_sequence.npy` 저장

즉 현재 pred geometry는 “raw 좌표를 직접 예측한 값”이 아니라, **저차 target space에서 예측 후 복원된 값**이다.

---

## 16. 현재 한계

현재 파이프라인은 여전히 다음 한계를 가진다.

1. 2D frontal landmark만으로는 lip protrusion 표현 한계가 있다.
2. rounded vowel 같은 경우 contour와 protrusion이 동시에 중요해 어려운 케이스다.
3. GT geometry 자체가 완전히 clean하지 않다.
4. Stage 1과 Stage 2 사이에는 여전히 train/inference mismatch가 남아 있다.
5. exact frame-level audio-visual alignment는 아직 충분히 해결되지 않았다.

---

## 17. 다음 우선순위

현재 가장 합리적인 다음 단계는 다음 순서다.

1. Stage 1 재학습
   - PCA target + GT smoothing + clip offset 보정 + roundness/outer-lip loss
2. `gt_vs_pred_geometry_with_audio.mp4` 기준으로 geometry quality 평가
3. geometry가 좋아졌을 때만 Stage 2 재학습
4. 필요시 더 근본적인 표현 변경 검토
   - PCA dim 재조정
   - canonical target 강화
   - coarse articulatory code + residual geometry 구조
   - 3D / multi-view 정보 활용

---

## 18. 최종 정리

현재 프로젝트의 핵심 문제는 “audio로부터 mouth motion을 얼마나 잘 factorize할 수 있는가”이다.

지금까지의 개선은 모두 이 목표를 향한다.

- shared viseme latent 구축
- motion / appearance 분리
- geometry bottleneck 도입
- geometry 디버깅 출력 강화
- train-only teacher 관리
- PCA target / smoothing / offset correction
- roundness / outer-lip supervision

이 모든 변경의 목적은 하나다.

**오디오가 직접 RGB를 그리는 것이 아니라, 먼저 의미 있는 articulation geometry를 예측하게 만들고, 그 geometry를 안정적으로 render하게 만드는 것**

현재 단계에서 가장 중요한 평가지표는 RGB 품질만이 아니다. 더 본질적인 기준은 다음이다.

1. geometry가 GT와 얼마나 일관되게 맞는가
2. opening magnitude가 맞는가
3. contour shape가 맞는가
4. rounded vowel 같은 어려운 case를 표현하는가

이 기준이 만족되어야 Stage 2의 RGB 품질도 의미 있게 개선될 수 있다.
