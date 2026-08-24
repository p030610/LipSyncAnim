# Stage 1 Geometry Evaluation Metrics

## 목적

이 문서는 현재 파이프라인에서 **Stage 1 (`audio -> geometry`) 품질을 어떻게 평가할지**를 정리한다.

현재 Stage 1의 핵심 학습 objective는 아래 7개로 단순화되어 있다.

- `coord`
- `outer_coord`
- `teeth`
- `aperture`
- `roundness`
- `aperture_delta`
- `closure`

현재 프로젝트에서 가장 중요한 판단은 최종 RGB ROI가 아니라, 먼저 **예측된 geometry가 GT geometry를 얼마나 잘 따라가는지**이다.  
Stage 2는 geometry를 받아 렌더링하는 단계이므로, Stage 1 geometry가 틀리면 Stage 2는 의미 있는 복구를 하지 못한다.

따라서 평가는 다음 순서로 가는 것이 맞다.

1. 학습 중 loss 기반 확인
2. inference 후 geometry 기반 정량 평가
3. geometry video 기반 정성 평가
4. 마지막으로 RGB 결과 확인

---

## 1. 평가에 사용할 입력 / 출력

Stage 1 평가에는 아래 파일들을 사용한다.

### GT geometry

- 경로: `data/processed/landmarks_final_fix/<video_id>`
- 예: `data/processed/landmarks_final_fix/P5_56`
- 각 frame의 geometry는 `81D`
  - 앞 `80D`: `40 x 2` mouth landmark
  - 마지막 `1D`: teeth score

### prediction geometry

- 경로: inference output의 `pred_geometry_sequence.npy`
- 예: `outputs/audio_landmark_ref_to_rgb_infer_v3_roundness/P5_56/pred_geometry_sequence.npy`
- shape: 대개 `[T_audio, 81]`

### inference summary

- 경로: inference output의 `summary.json`
- 예: `outputs/audio_landmark_ref_to_rgb_infer_v3_roundness/P5_56/summary.json`
- 여기서 특히 필요한 값:
  - `video_id`
  - `clip_audio_offset`
  - `pred_geometry_sequence_npy`

### geometry comparison video

- `*_gt_vs_pred_geometry_with_audio.mp4`
- `*_geometry_with_audio.mp4`
- `*_gt_geometry_with_audio.mp4`

이 영상들은 숫자 지표가 놓치는 문제를 잡는 데 중요하다.

---

## 2. 현재 코드가 이미 기록하는 기본 지표

Stage 1 학습 스크립트는 이미 아래 지표를 저장한다.

관련 코드:
- [train_audio_to_landmark_teeth.py](C:\LipSyncAnim\multimodal_embedding\train_audio_to_landmark_teeth.py)

기록 위치:
- `checkpoints/.../train_history.csv`
- `outputs/.../test_metrics.json`

현재 저장되는 항목:

- `loss`
- `target`
- `coord`
- `outer_coord`
- `teeth`
- `teacher`
- `viseme`
- `aperture`
- `width`
- `roundness`
- `velocity`
- `accel`

이 값들은 **학습이 안정적으로 내려가는지**를 보는 데는 좋다.  
하지만 이 값들만으로는 다음 문제를 충분히 판단하기 어렵다.

- 실제 opening 변화량이 충분한가
- rounded vowel이 제대로 나오는가
- timing이 맞는가
- fast transition이 과도하게 눌리는가

즉 학습 로그는 필요하지만 충분하지 않다.

---

## 3. 정량 평가 지표

아래 지표들이 Stage 1 geometry quality 평가의 핵심이다.

### 3.1 Coordinate Error

정의:
- GT geometry와 predicted geometry의 좌표 오차

세부 구분:
- 전체 coordinate error
- outer-lip coordinate error
- teeth error

의미:
- geometry 전반의 reconstruction 품질
- outer contour 붕괴 여부
- teeth visibility score 품질

현재 코드와 대응:
- `coord`
- `outer_coord`
- `teeth`

주의:
- coordinate error가 낮아도 opening magnitude가 죽을 수 있다.
- 따라서 이 값 하나만으로 Stage 1 quality를 판단하면 안 된다.

---

### 3.2 Aperture Error / Correlation

정의:
- `inner lip`의 y-range를 mouth opening proxy로 사용한다.

현재 구현 정의:

```text
pts = geometry[:80].reshape(40, 2)
inner = pts[20:40]
aperture = max(inner[:,1]) - min(inner[:,1])
```

평가 지표:
- aperture MAE
- aperture correlation
- aperture lag
- aperture dynamic range ratio

의미:
- 입이 얼마나 벌어졌는지
- opening timing이 맞는지
- 예측 opening 변화 폭이 충분한지

특히 중요:
- `correlation`이 높으면 타이밍은 맞는 편이다.
- `dynamic range ratio`가 낮으면, 타이밍은 맞아도 “덜 움직이는” 문제다.

### 3.2.1 Aperture Derivative Error

정의:
- aperture 자체가 아니라 frame-to-frame 변화량을 비교한다.

```text
aperture_delta[t] = aperture[t] - aperture[t-1]
```

의미:
- 입이 열리기 시작하는 순간과 닫히기 시작하는 순간을 더 직접적으로 본다.
- 절대 aperture 값은 맞는데 onset/offset 타이밍이 어긋나는 경우를 분리할 수 있다.

현재 학습 코드 기록 항목:
- `aperture_delta`

---

### 3.2.2 Opening / Closing Event Loss

정의:
- GT aperture derivative에서 열림 이벤트와 닫힘 이벤트를 soft target으로 만든다.
- prediction aperture derivative가 같은 위치에서 event를 내도록 supervision한다.

직관:
- `opening event`: aperture가 threshold 이상 빠르게 증가하는 구간
- `closing event`: aperture가 threshold 이상 빠르게 감소하는 구간

현재 학습 코드 기록 항목:
- `open_event`
- `close_event`

의미:
- constant lag가 아닌 구간별 timing mismatch를 잡는 데 유용하다.
- “얼마나 열렸는가”보다 “언제 열리기 시작했는가”를 더 직접 반영한다.

---

### 3.3 Width Error / Correlation

정의:
- `outer lip` x-range를 mouth width proxy로 사용한다.

현재 구현 정의:

```text
pts = geometry[:80].reshape(40, 2)
outer = pts[:20]
width = max(outer[:,0]) - min(outer[:,0])
```

평가 지표:
- width MAE
- width correlation
- width dynamic range ratio

의미:
- 입이 옆으로 퍼지는 발음이 맞는지
- `이`, `에` 계열 articulation 품질

---

### 3.4 Roundness Error / Correlation

정의:
- `outer lip` bounding box의 `height / width`

현재 구현 정의:

```text
pts = geometry[:80].reshape(40, 2)
outer = pts[:20]
outer_w = max(outer[:,0]) - min(outer[:,0])
outer_h = max(outer[:,1]) - min(outer[:,1])
roundness = outer_h / max(outer_w, eps)
```

평가 지표:
- roundness MAE
- roundness correlation
- roundness dynamic range ratio

의미:
- rounded vowel (`오`, `우`) 표현 품질
- outer lip contour이 둥글게 모이는지

주의:
- roundness scalar만으로 contour 전체를 다 설명하지는 못한다.
- 그래서 `outer_coord`도 함께 봐야 한다.

---

### 3.5 Dynamic Range Ratio

정의:
- prediction이 GT와 비교해서 얼마나 크게 움직이는가를 보는 지표

예:

```text
range_ratio = std(pred_signal) / max(std(gt_signal), eps)
```

또는

```text
range_ratio = (p95(pred) - p5(pred)) / max(p95(gt) - p5(gt), eps)
```

적용 대상:
- aperture
- width
- roundness

의미:
- 예측 geometry가 과하게 smoothing되어 있는지 직접 보여준다.

해석:
- `1.0`에 가까우면 GT와 비슷한 변화량
- 너무 작으면 전체 움직임이 눌린 것
- 너무 크면 jitter 또는 과장된 motion

현재 프로젝트에서는 이 지표가 특히 중요하다.

---

### 3.6 Lag

정의:
- GT signal과 prediction signal 사이의 best temporal shift

추천 대상:
- aperture
- roundness

방법:
- cross-correlation을 계산해서 peak lag를 찾는다.

의미:
- geometry timing이 얼마나 맞는지
- 모델 문제가 아니라 alignment 문제인지

해석:
- lag가 크면 먼저 clip offset 또는 A/V alignment를 의심해야 한다.

---

### 3.7 Bilabial Closure F1

정의:
- aperture가 작은 frame을 “입 닫힘”으로 보고 GT와 pred를 분류 비교

예:

```text
closed = aperture < threshold
```

그 후:
- precision
- recall
- F1

의미:
- `/p, b, m/` 계열 articulation이 제대로 나오는지
- lipsync 체감과 잘 맞는 지표

이 지표는 논문에서 설명하기도 좋다.  
사람이 체감하는 “입이 제대로 닫히는가”를 scalar로 바꾼 것이기 때문이다.

### 3.7.1 Closure Loss

정의:
- upper/lower inner lip point를 대응시켜 pair-wise seam gap을 계산하고,
  그 중 **가장 크게 벌어진 top-k gap**을 prediction과 GT 사이에서 직접 맞춘다.

직관:
- aperture scalar 하나로는 “실제로 입술 seam이 붙었는가”를 충분히 표현하지 못한다.
- mean contact distance는 “대체로 닫힘”에는 반응하지만, 마지막에 남는 작은 틈에는 둔할 수 있다.
- top-k gap closure loss는 **가장 늦게 닫히는 seam gap**을 직접 줄이므로 full closure에 더 민감하다.

현재 학습 코드 기록 항목:
- `closure`

주의:
- 이전 실험에서는 aperture 기반 `bilabial_bce`도 사용했지만,
  현재 core loss set에서는 제외되어 있다.

---

## 4. GT와 prediction을 어떻게 맞출 것인가

이 부분이 중요하다.  
현재 prediction은 보통 **audio-step 기준**이고, GT geometry는 **video frame 기준**이다.  
따라서 둘을 직접 index로 비교하면 안 된다.

현재 inference 코드의 정렬 방식은 다음과 같다.

관련 코드:
- [infer_audio_landmark_ref_to_rgb_roi.py](C:\LipSyncAnim\multimodal_embedding\infer_audio_landmark_ref_to_rgb_roi.py)

frame `f`에 대응하는 audio index:

```text
audio_idx = round(f * video_to_audio_scale + clip_audio_offset)
audio_idx = clip(audio_idx, 0, len(pred_geometry)-1)
```

현재 기본:
- `video_to_audio_scale = 5/3`
- `clip_audio_offset`은 `summary.json`에서 읽는다.

즉 정량 평가 절차는 다음과 같다.

1. GT frame index `f`를 잡는다.
2. 해당 GT geometry file을 읽는다.
3. `summary.json`의 `clip_audio_offset`을 읽는다.
4. `audio_idx = round(f * 5/3 + clip_audio_offset)`로 prediction index를 만든다.
5. `pred_geometry_sequence[audio_idx]`와 GT geometry를 비교한다.

이 정렬 규칙을 inference visualization과 동일하게 써야 한다.  
그렇지 않으면 숫자와 영상이 서로 다른 결과를 말하게 된다.

---

## 5. 실제 체크 방법

여기서는 “무슨 파일을 열고 어떤 순서로 판단할지”를 정리한다.

### 5.1 가장 실전적인 체크 루프

한 실험(run)마다 아래 순서로 본다.

1. `train_history.csv`
2. `test_metrics.json`
3. `*_gt_vs_pred_geometry_with_audio.mp4`
4. `*_geometry_plus_pred_with_audio.mp4`
5. 마지막으로 `*_pred_with_audio.mp4`

이유:
- 숫자만 보면 놓치는 문제가 있고
- 영상만 보면 어떤 부분이 좋아졌는지 분해가 어렵다.

즉 **숫자 + geometry video + RGB video**를 같이 봐야 한다.

---

### 5.2 고정 test clip을 정해서 비교

실험마다 clip이 바뀌면 비교가 어렵다.  
따라서 아래처럼 3~5개 정도를 고정하는 것이 좋다.

예:
- `P5_56`
- `P6_48`
- `P8_101`

원칙:
- 모든 실험에서 같은 clip 집합을 유지
- 같은 inference 옵션 사용
- 같은 `geometry_smooth_window` 사용

---

### 5.3 가장 먼저 볼 숫자

처음부터 너무 많은 숫자를 보지 말고, 아래 5개를 우선 본다.

1. `val_coord`
2. `val_outer_coord`
3. `val_aperture`
4. `val_roundness`
5. `dynamic range ratio` (aperture)

왜 이 5개인가:
- `coord`: 전체 geometry 품질
- `outer_coord`: contour 품질
- `aperture`: opening 품질
- `roundness`: rounded vowel 품질
- `dynamic range ratio`: 과도한 smoothing 탐지

---

### 5.4 geometry video에서 봐야 할 것

`*_gt_vs_pred_geometry_with_audio.mp4`를 볼 때는 아래 순서로 본다.

1. 타이밍
- 열고 닫히는 시점이 맞는가

2. opening magnitude
- 크게 벌어져야 할 구간에서 충분히 벌어지는가

3. roundness
- `오`, `우` 구간에서 outer lip이 둥글게 모이는가

4. contour shape
- outer contour가 찌그러지거나 collapse되지 않는가

5. fast transition
- 급격히 변해야 할 frame에서 실제로 급격히 변하는가

즉 geometry video는 단순 “잘/못” 판단이 아니라,
**무엇이 잘못되었는지 분해해서 보는 도구**다.

---

## 6. 논문용으로 권장하는 평가 표

논문이나 연구노트에는 아래처럼 정리하는 것이 좋다.

### Geometry Regression

- Coord MAE
- Outer-lip Coord MAE
- Teeth MAE

### Articulation

- Aperture MAE
- Aperture Corr
- Width MAE
- Width Corr
- Roundness MAE
- Roundness Corr

### Dynamics

- Aperture Dynamic Range Ratio
- Roundness Dynamic Range Ratio
- Aperture Lag
- Bilabial Closure F1

### Qualitative

- GT vs Pred geometry video
- Geometry + ROI render video

---

## 7. 현재 단계에서의 권장 결론 방식

현재 프로젝트에서는 아래 순서로 결론을 내리는 것이 맞다.

1. `coord`가 좋아졌는가
2. `aperture / roundness`가 같이 좋아졌는가
3. `dynamic range ratio`가 1.0에 가까워졌는가
4. geometry video에서 fast motion이 살아 있는가
5. 그 다음에야 RGB ROI 품질을 본다

즉 현재 실험의 성공 기준은 단순히

`val_loss가 내려갔다`

가 아니다.  
진짜 성공 기준은 다음과 같다.

- geometry가 GT와 비슷한 타이밍으로 움직임
- opening 변화량이 충분함
- rounded vowel이 collapse되지 않음
- contour shape가 유지됨

---

## 8. 한 줄 정리

Stage 1 geometry quality 평가는  
**coordinate error + articulation scalar(aperture/width/roundness) + dynamic range + lag + geometry video**  
를 함께 봐야 한다.

이 중에서 현재 프로젝트에서 가장 중요한 두 축은:

1. **opening / roundness가 맞는가**
2. **예측 변화량이 GT에 비해 과도하게 눌리지 않았는가**

이다.
