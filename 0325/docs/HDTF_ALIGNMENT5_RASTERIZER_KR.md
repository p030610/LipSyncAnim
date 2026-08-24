# HDTF canonical geometry와 ROI 정렬 분리

## 1. 최종 데이터 표현

V8은 입 모양, ROI 배치, 얼굴 pose를 서로 다른 변수로 취급한다.

```text
geometry81
  canonical lip shape 40x2 = 80D
  teeth score = 1D

mouth_alignment5
  center_x, center_y, scale, sin(angle), cos(angle)
  단위: 192x192 target ROI의 pixel 좌표

pose6
  sin/cos yaw, pitch, roll
  얼굴 전체 pose conditioning 전용

lip_landmarks_roi
  MediaPipe에서 직접 얻은 40x2 ROI-space landmark
  학습 입력이 아니라 전처리 및 rasterizer QA용 GT
```

`geometry81`은 입 모양에서 translation, rotation, scale을 제거한 canonical
표현이다. 따라서 `geometry81`만으로는 192x192 ROI에서 입이 놓일 위치를
복원할 수 없다. `mouth_alignment5`가 그 배치 정보를 보존한다.

## 2. 전처리

HDTF clip의 각 프레임은 다음 순서로 처리된다.

```text
MediaPipe face landmark
  -> stable face crop
  -> lip rectangle ROI
  -> legacy 40-point ordering
  -> ROI-space lip_landmarks_roi
  -> canonical geometry80 + mouth_alignment5
  -> teeth score 결합: geometry81
  -> full-face solvePnP: pose6
```

clip 단위 추가 출력은 다음과 같다.

```text
processed/roi_metadata/<identity>_roi/<clip_id>/
  lip_landmarks_roi.npy   # [T, 40, 2], QA GT
  mouth_alignment5.npy    # [T, 5], V8 spatial input
```

병렬 전처리는 clip 단위로 분리된다. 각 worker는 독립 MediaPipe detector를
사용하고, `preprocess_qa.jsonl`은 부모 프로세스만 갱신한다.

```powershell
python 0325\scripts\prepare_hdtf.py preprocess `
  --data-root D:\LipSyncAnim_HDTF `
  --manifest D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl `
  --legacy-template C:\LipSyncAnim\data\processed\landmarks\P1_1\crop_f0_p2_mask.npy `
  --workers 3
```

## 3. Exact rasterizer

이전 rasterizer는 canonical geometry에 `pose6` 기반 yaw/pitch/roll heuristic을
적용한 뒤 고정 center와 scale로 ROI에 배치했다. 이 방식은 실제 mouth crop의
중심 이동, 크기, in-plane angle을 복원하지 못한다.

현재 exact 경로는 canonical point `(u, v)`를 다음 식으로 복원한다.

```text
x = center_x + scale * (u * cos(angle) - v * sin(angle))
y = center_y + scale * (u * sin(angle) + v * cos(angle))
```

```text
geometry81 + mouth_alignment5
  -> exact ROI-space 40-point landmark
  -> outer/inner landmark heatmap
  -> mouth/lip masks
  -> V8 spatial condition encoder

pose6
  -> yaw/pitch/roll global maps
  -> geometry/pose vector encoder
```

중요한 점은 `pose6`가 더 이상 landmark 위치를 이동시키지 않는다는 것이다.
pose는 global appearance와 deformation conditioning에는 계속 사용된다.

## 4. V8 입력

HDTF V8 학습 입력은 다음과 같다.

```text
source mouth ROI
reference mouth ROI
target geometry81
target mouth_alignment5
target pose6
target wav2vec layer-6 window
```

학습에서는 target frame의 `mouth_alignment5`를 사용한다. 실제 inference에서는
source footage의 현재 frame에서 검출한 mouth alignment를 사용한다.

HDTF 학습 스크립트는 다음 인자를 강제한다.

```text
--mouth-alignment-root D:\LipSyncAnim_HDTF\processed\roi_metadata
--require-mouth-alignment
```

animation legacy 데이터에는 `mouth_alignment5`가 없으므로 해당 root를
지정하지 않는다. 이 경우 기존 pose heuristic rasterizer가 fallback으로
동작하고 기존 V8 checkpoint의 파라미터 구조도 바뀌지 않는다.

Inference에서는 다음 인자를 추가한다.

```text
--mouth-alignment-sequence <mouth_alignment5.npy>
--mouth-alignment-frame-start <optional source frame offset>
```

`require_mouth_alignment=true`로 학습한 checkpoint는 alignment sequence 없이
실행할 수 없다.

## 5. Radio15_0 파일럿 QA

QA 명령:

```powershell
python 0325\scripts\validate_hdtf_mouth_alignment.py `
  --data-root D:\LipSyncAnim_HDTF `
  --clip-id Radio15_0
```

QA sheet 열:

1. Original ROI
2. Direct MediaPipe ROI landmark
3. Current heuristic projection
4. Exact alignment5 reconstruction

2026-07-26 파일럿 결과:

| Metric | Result |
|---|---:|
| Frames | 250 |
| Exact RMSE mean | 0.00000153 px |
| Exact RMSE max | 0.00000372 px |
| Heuristic RMSE mean | 5.9399 px |
| Heuristic RMSE max | 20.2940 px |
| Heuristic worst frame | 164 |
| Teeth score range | 0.0 to 1.0 |
| Teeth score mean | 0.5174 |
| Pilot result | PASS |

통과 기준은 exact reconstruction 최대 RMSE `< 0.5px`이고, teeth score가
전체 0 또는 전체 1로 포화되지 않는 것이다.

QA 결과:

```text
0325/runs/hdtf_alignment_qa/Radio15_0/
  Radio15_0_alignment5_qa.json
  Radio15_0_alignment5_qa_sheet.png
```
