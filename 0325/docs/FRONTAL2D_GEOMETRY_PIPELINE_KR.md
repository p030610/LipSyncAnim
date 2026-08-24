# Pose-frontalized 2D Geometry Pipeline

## 1. 목적

기존 `geometry81`은 입꼬리 기반 2D similarity normalization만 수행했다.

```text
MediaPipe ROI lip xy
-> translation 제거
-> mouth-corner scale 제거
-> in-plane roll 제거
-> geometry80 + teeth1
```

새 v2는 MediaPipe canonical face를 기준으로 3D head rotation을 먼저
제거한다.

```text
MediaPipe face/lip xyz
-> canonical face weighted Procrustes pose 추정
-> yaw/pitch/roll 역회전
-> frontal xy 투영
-> mouth center/scale/roll normalization
-> frontalized geometry80 + teeth1
```

기존 파일은 수정하지 않는다. v2 geometry와 projection은 별도
디렉터리에 저장한다.

## 2. 좌표계

### 2.1 회전 추정

`face_landmarker.task` 내부의
`geometry_pipeline_metadata_landmarks.binarypb`에는 다음 자료가 들어 있다.

- MediaPipe canonical 468-point 3D face mesh
- 공식 Procrustes anchor landmark id
- 각 anchor의 pose fitting weight

현재 프레임의 MediaPipe 3D face와 canonical face 사이의 weighted rigid
rotation을 SVD로 구한다. 화면 landmark와 MediaPipe Tasks의 별도 metric
pose matrix를 직접 곱하지 않는다. 두 값은 좌표 공간이 다르기 때문이다.

### 2.2 frontal geometry

카메라 좌표의 lip point를 `p`, canonical-face-to-camera rotation을 `R`,
입꼬리 3D midpoint를 `o`라고 하면 다음처럼 frontalize한다.

```text
p_frontal = (p - o) R
```

그 뒤 frontal plane의 `x, y`를 취하고, 입꼬리 midpoint, 입꼬리 거리,
frontal roll로 similarity normalization한다.

`geometry81_v2`의 shape은 여전히 `[T, 81]`이다.

```text
[frontalized lip xy 40 x 2, teeth score 1]
```

차원은 같지만 값의 의미와 분포가 달라졌으므로 기존 A3, geometry probe,
V8 checkpoint를 최종 모델로 재사용할 수는 없다.

## 3. projection63

frontal geometry를 source footage의 ROI 위치로 정확히 되돌리기 위해
`mouth_projection63.npy`를 추가했다.

| Slice | Dim | 의미 |
|---|---:|---|
| `0:9` | 9 | canonical-face-to-camera rotation `R` |
| `9:12` | 3 | camera-space mouth origin |
| `12:17` | 5 | frontal center, scale, sin/cos roll |
| `17:57` | 40 | source frame frontal lip depth |
| `57:63` | 6 | original-frame-to-ROI affine |

재투영 순서는 다음과 같다.

```text
frontal geometry80
-> frontal similarity inverse
-> source depth40 결합
-> head rotation R 재적용
-> source camera xy
-> original-to-ROI affine
-> ROI-space 40 landmarks
-> spatial raster masks
```

`pose6`는 계속 V8의 global condition으로 들어간다. raster 위치를
heuristic하게 변형하는 용도로는 더 이상 사용하지 않는다.

V8의 reference texture 입력은 동일 identity clip에서 무작위 추출한
5개 ROI다. 입력 `[B, 5, 3, H, W]`를 DINet과 동일하게
`[B, 15, H, W]`로 channel-concat한 뒤 reference encoder에 전달한다.

## 4. 저장 구조

```text
C:\LipSyncAnim_HDTF_ProbeData\processed\
  frontalized2d_geometry81_v2\
    <clip_id>\
      <clip_id>_f000000_mask.npy

  roi_metadata_frontal2d_v2\
    <identity>_roi\
      <clip_id>\
        geometry81.npy
        mouth_projection63.npy
        lip_landmarks_frontal2d.npy
        lip_landmarks_roi.npy
        face_rotations.npy
        _COMPLETE.json
```

재사용하는 기존 자료:

- ROI JPEG
- pose6
- teeth score
- wav2vec layer-6
- normalized HDTF video
- identity split

## 5. 구현 파일

| 역할 | 파일 |
|---|---|
| canonical pose, frontalize, projection | `0325/src/hdtf_pipeline/frontal2d.py` |
| v2 데이터 생성 | `0325/scripts/prepare_hdtf_frontal2d.py` |
| NumPy/Torch projection API | `0325/src/pose_aware_roi_generator/geometry.py` |
| v2 raster 선택 | `0325/src/pose_aware_roi_generator/rasterizer.py` |
| frame/clip loader | `0325/src/pose_aware_roi_generator/dataset_v8_audio.py` |
| V8 forward 연결 | `0325/src/pose_aware_roi_generator/model_v8_audio_film.py` |
| 향후 training 연결 | `0325/src/pose_aware_roi_generator/train_v8_audio_film.py` |
| inference CLI 연결 | `0325/src/pose_aware_roi_generator/infer_v8_audio_film.py` |
| QA sheet | `0325/scripts/validate_hdtf_frontal2d.py` |

legacy `mouth_alignment5` 경로는 그대로 유지된다. 한 실행에서
`alignment5`와 `projection63`을 동시에 사용할 수는 없다.

## 6. 검증 결과

6 identity, 2,023프레임을 전체 길이로 검증했다.

| Clip | Frames | Max replay RMSE px | Mean step old -> v2 | Yaw corr old -> v2 | Pitch corr old -> v2 |
|---|---:|---:|---:|---:|---:|
| Radio15_0 | 250 | 0.000093 | 0.0260 -> 0.0183 | 0.266 -> 0.260 | 0.366 -> 0.188 |
| Radio34_3 | 324 | 0.000110 | 0.0210 -> 0.0140 | 0.379 -> 0.236 | 0.175 -> 0.189 |
| BobCasey1_0 | 250 | 0.000118 | 0.0193 -> 0.0106 | 0.414 -> 0.302 | 0.257 -> 0.122 |
| MarkWarner1_0 | 375 | 0.000108 | 0.0211 -> 0.0184 | 0.281 -> 0.147 | 0.225 -> 0.175 |
| DeanHeller_0 | 375 | 0.000123 | 0.0259 -> 0.0166 | 0.385 -> 0.249 | 0.300 -> 0.119 |
| DianeBlack0_0 | 449 | 0.000097 | 0.0205 -> 0.0125 | 0.472 -> 0.233 | 0.334 -> 0.220 |

평균 결과:

- exact reprojection 최대 오차: `0.000124px`
- landmark/rotation 검출률: `100%`
- mean temporal step: `0.02230 -> 0.01506`, 약 `32.5%` 감소
- mean yaw correlation: `0.367 -> 0.238`
- mean pitch correlation: `0.276 -> 0.169`

모든 pose correlation이 반드시 0이 되지는 않는다. 실제 발화 표정과
고개 움직임이 시간적으로 함께 발생할 수 있기 때문이다. exact synthetic
rotation invariance test와 ROI reprojection test를 별도로 통과시켰다.

QA 자료:

```text
0325/runs/frontal2d_qa/pilot6_summary.json
0325/runs/frontal2d_qa/<clip_id>/<clip_id>_frontal2d_qa_sheet.png
```

과거에 저장된 ROI landmark와 현재 MediaPipe 재검출 landmark는 clip에
따라 평균 약 `0.3~0.7px` 차이가 있다. 이는 v2 projection 오차가 아니라
detector 실행 시점과 interpolation 차이다. QA sheet에서 현재 landmark가
실제 입 픽셀을 따라가는지 직접 확인한다.

## 7. 실행

단일 clip:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTHONPATH = $PWD\0325\src

python 0325\scripts\prepare_hdtf_frontal2d.py `
  --clip-ids Radio15_0 `
  --overwrite

python 0325\scripts\validate_hdtf_frontal2d.py `
  --clip-id Radio15_0 `
  --samples 8
```

로컬에 legacy 전처리가 완료된 415개 전체:

```powershell
python 0325\scripts\prepare_hdtf_frontal2d.py `
  --clip-ids all `
  --summary-out 0325\runs\frontal2d_qa\full415_summary.json
```

기본값인 `--only-existing-legacy`가 기존 `_COMPLETE.json`이 있는 415개만
선택한다. 완료 marker가 있는 clip은 건너뛰므로 같은 명령으로 재개할 수
있다. 실패 clip은 summary에 기록하고 다음 clip을 계속 처리한다.

## 8. 재학습 전 설정

향후 V8 재학습에서는 다음 root를 사용한다.

```text
geometry_root =
  C:\LipSyncAnim_HDTF_ProbeData\processed\frontalized2d_geometry81_v2

mouth_projection_root =
  C:\LipSyncAnim_HDTF_ProbeData\processed\roi_metadata_frontal2d_v2

require_mouth_projection = true
require_mouth_alignment = false
reference_count = 5
```

재학습 대상은 A3 audio-to-geometry, RGB-to-geometry probe, V8 ROI
generator, geometry cycle supervision이다. 이번 작업에서는 재학습을
실행하지 않았다.
