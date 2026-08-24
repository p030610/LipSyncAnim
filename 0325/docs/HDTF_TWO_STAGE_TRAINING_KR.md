# HDTF 기반 2단계 lip-motion 학습 파이프라인

## 1. 목적

기존 애니메이션 데이터만으로 학습한 V8은 reconstruction은 가능하지만, source와
일치하지 않는 음성을 넣었을 때 실제 RGB 입 모양이 audio/geometry를 충분히 따르지
않았다. 보조 lip-mask head가 geometry loss를 대신 만족하고 RGB renderer는 source
appearance를 복사하는 우회가 가능했기 때문이다.

새 학습은 다음 두 단계로 분리한다.

```text
Stage A: HDTF real-face motion pretraining
  source-swapped mouth ROI
  + geometry81
  + pose6
  + wav2vec2-base layer-6
  + frozen RGB -> geometry81 consistency
  + optional Stable SyncNet
  -> audio/geometry를 실제 RGB 입 모양으로 표현하는 V8

Stage B: animation appearance adaptation
  HDTF V8 checkpoint
  + 기존 애니메이션 데이터
  + animation RGB -> geometry81 probe
  -> motion/audio path 고정
  -> encoder/decoder appearance path만 미세조정
```

HDTF 전체를 애니메이션 데이터로 단순 교체하는 방식이 아니다. 실제 얼굴에서
입 움직임과 음성 동기화를 먼저 배우고, 그 motion prior를 보존한 채 애니메이션
외형으로 domain adaptation한다.

## 2. 구현 파일

| 역할 | 파일 |
|---|---|
| 공식 HDTF metadata parser | `0325/src/hdtf_pipeline/metadata.py` |
| download, CFR 변환, MediaPipe 전처리 | `0325/src/hdtf_pipeline/prepare.py` |
| 전처리 CLI | `0325/scripts/prepare_hdtf.py` |
| wav2vec layer-6 chunk extractor | `0325/scripts/wav2npy_layer6.py` |
| HDTF geometry probe 학습 | `0325/scripts/train_hdtf_geometry_probe.ps1` |
| HDTF V8 pretraining | `0325/scripts/train_roi_generator_v8_hdtf.ps1` |
| animation adaptation | `0325/scripts/adapt_roi_generator_v8_animation.ps1` |
| V8 geometry-cycle 구현 | `0325/src/pose_aware_roi_generator/train_v8_audio_film.py` |

## 3. 데이터 규격

기본 데이터 위치는 용량이 큰 `D:\LipSyncAnim_HDTF`이다.

```text
D:\LipSyncAnim_HDTF
├─ metadata
│  ├─ official_clips.jsonl
│  ├─ preprocess_qa.jsonl
│  └─ mediapipe_to_legacy40_permutation.npy
├─ raw
│  ├─ sources
│  └─ audio
│     └─ Radio15_16khz
│        └─ Radio15_0.wav
├─ clips_cfr25
├─ processed
│  ├─ Image
│  │  └─ Radio15_roi
│  ├─ facial
│  ├─ frontalized_facial81_with_only_trainsets
│  ├─ pose
│  ├─ roi_metadata
│  └─ features_layer6
└─ splits
   └─ hdtf_identity_split_v1.json
```

clip ID는 공식 이름인 `Radio15_0` 형식을 유지한다. 첫 underscore 앞의
`Radio15`가 identity이므로 기존 source swapping과 audio resolver가 그대로
동작한다.

## 4. 전처리 단계

### 4.1 의존성

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
python -m pip install -r 0325\requirements-hdtf.txt
```

HDTF는 공식 metadata와 원본 YouTube URL을 제공한다. URL의 가용성은 시간이
지나며 달라질 수 있으므로 실패 source는 기록 후 별도로 대체하거나 제외해야 한다.

### 4.2 공식 manifest 구축

```powershell
python 0325\scripts\prepare_hdtf.py manifest `
  --output D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl
```

현재 공식 metadata 파싱 결과는 436 clips, 369 identities, 17.07시간이다.

2026-07-26 full download 결과:

- valid merged sources: 349/369
- covered clips: 415/436
- covered annotated duration: 16.131/17.070시간
- raw source duration: 22.548시간
- raw source storage: 16.257 GiB
- unavailable/private sources: 20

상세 결과는 `D:\LipSyncAnim_HDTF\metadata\download_summary.json`과
`download_qa.jsonl`에 기록되어 있다.

2026-07-26 full download 결과:

- valid merged sources: 349/369
- covered clips: 415/436
- covered annotated duration: 16.131/17.070시간
- raw source duration: 22.548시간
- raw source storage: 16.257 GiB
- unavailable/private sources: 20

상세 결과는 `D:\LipSyncAnim_HDTF\metadata\download_summary.json`과
`download_qa.jsonl`에 기록되어 있다.

### 4.3 원본 다운로드

```powershell
python 0325\scripts\prepare_hdtf.py download `
  --data-root D:\LipSyncAnim_HDTF `
  --manifest D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl `
  --max-height 1080
```

소규모 파일럿은 `--identities Radio15_0` 또는 `--max-clips 10`을 붙인다.
동일 source에 여러 clip이 있어도 원본 video는 한 번만 받는다.

### 4.4 25fps/16kHz 정규화

```powershell
python 0325\scripts\prepare_hdtf.py normalize `
  --data-root D:\LipSyncAnim_HDTF `
  --manifest D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl `
  --fps 25 --crf 18 --preset slow
```

RTX GPU에서 빠르게 정규화하려면 NVENC를 사용할 수 있다. 기존 완료 clip은
자동으로 건너뛰며, 다운로드할 수 없었던 source도 오류로 전체 실행을 중단하지
않고 기록을 출력한 뒤 건너뛴다.

```powershell
python 0325\scripts\prepare_hdtf.py normalize `
  --data-root D:\LipSyncAnim_HDTF `
  --manifest D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl `
  --fps 25 --crf 18 --video-encoder h264_nvenc --preset p5
```

RTX GPU에서 빠르게 정규화하려면 NVENC를 사용할 수 있다. 기존 완료 clip은
자동으로 건너뛰며, 다운로드할 수 없었던 source도 오류로 전체 실행을 중단하지
않고 기록을 출력한 뒤 건너뛴다.

```powershell
python 0325\scripts\prepare_hdtf.py normalize `
  --data-root D:\LipSyncAnim_HDTF `
  --manifest D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl `
  --fps 25 --crf 18 --video-encoder h264_nvenc --preset p5
```

- 영상: CFR 25fps, H.264, CRF 18
- 학습 음성: mono PCM, 16kHz
- wav2vec frame rate: 약 50Hz
- V8 `video_to_audio_scale`: 정확히 `2.0`
- Stable SyncNet: 원본부터 25fps이므로 16-frame 재샘플 오차가 없다.

### 4.5 MediaPipe 전처리

```powershell
python 0325\scripts\prepare_hdtf.py preprocess `
  --data-root D:\LipSyncAnim_HDTF `
  --manifest D:\LipSyncAnim_HDTF\metadata\official_clips.jsonl `
  --legacy-template C:\LipSyncAnim\data\processed\landmarks\P1_1\crop_f0_p2_mask.npy
```

각 clip은 다음 순서로 처리된다.

1. MediaPipe full-face landmark를 모든 frame에서 검출한다.
2. clip 전체 landmark 범위를 합친 stable square face crop을 계산한다.
3. 공식 `crop_ratio`만큼 확장하고 512x512 face frame을 만든다.
4. MediaPipe lip 40점을 기존 legacy 40-index 순서로 재배열한다.
5. lip min/max bbox를 1.5배 확장한 직사각형 ROI를 192x192 tensor 규격으로 만든다.
6. 입꼬리 중심, 회전, 폭을 제거해 canonical 40x2 좌표를 만든다.
7. teeth scalar를 붙여 geometry81을 저장한다.
8. solvePnP head pose를 `[sin(yaw), cos(yaw), sin(pitch), cos(pitch), sin(roll), cos(roll)]`로 저장한다.
9. 누락 detection은 시간축 interpolation하여 frame 파일을 빼지 않는다.

`preprocess_qa.jsonl`에는 detection ratio와 최대 연속 누락 frame 수가 기록된다.
따라서 학습 split은 파일 개수만 맞는 clip이 아니라 실제 검출 품질까지 통과한
clip만 포함한다.

### 4.6 wav2vec layer-6

```powershell
python 0325\scripts\prepare_hdtf.py audio-features `
  --data-root D:\LipSyncAnim_HDTF `
  --device cuda `
  --chunk-seconds 4 `
  --overlap-seconds 0.4
```

긴 음성을 통째로 attention에 넣지 않는다. 4초 chunk와 0.4초 문맥 overlap을
사용하고, wav2vec의 400-sample receptive field와 320-sample stride를 기준으로
50Hz timeline을 정확히 다시 연결한다. display GPU가 사용 중이면
`--device cpu`로 바꿀 수 있다.

### 4.7 identity-disjoint split

```powershell
python 0325\scripts\prepare_hdtf.py split `
  --data-root D:\LipSyncAnim_HDTF `
  --minimum-detection-ratio 0.98 `
  --maximum-missing-run 5
```

동일 인물이 train과 val/test에 동시에 들어가지 않는다. frame 단위 random split은
identity texture를 외워 val 점수가 부풀기 때문에 사용하지 않는다.

## 5. Stage A: HDTF 학습

### 5.1 RGB-to-geometry probe

```powershell
.\0325\scripts\train_hdtf_geometry_probe.ps1
```

probe는 `target RGB ROI + pose6 -> geometry81`을 학습한다. 이 probe 학습이 끝난
뒤 V8에서는 checkpoint를 freeze한다. V8과 probe를 동시에 자유롭게 학습하면
둘이 함께 틀린 표현으로 이동해 cycle loss를 우회할 수 있기 때문이다.

### 5.2 HDTF V8

```powershell
.\0325\scripts\train_roi_generator_v8_hdtf.ps1 `
  -GeometryProbeCheckpoint 0325\runs\hdtf_geometry_image_probe_v1\checkpoint_best.pth
```

기본 effective batch는 `batch 2 x accumulation 4 = 8`이다. 한 epoch에 인접한
중복 frame 전부를 쓰지 않고 identity 전체에서 240,000 frames를 새로 sampling한다.

핵심 RGB geometry consistency는 다음과 같다.

```text
input geometry81 g
  -> V8 generated RGB y
  -> frozen probe P(y, pose6)
  -> SmoothL1(P(y)[:80], g[:80])
     + 0.25 * SmoothL1(P(y)[80], g[80])
```

이 loss는 predicted lip-mask가 아니라 실제 generated RGB에 gradient를 준다.
따라서 RGB 입 모양이 geometry를 무시하고 mask head만 정답을 내는 기존 우회를
차단한다.

`geometry_scale=0.6667`을 사용한다. 기존 P1_1 metadata에서 lip bbox 폭은
ROI 폭의 약 `82/124=0.661`이지만 이전 rasterizer 기본값 `0.92`는 geometry를
실제 입보다 지나치게 크게 그렸다. HDTF와 animation adaptation 모두 같은 crop
비율과 raster scale을 사용해 이 좌표계 불일치를 제거한다.

Stable SyncNet은 8GB VRAM에서 비용이 크므로 기본값은 꺼져 있다. probe/geometry
학습이 안정된 뒤 다음처럼 작은 batch로 켠다.

```powershell
.\0325\scripts\train_roi_generator_v8_hdtf.ps1 `
  -BatchSize 1 `
  -GradientAccumulationSteps 8 `
  -SyncWeight 0.03
```

## 6. Stage B: 애니메이션 적응

```powershell
.\0325\scripts\adapt_roi_generator_v8_animation.ps1 `
  -HdtfCheckpoint 0325\runs\pose_aware_roi_generator_v8_hdtf\checkpoint_best.pth
```

다음 모듈은 고정된다.

- `geometry_encoder`
- `audio_encoder`
- `motion_fusion`
- `spatial_encoder`

source/reference encoder, deformation 이후 appearance block, decoder는 학습된다.
애니메이션의 색, 선, 치아 texture는 적응시키되 HDTF에서 학습한 audio/geometry
motion representation은 유지하기 위한 설정이다.

## 7. 파일럿 검증

`Radio15_0` 10초 clip으로 end-to-end preflight를 완료했다.

| 항목 | 결과 |
|---|---:|
| normalized video | 1280x720, 25fps CFR |
| video frames | 250 |
| MediaPipe detected frames | 250/250 |
| maximum missing run | 0 |
| ROI files | 250, frame 000000~000249 |
| geometry81 files | 250, finite float32 |
| pose6 files | 250, finite float32 |
| face files | 250 |
| 16k audio | 10.005초, mono |
| wav2vec layer-6 | 500x768 |
| V8 frame dataset | 250 samples |
| Stable SyncNet clips | 30 clips, 16 frames each |
| geometry raster scale sweep | optimum 0.67 |
| pose-aware lip landmark RMSE | 10.15 px |
| neutral-pose lip landmark RMSE | 12.18 px |

파일럿 위치는 `D:\LipSyncAnim_HDTF`이다.

## 8. 완료 판단

PSNR만으로 checkpoint를 고르지 않는다. 다음 cross-driving 검사를 함께 본다.

1. source footage와 다른 HDTF audio/geometry를 넣는다.
2. generated RGB에서 frozen probe geometry를 다시 추출한다.
3. input/predicted lip opening과 contour의 correlation을 계산한다.
4. correct audio와 shuffled audio의 Stable SyncNet score를 비교한다.
5. 애니메이션 adaptation 전후 동일 cross-driving pair를 비교한다.

목표는 동일 source reconstruction의 선명도보다, 다른 음성을 넣었을 때 실제 RGB
입술과 구강이 그 음성의 geometry를 따라가는 것이다.
