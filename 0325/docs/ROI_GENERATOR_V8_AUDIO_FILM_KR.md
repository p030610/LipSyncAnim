# ROI Generator V8: Audio-FiLM Pipeline

## 1. 목적

V5 DINet raw ROI generator가 target frame의 mouth를 source로 그대로 받던
shortcut을 제거하고, target 음성의 wav2vec feature가 생성 과정에 직접 개입하게
만드는 실험 파이프라인이다.

이 버전은 기존 V5와 후단 blending 코드를 교체하지 않는다. 별도 모델과
학습/추론 진입점으로 추가했으며 아직 학습은 실행하지 않았다.

## 2. 전체 입력과 출력

```text
source mouth ROI_s (target과 다른 frame)
reference mouth ROI set_r (동일 identity에서 무작위 5장)
target geometry81_t
target pose6_t
target wav2vec layer-6 window_t [3, 7, 768]
        |
        v
V8 Audio-FiLM DINet raw ROI generator
        |
        v
predicted raw ROI_t
        |
        v
기존 Face AI Blender / GFPGAN / seamless compositor
```

후단 `Face AI Blender -> GFPGAN -> seamless blending`은 기존과 동일하다.
이번 변경의 범위는 raw ROI 생성기까지다.

## 3. 오디오 정렬

wav2vec2-base layer 6 feature는 약 50 Hz이고 영상은 약 29.97 fps이므로
기본 정렬식은 다음과 같다.

```text
audio_center = round(video_frame * 1.6666667)
```

각 frame에서는 Stage1 A3와 같은 speed-aware multi-window를 구성한다.

```text
contexts = [1, 2, 3]
각 branch 길이 = 7
최종 shape = [3, 7, 768]
```

시퀀스 양 끝에서는 첫/마지막 audio token을 반복한다.

## 4. 모델 내부

### 4.1 공간 geometry 조건

`geometry81 + pose6`는 global vector와 ROI-space raster map 두 형태로 사용한다.

- outer/inner lip heatmap
- lip mask와 inner-mouth mask
- teeth score map
- yaw/pitch/roll map

Raster map은 입의 위치와 윤곽을 지정하고 source/reference feature에 주입된다.

### 4.2 AudioContextEncoder

`[B, 3, 7, 768]` wav2vec window를 세 branch로 encoding하고 learned gate로
합쳐 `[B, 256]` audio embedding을 만든다.

### 4.3 Geometry/audio motion fusion

geometry motion을 기본값으로 유지하면서 audio가 gated residual로 추가된다.

```text
motion = geometry_motion + gate(geometry, audio) * audio_projection(audio)
```

이 motion이 alignment feature와 결합되어 DINet AdaAT channel deformation을
제어한다.

### 4.4 Audio FiLM

오디오를 단순 concatenate한 뒤 무시하는 것을 어렵게 하기 위해 다음 위치를
직접 변조한다.

1. reference feature의 deformation 전
2. deformation 후 reference feature
3. decoder quarter resolution
4. decoder half resolution
5. decoder full resolution

각 위치의 연산은 다음과 같다.

```text
h' = (1 + 0.25 * gamma(audio, geometry)) * h
     + 0.25 * beta(audio, geometry)
```

새 FiLM과 spatial projection은 기존 V5 출력에 가까운 상태에서 시작하도록
near-identity/zero initialization을 사용한다.

## 5. source-swapped supervision

기존 V5 호출은 사실상 다음과 같았다.

```text
model(target_roi, reference_roi, target_geometry, target_pose)
```

따라서 generator가 geometry와 음성을 무시하고 target mouth pixel을 복사할 수
있었다. V8 dataset은 같은 영상에서 다음 조건으로 source frame을 별도로 고른다.

- target과 기본 8 frame 이상 떨어짐
- pose가 가까운 후보를 먼저 제한
- 제한된 후보 중 geometry81 mouth 차이가 가장 큰 frame 선택

```text
model(source_roi_s, reference_roi_set_r[5],
      target_geometry_t, target_pose_t, target_audio_t)
    -> target_roi_t
```

5개 reference는 로컬 DINet과 같은 방식으로 RGB channel 방향으로
concatenate된다.

```text
[B, 5, 3, H, W]
-> [B, 15, H, W]
-> shared reference encoder
```

학습에서는 매 sample마다 target/source를 제외한 동일 clip의 5프레임을
다시 무작위 추출한다. validation은 재현 가능하도록 clip 전체에서 균등한
5장을 선택한다. inference에서는 `--reference-seed`로 한 번 선택한 5장을
영상 전체에 고정하여 reference 자체가 temporal jitter를 만들지 않게 한다.

## 6. 학습 loss

V5의 RGB, hole, edge, Laplacian, high-frequency, perceptual, outside preservation,
alpha/confidence sparsity, deformation regularization을 유지한다.

추가 loss는 다음과 같다.

- `geometry lip-mask BCE`: 예측 lip occupancy가 geometry raster를 따르게 함
- `wrong-audio ranking`: geometry/source/reference는 고정하고 batch 내 audio만
  교환했을 때, 올바른 audio 결과가 target inner-mouth에 더 가까워야 함
- `Stable SyncNet`: 선택적으로 16-frame clip을 full-face에 다시 합성한 뒤
  정답 audio와의 sync similarity를 감독

Stable SyncNet은 `--lambda-sync 0`이면 로드하지 않는다. 먼저 source swapping과
wrong-audio ranking만 검증할 수도 있고, 이후 sync loss를 함께 켤 수도 있다.

## 7. 파일

```text
0325/src/pose_aware_roi_generator/audio_conditioning.py
0325/src/pose_aware_roi_generator/dataset_v8_audio.py
0325/src/pose_aware_roi_generator/model_v8_audio_film.py
0325/src/pose_aware_roi_generator/train_v8_audio_film.py
0325/src/pose_aware_roi_generator/infer_v8_audio_film.py
0325/scripts/train_roi_generator_v8_audio_film.ps1
0325/tests/test_model_v8_audio_film.py
```

## 8. 학습 명령

요청에 따라 현재는 실행하지 않았다. 준비된 명령은 다음과 같다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

powershell -ExecutionPolicy Bypass -File `
  0325\scripts\train_roi_generator_v8_audio_film.ps1 `
  -BatchSize 4 `
  -Epochs 80
```

현재 실행기의 기본값은 V5 weight를 사용하지 않는 완전한 scratch 학습이다.
`source/reference encoder`, AdaAT, decoder, geometry spatial path, audio encoder와
FiLM을 모두 새로 학습한다.

초기 5 epoch에는 audio ranking weight가 0이고, 다음 5 epoch 동안 설정 weight까지
선형으로 증가한다. source swapping, RGB reconstruction과 geometry lip-mask
supervision은 첫 epoch부터 적용된다. Stable SyncNet은 기본적으로 꺼져 있으며
활성화하면 별도의 warmup을 거친다.

Stable SyncNet까지 켜는 8 GB VRAM용 시작 설정은 다음과 같다.

```powershell
powershell -ExecutionPolicy Bypass -File `
  0325\scripts\train_roi_generator_v8_audio_film.ps1 `
  -BatchSize 1 `
  -GradientAccumulationSteps 4 `
  -SyncWeight 0.05 `
  -Epochs 40
```

## 9. 추론 명령 형식

V8 checkpoint가 생성된 이후 다음 형식으로 실행한다.

```powershell
$env:PYTHONPATH = $PWD\0325\src

python -m pose_aware_roi_generator.infer_v8_audio_film `
  --checkpoint 0325\runs\pose_aware_roi_generator_v8_audio_film_scratch\checkpoint_best.pth `
  --source-sequence-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --source-video-id P1_1 `
  --reference-sequence-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --reference-video-id P1_1 `
  --reference-count 5 `
  --reference-seed 1234 `
  --geometry-sequence C:\path\to\geometry81.npy `
  --pose-sequence C:\path\to\pose6.npy `
  --audio-features C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\features_layer6\P1_16khz\P1_1_c.npy `
  --wav-path C:\path\to\audio.wav `
  --out-dir 0325\runs\v8_audio_film_infer\P1_1 `
  --save-diagnostics
```

진단 출력에는 audio branch gate, geometry lip/inner-mouth mask, synthesis,
replace alpha와 masked source가 포함된다.
