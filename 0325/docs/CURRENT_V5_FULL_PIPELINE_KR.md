# LipSyncAnim 현재 V5 전체 파이프라인

작성 기준: 2026-07-20  
프로젝트 루트: `C:\LipSyncAnim_EC2_Restore\LipSyncAnim`  
현재 브랜치: `chuyan-by-p030610`

이 문서는 현재 가장 품질이 좋은 것으로 확인한 V5 추론 경로를 정리한다. 핵심은 입 주변 RGB를 한 모델이 전부 다시 그리게 하지 않고, 다음 네 역할을 분리하는 것이다.

1. `geometry81 + pose6`로 목표 입 운동을 제어한다.
2. DINet 계열 V5 generator가 현재 프레임 문맥과 reference appearance를 사용해 raw ROI를 만든다.
3. GFPGAN은 생성된 입의 고주파 디테일을 복원한다.
4. 원본 입은 ProPainter clean plate로 제거하고, 생성 입 core와 주변 skin ring을 서로 다른 규칙으로 합성한다.

## 1. 전체 구조

```text
audio
  -> optional Demucs vocal separation
  -> 16 kHz mono
  -> Wav2Vec2-base layer 6 feature [Ta, 768]
  -> canonical mouth landmark regression [Tv, 80]
  -> independent teeth scalar regression [Tv, 1]
  -> geometry81 [Tv, 81]

source frames
  -> aligned face crop sequence
  -> current source ROI sequence
  -> pose6 [Tv, 6]

reference ROI + current source ROI + geometry81 + pose6
  -> V5 geometry-conditioned DINet generator
  -> raw predicted ROI [Tv, 192, 192, 3]
  -> Face AI Blender
  -> raw generated face sequence
  -> GFPGAN restoration
  -> generated mouth source G

original face sequence
  -> FaceXFormer skin/face parsing
  -> MediaPipe lip contour and nose hull
  -> corner-extended perioral expression mask
  -> requested erase-mask union, clipped by inverse nose
  -> ProPainter temporal inpainting
  -> original-mouth-free clean plate C

G + C + generated lip core + perioral support/ring
  -> opaque generated mouth core
  -> outer-skin-only low-frequency matching
  -> soft alpha transition
  -> final face sequence
  -> H.264 yuv420p + original audio AAC
```

## 2. 현재 채택 모델과 체크포인트

| Stage | 구현 | 현재 체크포인트/리소스 |
|---|---|---|
| Audio feature | Wav2Vec2-base hidden layer 6 | Hugging Face `facebook/wav2vec2-base` |
| Geometry | A3 architecture control | `0325/runs/a3_learned_fusion_compare/.../best.pt` |
| Teeth scalar | independent teeth regressor | `0325/runs/teeth_scalar_a3_arch__.../best.pt` |
| Raw ROI | geometry-conditioned DINet V5 | `0325/runs/pose_aware_roi_generator_v5_dinet/checkpoint_best.pth` |
| Face compositor | Face AI Blender V1 | `0325/runs/face_ai_blender_v1/best.pt` |
| Face restoration | GFPGAN | `weights/GFPGANv1.4.pth` 또는 설치 환경의 동일 weight |
| Face/skin parsing | FaceXFormer | `0325/vendor/facexformer/ckpts/model.pt` |
| Lip/nose landmarks | MediaPipe Face Landmarker | `models/face_landmarker.task` |
| Clean plate | ProPainter | 외부 ProPainter checkout과 checkpoint |

V5 best checkpoint는 epoch 37에서 선택되었으며 기록된 validation PSNR은 `25.7793 dB`이다.

## 3. 입력 데이터 계약

### 3.1 Geometry81

```text
geometry81[t] = concat(canonical_mouth_xy80[t], teeth_score[t])
```

- `0:80`: canonical aligned 40개 mouth landmark의 x/y 좌표
- `80`: independent teeth visibility scalar
- 이미지 공간 GT landmark를 그대로 넣는 구조가 아니다.
- pose는 geometry에 섞지 않고 별도의 `pose6`로 입력한다.

### 3.2 Pose6

```text
pose6 = [sin(yaw), cos(yaw), sin(pitch), cos(pitch), sin(roll), cos(roll)]
```

### 3.3 필수 frame alignment

다음 시퀀스는 동일한 실제 frame ID와 동일한 길이를 가져야 한다.

```text
geometry81
pose6
source ROI
original face crop
masked face crop
mouth/nose masks
ProPainter clean plate
```

단순 길이 맞춤용 `linspace` resample은 누락 프레임을 복구하지 않는다. 중간 frame이 빠진 데이터에서는 이후 모든 frame의 시간 대응이 어긋날 수 있으므로, frame ID 교집합으로 먼저 재구성하거나 해당 clip을 제외해야 한다.

- `P1_1`: 0~139, 140 frame intact
- `P1_47`: 0~61, 62 frame intact
- `P5_56`: source ROI/face 166 frame과 geometry/pose 167 frame이 섞인 경로가 있어 strict intact 기준이 아니다.

## 4. Stage A: Audio에서 Geometry81 생성

원본 오디오는 최종 mux용으로 유지한다. Demucs는 inference feature에 배경 음악이나 효과음이 강할 때 선택적으로 사용한다. 길이 trim은 고정 13초가 아니며 원하는 길이로 설정하거나 생략할 수 있다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTHONPATH = "$PWD\0325\src"

# Optional: speech/vocal feature용 stem 분리
python -m demucs --two-stems=vocals -n htdemucs -o $RUN\demucs $AUDIO

# Inference feature 입력. -t를 생략하면 전체 길이를 사용한다.
ffmpeg -y -i $VOCALS -ac 1 -ar 16000 $RUN\audio_16k.wav

python 0325\scripts\wav2npy_layer6.py `
  --input-wav $RUN\audio_16k.wav `
  --output-npy $RUN\audio_layer6.npy
```

그 다음 기존 Stage1 geometry predictor와 independent teeth regressor를 각각 실행한 뒤 80D와 1D를 결합한다. 최종 파일 shape은 반드시 `[T, 81]`이어야 한다.

## 5. Stage B: V5 DINet Raw ROI 생성

### 5.1 V5가 이전 generator와 다른 점

이전 V1~V4는 reference ROI와 geometry condition으로 사각 ROI 전체 RGB를 직접 회귀했다. 그 결과 입술 바깥 피부에도 분홍색 lip-like pixel이 생길 수 있었다.

V5는 다음 경로를 사용한다.

```text
current source ROI
  -> fixed rectangular mouth hole
  -> source context feature

reference ROI
  -> appearance feature
  -> geometry81 + pose6 conditioned AdaAT deformation

source context + deformed reference
  -> confidence fusion
  -> inpainting decoder
  -> rectangular core + outer feather
```

중요한 차이:

- mouth rectangle은 유지하므로 Face AI Blender의 rectangle 계약과 호환된다.
- raw/canonical lip contour를 alpha 경계로 사용하지 않는다.
- `geometry81 + pose6`는 reference feature deformation의 motion condition이다.
- hole 밖 현재 source 문맥을 직접 보존해 입술색이 피부로 번지는 문제를 생성 단계에서 줄인다.

### 5.2 추론 예시

```powershell
$env:PYTHONPATH = "$PWD\0325\src"

python -m pose_aware_roi_generator.infer_v5_dinet `
  --checkpoint 0325\runs\pose_aware_roi_generator_v5_dinet\checkpoint_best.pth `
  --source-sequence-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --source-video-id P1_1 `
  --reference-roi C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image\P1_roi\P1_1_f0.jpg `
  --geometry-sequence PATH_TO_P1_1_GEOMETRY81.npy `
  --pose-sequence PATH_TO_P1_1_POSE6.npy `
  --wav-path PATH_TO_P1_1_AUDIO.wav `
  --out-dir 0325\runs\p1_1_v5_dinet `
  --fps 29.97 `
  --batch-size 16 `
  --save-diagnostics
```

주요 출력:

```text
pred_roi_rgb.npy
pred_roi_silent.mp4
pred_roi_with_audio.mp4
synthesis_rgb.npy
replace_alpha.npy
masked_source.npy
summary.json
```

## 6. Stage C: Face AI Blender

Face AI Blender는 V5의 `pred_roi_rgb.npy`를 aligned original face crop에 배치하고 local residual을 적용한다. 현재 검증된 P1_1 결과는 legacy blend policy를 사용했다.

```powershell
python -m face_ai_blender.infer `
  --checkpoint 0325\runs\face_ai_blender_v1\best.pt `
  --video-id P1_1 `
  --face-root PATH_TO_MASKED_LANDMARK_OUT `
  --roi-npy 0325\runs\p1_1_v5_dinet\pred_roi_rgb.npy `
  --out-dir 0325\runs\p1_1_v5_dinet\face_ai_blender `
  --wav-path PATH_TO_P1_1_AUDIO.wav `
  --fps 29.97 `
  --roi-fit-mode keep_aspect_crop `
  --bbox-expand 1.0 `
  --save-compare
```

이 단계의 출력은 아직 최종 결과가 아니다. 원본 입, 생성 입 경계, low-frequency 색 차이를 후단에서 처리한다.

## 7. Stage D: GFPGAN Generated Mouth Source

Face AI Blender 출력에 GFPGAN을 적용하되, 최종 얼굴 전체를 GFPGAN 결과로 교체하지 않는다.

```text
R = Face AI Blender raw generated face
F = GFPGAN restored face
M_restore = generated mouth restoration mask

G = M_restore * F + (1 - M_restore) * R
```

`G`가 최종 compositor의 generated source다. 입술과 치아 디테일은 GFPGAN 결과에서 가져오고, mask 밖은 raw generated face를 유지한다. 디버그 캡처는 `apply_roi_restoration.py --debug-mask-dir` 아래 `generated_source`에 저장된다.

주요 구현:

- `0325/src/lipsync_postprocess/apply_roi_restoration.py`
- `0325/scripts/apply_gfpgan_roi_restoration.py`

## 8. Stage E: Original Mouth Erase Mask

입술 semantic mask만 지우면 입꼬리와 웃음 주름이 남고, lower-face 전체를 지우면 코와 옷깃이 섞인다. 현재 mask는 landmark, parser, temporal stabilization을 조합한다.

### 8.1 Perioral expression mask

```text
FaceXFormer mouth/lip mask
+ MediaPipe lip hull
+ lip-corner 방향 tapered lobes
+ temporal union radius
-> corner-extended perioral expression mask E
```

기본값:

- `corner_length = 0.45 * lip_width`
- `corner_rise = 0.15 * lip_height`
- `temporal_union_radius = 2`
- temporal parameter smoothing 3 passes

구현: `0325/scripts/build_perioral_expression_masks.py`

### 8.2 Face/nose constrained requested union

```text
E          = corner-extended perioral expression mask
F_safe     = eroded FaceXFormer face/skin support
F_below    = F_safe below current MediaPipe nose bottom + offset
N_mp       = dilated MediaPipe nose convex hull

M_local    = E intersect F_safe
M_union_0  = M_local union F_below
M_erase    = M_union_0 intersect complement(N_mp)
```

현재 P1_1 설정:

- FaceXFormer face boundary erosion: 6 px
- below-nose offset: 2 px
- MediaPipe nose exclusion dilation: 2 px
- nose-bottom temporal smoothing: 3 passes
- 현재 frame에서 검출한 nose bottom보다 위로 cutoff가 올라가지 않도록 floor constraint 적용

구현: `0325/scripts/build_skin_constrained_lower_face_masks.py`

이 mask의 목적은 “코 아래를 무조건 전부 지우는 것”이 아니다. 얼굴/피부 support 내부만 허용하고 MediaPipe nose hull은 다시 제외해 코 변형과 옷깃 유입을 막는다.

## 9. Stage F: ProPainter Clean Plate

`M_erase`를 video mask로 사용해 원본 얼굴 sequence를 ProPainter로 inpaint한다.

```text
original aligned face frames + M_erase sequence
  -> ProPainter temporal propagation/inpainting
  -> mouth-free clean plate C
```

현재는 ProPainter mask에 추가 dilation을 적용하지 않는다. mask 제작 단계에서 이미 입꼬리, 주름, lower-face safe support를 포함했기 때문이다.

P1_1 검증 산출물:

```text
0325/runs/p1_1_propainter_mediapipe_nose_union/
  frames_original/inpaint_out.mp4
  frames_original/frames/*.png
  rendered/frames_erase/*.png
  rendered/P1_1_propainter_mouth_erased_h264.mp4
  rendered/P1_1_original_mask_propainter_erase_diagnostic_h264.mp4
```

ProPainter 자체 실행은 외부 repository의 `inference_propainter.py`를 사용한다. 이 저장소의 `render_propainter_mouth_erase_result.py`는 ProPainter 실행기가 아니라 결과 frame 검증 및 H.264 렌더러다.

## 10. Stage G: 최종 Seamless Perioral Composite

### 10.1 세 개의 합성 영역

```text
M_core    = generated lip/teeth를 그대로 보존하는 불투명 core
M_support = 생성 source를 사용할 수 있는 전체 perioral support
M_ring    = M_support - M_core
```

`M_core`:

- FaceXFormer가 생성 face에서 검출한 lip mask
- MediaPipe generated outer-lip hull
- 두 mask의 union을 close/fill하고 ROI core로 clip
- lip protect dilation 2 px
- GFPGAN detail을 alpha blend로 흐리지 않고 마지막에 불투명 삽입

`M_support`:

- generated lip에서 x=14 px, y=10 px 비등방 dilation
- requested face mask, rectangular ROI core, inverse MediaPipe nose mask로 clip

`M_ring`:

- `M_support AND NOT M_core`
- 입술/구강 pixel이 아니라 생성 피부와 clean-plate 피부 사이의 전이 영역

### 10.2 Outer-skin-only low-frequency matching

입술과 구강을 Gaussian blur에 포함하면 분홍색과 어두운 cavity 색이 skin correction에 번진다. 따라서 low-frequency field는 `M_ring` pixel만 normalized masked Gaussian blur에 넣어 계산한다.

```text
L_G = Gaussian(G * M_ring) / max(Gaussian(M_ring), epsilon)
L_C = Gaussian(C * M_ring) / max(Gaussian(M_ring), epsilon)

delta = L_C - L_G
G_matched = G + delta * (1 - alpha), only on M_ring
```

현재 설정:

- Gaussian sigma: 10.0
- correction strength: 1.0
- feather width: 10 px
- blend method: direct alpha
- lip core: alpha=1.0 강제
- support 밖: clean plate 강제

최종 합성:

```text
F = alpha * G_matched + (1 - alpha) * C
F[M_core] = G[M_core]
F[outside M_support] = C[outside M_support]
```

현재 채택 결과는 true Poisson blending이 아니다. `screened_poisson_*` 구현은 실험 옵션으로 남아 있지만, 검증 결과에서는 `masked_low_frequency`가 더 안정적이었다.

### 10.3 현재 P1_1 compositor 명령 형태

```powershell
python 0325\scripts\composite_seamless_perioral.py `
  --original-dir PATH_TO_ORIGINAL_FACE_FRAMES `
  --cleanplate-dir 0325\runs\p1_1_propainter_mediapipe_nose_union\rendered\frames_erase `
  --generated-dir 0325\runs\p1_1_v5_dinet_best_epoch37_fps2997\v5_source_debug\generated_source `
  --baseline-dir 0325\runs\p1_1_v5_dinet_best_epoch37_fps2997\v5_telea_baseline_frames `
  --baseline-label "V5 Telea baseline" `
  --extracted-mask-dir 0325\runs\p1_1_facexformer_mediapipe_nose_masks\masks_corner_face_union_below_nose `
  --roi-mask-dir 0325\runs\p1_1_v5_dinet_best_epoch37_fps2997\v5_source_debug `
  --roi-mask-pattern "*_core.png" `
  --nose-mask-dir 0325\runs\p1_1_facexformer_mediapipe_nose_masks\masks_mediapipe_nose_exclusion `
  --face-landmarker models\face_landmarker.task `
  --parsing-checkpoint 0325\vendor\facexformer\ckpts\model.pt `
  --facexformer-root 0325\vendor\facexformer `
  --output-dir 0325\runs\p1_1_v5_dinet_best_epoch37_fps2997\v5_propainter_nose_union_blend `
  --video-id P1_1_v5_propainter_nose_union `
  --lip-protect-dilate 2 `
  --support-x 14 `
  --support-y 10 `
  --feather-width 10 `
  --low-frequency-sigma 10 `
  --low-frequency-strength 1 `
  --ring-harmonization masked_low_frequency `
  --blend-method alpha `
  --laplacian-levels 3 `
  --fps 29.97 `
  --crf 14
```

`--roi-mask-dir`에는 perioral expression mask가 아니라 V5의 full rectangular replacement core를 넣어야 한다. perioral mask를 넣으면 upper lip이 잘릴 수 있다.

## 11. Audio mux와 배포 인코딩

최종 compositor는 video-only H.264를 만든다. 원본 오디오를 별도로 mux한다.

```powershell
ffmpeg -y `
  -i $FINAL_SILENT `
  -i $ORIGINAL_AUDIO `
  -map 0:v:0 -map 1:a:0 `
  -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p `
  -c:a aac -b:a 192k `
  -shortest -movflags +faststart `
  $FINAL_WITH_AUDIO
```

Notion/브라우저 호환을 위해 `H.264 + AAC + yuv420p + faststart`를 유지한다.

## 12. Teeth-score Ablation

동일 geometry와 pose에서 81번째 column만 0으로 바꾼다.

```python
geometry81 = np.load("P1_1_geometry81.npy").astype(np.float32)
geometry81[:, 80] = 0.0
np.save("P1_1_geometry81_teeth0.npy", geometry81)
```

이후 V5부터 최종 compositor까지 동일한 설정과 동일한 clean plate/mask를 사용한다. 그러면 차이는 teeth scalar에서 시작된 생성 차이로 제한된다.

P1_1 측정:

| 비교 영역 | MAE (0~255) | PSNR |
|---|---:|---:|
| Raw ROI, teeth ON vs 0 | 0.2612 | 41.904 dB |
| Final full face | 0.1879 | 45.171 dB |
| Final perioral support | 2.8473 | 33.348 dB |

원래 teeth score 범위는 약 `0.000246~0.819844`였고, 차이가 가장 큰 frame은 137이었다. score ON에서는 밝은 teeth strip이 더 뚜렷하고 score 0에서는 dark oral cavity 또는 closed-lip 쪽으로 이동했다. 다만 평균 변화량은 작아 현재 scalar는 강한 독립 제어값보다 auxiliary condition으로 작동한다.

## 13. 검증된 결과

### P1_1

- 140 frame, 29.97 fps, strict intact
- final boundary MAE: `10.67 -> 5.20`
- generated MediaPipe lip 검출 실패 frame 16은 FaceXFormer mask가 core를 보완
- empty extracted mask frame 128, 129는 temporal repair

```text
0325/runs/p1_1_v5_dinet_best_epoch37_fps2997/
  v5_propainter_nose_union_blend/
    P1_1_v5_propainter_nose_union_with_audio_h264.mp4
    P1_1_original_vs_v5_telea_vs_v5_propainter_with_audio_h264.mp4
    P1_1_v5_propainter_process_with_audio_h264.mp4
    summary.json
```

### P1_47

- 62 frame, 29.97 fps, strict intact
- final boundary MAE: `12.54 -> 3.45`

### P5_56

- final boundary MAE: `17.13 -> 6.62`
- 품질 비교에는 유용하지만 166/167 source-condition 길이 불일치 때문에 alignment benchmark로는 부적합

## 14. 현재 알려진 한계

1. V5 raw ROI 자체에 남는 lip-like chroma artifact는 후처리로 완전히 제거할 수 없다. 생성 학습 품질이 우선이다.
2. ProPainter clean plate는 큰 표정 변화에서 피부 texture를 매끈하게 만들 수 있지만 실제 perioral 주름의 물리적 재구성은 아니다.
3. FaceXFormer와 MediaPipe가 동시에 실패하면 temporal repair가 필요하다.
4. 불투명 mouth core는 치아 디테일을 지키지만 core 경계가 부정확하면 얇은 contour가 남는다.
5. low-frequency matching은 색과 조명을 맞추지만 geometry misalignment를 고치지 못한다.
6. source frame 누락은 pose 하나의 문제가 아니라 geometry, pose, ROI, face crop 전체의 frame-ID 계약 문제다.
7. 현재 파이프라인은 여러 script를 수동으로 연결한다. 아직 단일 production orchestrator로 통합되지 않았다.

## 15. 주요 코드 위치

| 역할 | 파일 |
|---|---|
| V5 model | `0325/src/pose_aware_roi_generator/model_v5_dinet.py` |
| V5 training | `0325/src/pose_aware_roi_generator/train_v5_dinet.py` |
| V5 inference | `0325/src/pose_aware_roi_generator/infer_v5_dinet.py` |
| V5 launcher | `0325/scripts/train_roi_generator_v5_dinet.ps1` |
| Face AI Blender | `0325/src/face_ai_blender/infer.py` |
| GFPGAN and generated-source capture | `0325/src/lipsync_postprocess/apply_roi_restoration.py` |
| MediaPipe lip gate | `0325/scripts/build_mediapipe_lip_gate_masks.py` |
| Corner expression mask | `0325/scripts/build_perioral_expression_masks.py` |
| Face/nose constrained union | `0325/scripts/build_skin_constrained_lower_face_masks.py` |
| ProPainter result renderer | `0325/scripts/render_propainter_mouth_erase_result.py` |
| Final seamless compositor | `0325/scripts/composite_seamless_perioral.py` |
| V5 architecture details | `0325/docs/ROI_GENERATOR_V5_DINET_KR.md` |

## 16. 재현 전 체크리스트

- [ ] 모든 input sequence의 실제 frame ID가 연속인지 확인
- [ ] geometry81 shape이 `[T, 81]`인지 확인
- [ ] pose6 shape이 `[T, 6]`인지 확인
- [ ] source/original/masked ROI frame 수가 모두 T인지 확인
- [ ] fps를 source clip과 동일하게 설정
- [ ] V5 `summary.json`의 `source_source_frames == source_output_frames` 확인
- [ ] ProPainter mask에서 코와 얼굴 외부가 제외되는지 diagnostic 확인
- [ ] final core가 upper/lower lip과 teeth를 모두 포함하는지 확인
- [ ] boundary MAE before/after가 감소하는지 확인
- [ ] 최종 파일이 H.264/AAC/yuv420p인지 `ffprobe`로 확인

## 17. 한 줄 요약

현재 파이프라인은 `audio-conditioned geometry81/pose6 -> DINet V5 raw ROI -> Face AI Blender -> GFPGAN mouth detail -> MediaPipe/FaceXFormer constrained ProPainter clean plate -> opaque lip core + outer-skin-only low-frequency feather` 구조다.
