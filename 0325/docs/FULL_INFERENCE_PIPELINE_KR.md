# LipSyncAnim Full Inference Pipeline README

이 문서는 현재 실험한 전체 inference 흐름을 정리한다.

```text
input audio
  -> Demucs vocals separation
  -> optional inference trim + 16 kHz mono wav
  -> wav2vec2-base layer 6 feature npy
  -> canonical mouth landmark prediction
  -> independent teeth score prediction
  -> geometry81 = canonical landmark80 + teeth scalar

input portrait or face crop
  -> MediaPipe lip landmark detection
  -> lip min/max 기반 tight rectangular ROI extraction
  -> original/masked face-root + reference ROI crop

geometry81 + pose6 + reference ROI
  -> pose-aware raw ROI renderer
  -> face AI blender
  -> GFPGAN restoration prior inside tight ROI mask
  -> original audio mux / comparison video
```

핵심은 Stage1이 GT landmark를 직접 복사하는 것이 아니라, audio에서 canonical aligned mouth geometry를 예측한다는 점이다. Pose는 별도 `pose6` 시퀀스로 ROI renderer에 들어간다.

> **2026-07-28 geometry v2 구현 상태**
>
> 기존 2D similarity canonicalization을 MediaPipe 3D head-pose inverse
> rotation 기반 frontalized 2D geometry로 교체하는 코드와 projection63
> 경로가 구현되었다. 기존 checkpoint의 재학습 전이므로 아래 legacy
> 실행 예시는 유지한다. 새 좌표계, 저장 계약, 검증 결과와 전체 재구축
> 명령은 [FRONTAL2D_GEOMETRY_PIPELINE_KR.md](FRONTAL2D_GEOMETRY_PIPELINE_KR.md)를
> 참조한다.

## 1. Audio Preprocess

원본 오디오는 최종 mux용으로 유지하고, inference feature extraction에는 Demucs로 분리한 vocals를 사용한다.

Inference 길이는 고정값이 아니다. `trimSec` 변수로 원하는 길이를 정할 수 있고, 전체 오디오를 쓰려면 `ffmpeg -t` 옵션을 생략하면 된다. 아래의 `13`은 Tracer demo를 빠르게 검증하기 위해 사용한 예시값일 뿐이다.

```powershell
$run = "C:\LipSyncAnim_EC2_Restore\runs\tracer_static\pipeline_voice_demucs_liptight13"
$srcAudio = "C:\LipSyncAnim_EC2_Restore\voice.m4a"
$trimSec = 13
$audioTag = "${trimSec}s"

python -m demucs --two-stems=vocals -n htdemucs -o "$run\demucs_voice" "$srcAudio"

ffmpeg -y -i "$srcAudio" -t $trimSec -ac 2 -ar 44100 "$run\audio\voice_original_$audioTag.wav"
ffmpeg -y -i "$run\demucs_voice\htdemucs\voice\vocals.wav" -t $trimSec -ac 1 -ar 16000 "$run\audio\voice_vocals_${audioTag}_16k.wav"
```

Feature는 `facebook/wav2vec2-base`의 hidden state layer 6에서 추출한다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325
C:\LipSyncAnim\venv\Scripts\python.exe scripts\wav2npy_layer6.py `
  --input-wav "$run\audio\voice_vocals_${audioTag}_16k.wav" `
  --output-npy "$run\audio\voice_vocals_${audioTag}_16k_c.npy"
```

출력은 보통 `[T_audio, 768]` float32 feature sequence다.

## 2. MediaPipe Lip-Tight ROI Extraction

정지 portrait나 face crop에서 MediaPipe FaceLandmarker로 lip landmark를 잡고, lip landmark의 min/max bbox를 기준으로 사각형 ROI를 만든다. 이전 oval mask나 과도하게 큰 rectangle은 검정 hole/복원 박스 artifact를 만들 수 있어서 쓰지 않는다.

현재 tight rect 계산은 다음 원칙을 따른다.

```text
lip_bbox = min/max(MediaPipe lip landmark indices)
roi_w = lip_bbox_w * target_width_scale
roi_h = lip_bbox_h * target_height_scale
roi_center = lip_bbox_center + vertical_center_bias * lip_bbox_h
roi_top = max(roi_top, nose_bottom + nose_safety_px)
```

Tracer demo에서는 `trimSec=13`으로 둔 13초 구간에서 다음 설정을 사용했다.

아래 명령에 등장하는 `TRACER_voice_liptight13` 같은 id는 이 demo run의 이름이다. 다른 길이로 inference할 때는 `trimSec`, `frames`, `video-id`, output filename을 함께 바꾸면 된다. 정지 portrait처럼 frame을 새로 복제하는 경우 `--frames`는 보통 `round(trimSec * fps)`로 잡는다. 예를 들어 `13 * 29.97 ~= 390`이라서 demo에서는 `--frames 390`을 사용했다.

```text
lip bbox ~= 115 x 52
target_width_scale = 1.25
target_height_scale = 1.50
nose_safety_px = 8
final mouth_rect_xywh = [169, 292, 144, 78]
```

실행 예시:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
C:\LipSyncAnim\venv\Scripts\python.exe 0325\scripts\prepare_static_liprect_face_root.py `
  --source-face "C:\LipSyncAnim_EC2_Restore\runs\tracer_static\pipeline_voice\data\masked_landmark_out\TRACER_voice\original\crop_f0_p1_mask.jpg" `
  --face-landmarker "C:\Lipsync-Paper\LipSyncAnim\models\face_landmarker.task" `
  --out-root "$run" `
  --video-id TRACER_voice_liptight13 `
  --frames 390 `
  --target-width-scale 1.25 `
  --target-height-scale 1.50 `
  --vertical-center-bias 0.0 `
  --nose-safety-px 8
```

생성물:

```text
$run\data\masked_landmark_out\{video_id}\original\crop_f*_p1_mask.jpg
$run\data\masked_landmark_out\{video_id}\masked\crop_f*_p1_mask.jpg
$run\data\Image\TRACER_roi\{video_id}_f0.jpg
$run\liprect_preprocess_summary.json
$run\liprect_preprocess_preview.jpg
```

`masked` 프레임의 검정 rectangle은 이후 face blender와 GFPGAN restoration mask의 기준이 된다. Reference ROI crop도 동일한 rectangle에서 나오므로, generated ROI 내부 검정 빈공간이 생기는 문제를 줄인다.

## 3. Canonical Landmark And Teeth Prediction

Stage1 landmark predictor는 audio feature에서 canonical aligned mouth coordinates를 예측한다. 출력은 `[T, 40, 2]`이며 flatten하면 80D다. 이 값은 pose가 들어간 image-space GT landmark가 아니라 canonical mouth geometry다.

```powershell
$env:PYTHONPATH = "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src"
C:\LipSyncAnim\venv\Scripts\python.exe -m stage1_0319.infer `
  --checkpoint "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\a3_learned_fusion_compare\a3_arch_control__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_g3_t2_bs64_lr2e-4\best.pt" `
  --config "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\configs\ablations\a3_arch_control.yaml" `
  --audio "$run\audio\voice_vocals_${audioTag}_16k_c.npy" `
  --output-dir "$run\geometry"
```

Teeth scalar는 독립 regressor로 예측한다.

```powershell
C:\LipSyncAnim\venv\Scripts\python.exe -m stage1_0319.infer_teeth_scalar `
  --checkpoint "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_scalar_a3_arch__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_bs64_lr2e-4\best.pt" `
  --config "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\configs\teeth_scalar_a3_arch.yaml" `
  --audio "$run\audio\voice_vocals_${audioTag}_16k_c.npy" `
  --output-dir "$run\teeth"
```

두 결과를 합쳐 ROI renderer 입력인 `geometry81`을 만든다.

```powershell
C:\LipSyncAnim\venv\Scripts\python.exe -m stage1_0319.combine_geometry_teeth_scalar `
  --coords "$run\geometry\voice_vocals_${audioTag}_16k_c\pred_coords.npy" `
  --teeth "$run\teeth\voice_vocals_${audioTag}_16k_c\pred_teeth_scalar.npy" `
  --output "$run\geometry81\TRACER_voice_liptight13_geometry81_with_teeth.npy" `
  --wav-path "$run\audio\voice_original_$audioTag.wav" `
  --fps 29.97
```

Teeth ablation은 마지막 scalar column을 0으로 고정한 별도 `.npy`를 만든다.

```python
geometry = np.load("...geometry81_with_teeth.npy")
geometry[:, 80] = 0.0
np.save("...geometry81_teeth0.npy", geometry.astype(np.float32))
```

## 4. Pose Sequence

Static portrait에서는 neutral pose를 반복한다.

```text
pose6 = [0, 1, 0, 1, 0, 1]
```

이는 `[sin(yaw), cos(yaw), sin(pitch), cos(pitch), sin(roll), cos(roll)]` 형식이다. 일반 영상에서는 source frame과 정확히 alignment된 pose6 시퀀스를 써야 한다. 누락 frame이나 linspace resample mismatch가 있으면 ROI misalignment가 커진다.

## 5. Raw ROI Prediction

Pose-aware ROI generator는 reference ROI texture, `geometry81`, `pose6`를 받아 192x192 RGB mouth ROI sequence를 만든다.

```powershell
$env:PYTHONPATH = "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src"
C:\LipSyncAnim\venv\Scripts\python.exe -m pose_aware_roi_generator.infer_v3 `
  --checkpoint "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\pose_aware_roi_generator_v22_gan_texture\checkpoint_best.pth" `
  --reference-roi "$run\data\Image\TRACER_roi\TRACER_voice_liptight13_f0.jpg" `
  --geometry-sequence "$run\geometry81\TRACER_voice_liptight13_geometry81_with_teeth.npy" `
  --pose-sequence "$run\pose\TRACER_voice_liptight13_neutral_pose6.npy" `
  --wav-path "$run\audio\voice_original_$audioTag.wav" `
  --out-dir "$run\roi_generation_v22_with_teeth" `
  --fps 29.97 `
  --batch-size 32
```

출력:

```text
pred_roi_rgb.npy
pred_roi_silent.mp4
preview_first_frame.jpg
summary.json
```

현재 tight ROI 설정에서는 sampled generated ROI의 dark pixel ratio가 `0.0`으로 확인됐다.

## 6. Face AI Blender

Face AI Blender는 generated ROI를 original face crop에 붙이는 residual compositor다.

```text
original face crop
masked face crop with tight rectangular hole
generated ROI paste draft
hard/soft/edge mouth masks
  -> ResidualFaceBlender
  -> final raw face crop
```

```powershell
$env:PYTHONPATH = "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src"
C:\LipSyncAnim\venv\Scripts\python.exe -m face_ai_blender.infer `
  --checkpoint "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1\best.pt" `
  --video-id TRACER_voice_liptight13 `
  --face-root "$run\data\masked_landmark_out" `
  --roi-npy "$run\roi_generation_v22_with_teeth\pred_roi_rgb.npy" `
  --out-dir "$run\face_ai_blender_with_teeth" `
  --fps 29.97 `
  --wav-path "$run\audio\voice_original_$audioTag.wav" `
  --roi-fit-mode keep_aspect_crop `
  --bbox-expand 1.0
```

## 7. GFPGAN Restoration Prior And ROI Mask Blending

Raw face crop 이후 GFPGAN prior를 붙인다. 목적은 최종 논문 architecture가 아니라, pretrained restoration prior가 ROI renderer/postprocess 품질 ceiling에 미치는 영향을 측정하는 것이다.

현재 clean-plate 실험 방식:

```text
G: GFPGAN restored face
R: raw generated face
O: original face

G + R + generated lip mask M_restore
  -> generated source face S

O + original lip erase mask M_erase
  -> inpainted original-mouth clean plate C

S + C + generated lip insertion mask M_insert
  -> lip/teeth-only alpha insertion
  -> local composite candidate
```

마스크 역할은 분리한다.

- `M_restore`: ParseNet의 generated mouth/upper-lip/lower-lip 클래스다. 기존 ROI 주변으로 clip하므로 눈 등의 오검출은 복원 마스크에 들어오지 않는다.
- `M_erase`: original lip parsing을 dilation한 영역이다. 원본 입·치아·구강을 Telea/NS inpainting으로 먼저 지운다.
- `M_insert`: generated lip parsing을 소폭 dilation/blur한 영역이다. 중심은 source로 고정하고 가장자리만 clean plate로 전환한다.
- raw ROI에서 생성된 입 주변 피부는 최종 결과에 사용하지 않는다. renderer/Face Blender의 사각형 색감·blur artifact를 blending으로 감추는 대신 데이터 경로에서 제거한다.
- 기존 rectangular core + Lab matching 방식은 `--final-composite rectangle` 실험 모드로만 남긴다.

### 7.1 P5_56 blending 검증 결론

이 단계는 아직 `seamless`를 보장하는 최종 해법이 아니다. P5_56의 문제 프레임 59, 86, 88, 106, 126을 직접 비교한 결과는 다음과 같다.

- 좁은 semantic lip mask만 쓰면 raw ROI 피부 artifact는 피할 수 있지만, 원본 입이 더 큰 프레임에서는 원본 입 가장자리가 남는다.
- 원본 입을 넓게 지우는 Telea clean plate는 실제 피부 정보를 복원하지 못하므로 얼룩, 색 전파, temporal flicker가 생길 수 있다.
- 주변 피부의 Lab polynomial surface fitting은 P5_56에서 평평한 갈색 patch를 만들어 Telea보다 나빴다. 기본 pipeline에는 채택하지 않았다.
- hole core에 전역 Lab matching을 적용하면 애니메이션 얼굴의 비대칭 shading 때문에 회색/분홍 얼룩이 증가했다.
- Laplacian multiband는 192px raw ROI의 저주파 색·blur 오차를 더 넓게 퍼뜨렸다. tight local ROI에서는 direct alpha보다 불리했다.
- 현재 inference-only 후보 중에는 `tight dark-hole core + direct alpha + 2~3px outer feather + color matching 없음`이 가장 안정적이다. 다만 raw ROI 자체가 틀린 프레임의 artifact까지 제거하지는 못한다.

근본 원인은 blend 연산이 아니라 source support다. 현재 Face AI Blender는 다음처럼 hard draft에 제한된 residual만 더한다.

```text
rgb = draft + residual * alpha
residual_scale = 0.35
```

따라서 raw ROI 피부색, 검은 빈 공간, 잘못된 입 윤곽이 큰 경우 후단 alpha/Laplacian/Poisson만으로 올바른 피부를 만들 수 없다. 좁게 붙이면 원본 입이 남고, 넓게 붙이면 raw ROI artifact가 노출되는 trade-off가 생긴다.

최종 구조는 Face AI Blender를 direct perioral compositor로 다시 학습하는 것이 맞다.

```text
original face with union-mouth hole
+ generated ROI
+ original/generated lip masks
+ geometry81 + pose6
  -> direct completed perioral RGB
  -> learned alpha/confidence
  -> opaque mouth-union core + 2~3px outer feather
```

학습 target은 같은 frame의 원본 얼굴이고, source ROI에는 색 이동, blur, 검은 border, mouth-size mismatch augmentation을 넣어야 한다. loss에는 mouth-core reconstruction, boundary Lab/gradient, outside-identity, perceptual, temporal consistency를 포함한다. GFPGAN은 이 compositor 앞에서 generated lip/teeth detail만 보완하는 optional prior로 두는 편이 안전하다.

실행 예시:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTHONPATH = "$PWD\0325\src"
python 0325\scripts\apply_gfpgan_roi_restoration.py `
  --input "$run\face_ai_blender_with_teeth\TRACER_voice_liptight13_face_ai_blend_silent.mp4" `
  --background "C:\LipSyncAnim_EC2_Restore\runs\tracer_static\pipeline_voice_demucs_liprect13\background\TRACER_voice_liprect13_original_static_silent_390.mp4" `
  --output "$run\restoration_prior\TRACER_voice_liptight13_with_teeth_gfpgan_vrt_roi_tightlip_mask_bgfix_silent.mp4" `
  --checkpoint-root "C:\VideoRetalking\checkpoints" `
  --face-root "$run\data\masked_landmark_out" `
  --video-id TRACER_voice_liptight13 `
  --mask-base roi `
  --roi-bbox-expand 1.0 `
  --roi-mask-top-trim 0.0 `
  --restore-mask lip `
  --lip-clip-expand 1.25 `
  --lip-mask-dilate 2 `
  --lip-mask-blur 3 `
  --final-composite cleanplate `
  --inpaint-method telea `
  --inpaint-radius 7 `
  --erase-mask-dilate 5 `
  --insert-mask-dilate 2 `
  --insert-mask-blur 2 `
  --blend-method alpha `
  --laplacian-levels 5 `
  --strength 1.0 `
  --mask-dilate 0 `
  --crf 18 `
  --preset medium
```

주의점:

- ROI가 너무 넓으면 lower face에 복원 texture box가 생긴다.
- ROI가 너무 작으면 generated mouth가 잘리거나 움직임이 둔해진다.
- GFPGAN은 일부 프레임에서 입을 더 닫아 보이게 smoothing하는 경향이 있다.
- Nose artifact는 `nose_bottom + safety_px` clamp로 막는다.
- ParseNet weight는 facexlib의 `parsing_parsenet.pth`를 사용한다. `--parsing-checkpoint`로 명시할 수도 있다.
- `--restore-mask core`는 parser를 사용하지 않는 fallback이지만, 기본값 `lip`보다 복원 범위가 넓다.
- clean-plate 모드는 최종 합성에서 raw ROI 피부를 사용하지 않으므로 boundary Lab matching을 적용하지 않는다.
- original lip parsing이 실패하면 기존 dark-hole core를 erase mask fallback으로 사용한다.

## 8. Final Encoding

3-view 비교:

```powershell
ffmpeg -y `
  -i "$run\face_ai_blender_with_teeth\TRACER_voice_liptight13_face_ai_blend_silent.mp4" `
  -i "$run\restoration_prior\TRACER_voice_liptight13_with_teeth_gfpgan_vrt_roi_tightlip_mask_bgfix_silent.mp4" `
  -i "$run\restoration_prior\TRACER_voice_liptight13_teeth0_gfpgan_vrt_roi_tightlip_mask_bgfix_silent.mp4" `
  -i "$run\audio\voice_original_$audioTag.wav" `
  -filter_complex "[0:v]scale=512:512:flags=lanczos,setsar=1[v0];[1:v]scale=512:512:flags=lanczos,setsar=1[v1];[2:v]scale=512:512:flags=lanczos,setsar=1[v2];[v0][v1][v2]hstack=inputs=3[v]" `
  -map "[v]" -map 3:a:0 `
  -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p `
  -c:a aac -b:a 192k -shortest -movflags +faststart `
  "$run\final_videos\TRACER_voice_liptight13_raw_vs_new_roi_teeth_on_vs_new_roi_teeth0_tightlip_${audioTag}_h264_aac.mp4"
```

현재 생성된 대표 산출물은 `trimSec=13` demo 기준이다.

```text
C:\LipSyncAnim_EC2_Restore\runs\tracer_static\pipeline_voice_demucs_liptight13\final_videos\TRACER_voice_liptight13_raw_vs_new_roi_teeth_on_vs_new_roi_teeth0_tightlip_13s_h264_aac.mp4
C:\LipSyncAnim_EC2_Restore\runs\tracer_static\pipeline_voice_demucs_liptight13\final_videos\TRACER_voice_liptight13_new_roi_with_teeth_tightlip_13s_h264_aac.mp4
C:\LipSyncAnim_EC2_Restore\runs\tracer_static\pipeline_voice_demucs_liptight13\final_videos\TRACER_voice_liptight13_new_roi_teeth0_tightlip_13s_h264_aac.mp4
```

검증 결과:

```text
codec: h264 / yuv420p / AAC
size: 1536 x 512 for 3-view
duration: about trimSec, 13s for this demo
sampled ROI dark-pixel ratio: 0.0
```

## 9. Current Code Layout

현재 core pipeline과 GFPGAN ROI postprocess는 `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325` 아래로 모았다.

Core LipSyncAnim side:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\scripts\wav2npy_layer6.py
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\scripts\prepare_static_liprect_face_root.py
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\scripts\apply_gfpgan_roi_restoration.py
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\stage1_0319\
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\pose_aware_roi_generator\
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\face_ai_blender\
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\lipsync_postprocess\
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\configs\
```

Vendored postprocess dependency:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\vendor\videoretalking\GFPGAN\
```

Checkpoint weight는 아직 repo에 넣지 않는다. 현재 로컬 재현은 `--checkpoint-root C:\VideoRetalking\checkpoints`를 지정하면 되고, 정리 후에는 `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\checkpoints\postprocess\GFPGANv1.3.pth` 또는 `0325\checkpoints\postprocess\GFPGANv1.3.pth`로 복사/다운로드하는 방식을 추천한다.

## 10. Proposed Git Cleanup And Push Plan

실제 push는 아직 하지 않는다. Approval 후에 아래 순서로 진행하는 것을 권장한다.

### 10.1 Remote 확인

제공된 URL `https://github.com/yulAjou/LipSyncAnim/tree/p030610`은 public browser 접근에서는 404로 보인다. Private repo거나 remote branch가 아직 노출되지 않았을 수 있으므로, git auth 기준으로 확인한다.

```powershell
cd C:\LipSyncAnim
git remote -v
git branch --show-current
git fetch origin
git ls-remote --heads origin p030610
```

현재 로컬 확인 결과:

```text
repo: C:\LipSyncAnim
remote: https://github.com/yulAjou/LipSyncAnim.git
branch: p030610
```

### 10.2 현재 dirty worktree 보호

`C:\LipSyncAnim`에는 이미 unrelated dirty state가 있다.

```text
deleted: image_cluster/... 여러 파일
modified: multimodal_embedding/fullface_condition_models.py
modified: multimodal_embedding/infer_maskedface_condition_to_fullface.py
modified: multimodal_embedding/train_maskedface_condition_to_fullface.py
untracked: data.tar
```

이 상태에서 바로 `git add .`를 하면 안 된다. 특히 `data.tar`는 약 58GB라 절대 commit 대상이 아니다.

권장 방식은 clean worktree를 새로 만들어 curated files만 복사하는 것이다.

```powershell
cd C:\LipSyncAnim
git fetch origin
git worktree add C:\LipSyncAnim_push_prep p030610
cd C:\LipSyncAnim_push_prep
git switch -c feature/full-inference-pipeline
```

만약 `origin/p030610`이 존재하고 로컬 `p030610`과 차이가 있다면 다음처럼 remote 기준으로 worktree를 만든다.

```powershell
git worktree add C:\LipSyncAnim_push_prep origin/p030610
cd C:\LipSyncAnim_push_prep
git switch -c feature/full-inference-pipeline
```

### 10.3 추천 repository layout

`0325`를 독립 연구 파이프라인 subtree로 유지하는 안을 추천한다. 기존 root 구조를 크게 뒤엎지 않고, EC2 복원본의 module import도 보존할 수 있다.

```text
0325/
  configs/
    ablations/
    teeth_scalar_a3_arch.yaml
  scripts/
    wav2npy_layer6.py
    prepare_static_liprect_face_root.py
    apply_gfpgan_roi_restoration.py
  src/
    stage1_0319/
    pose_aware_roi_generator/
    face_ai_blender/
  README.md
docs/
  inference_pipeline_demucs_mediapipe_gfpgan_kr.md
requirements-remote-base.txt
.gitignore
```

`apply_restoration_prior.py`는 현재 VideoRetalking의 `third_part.GFPGAN/GPEN` import에 묶여 있다. LipSyncAnim에 넣을 때는 둘 중 하나를 선택해야 한다.

Option A, 권장:

```text
LipSyncAnim-local lightweight GFPGAN ROI restorer로 정리
- mask_base=roi only path에서는 face parser가 필요 없도록 refactor
- pip gfpgan/facexlib dependency 또는 checkpoint downloader 명시
- VideoRetalking third_part 전체 복사는 피함
```

Option B:

```text
VideoRetalking third_part/GFPGAN/GPEN 일부를 vendor copy
- 재현은 빠름
- repo가 무거워지고 원저작권/라이선스 관리가 필요함
```

### 10.4 Copy 대상

승인 후 clean worktree에 복사할 후보:

```text
from C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325:
  configs/
  scripts/wav2npy_layer6.py
  src/stage1_0319/
  src/pose_aware_roi_generator/
  src/face_ai_blender/
  README.md
  requirements-stage1.txt

already migrated into C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325:
  scripts/prepare_static_liprect_face_root.py
  scripts/apply_gfpgan_roi_restoration.py
  src/lipsync_postprocess/
  vendor/videoretalking/GFPGAN/
  docs/FULL_INFERENCE_PIPELINE_KR.md
```

복사하지 않을 것:

```text
runs/
checkpoints/
outputs/
*.pt
*.pth
*.mp4
*.wav
*.m4a
*.npy generated artifacts
data.tar
venv/
.venv/
__pycache__/
.codex/
```

### 10.5 .gitignore 보강안

현재 `.gitignore`에 이미 `data/processed`, `outputs`, `checkpoints`, `venv` 등이 있다. 추가로 다음을 넣는 것을 추천한다.

```gitignore
# 0325 local experiments
0325/runs/
0325/.venv/
0325/**/*.pt
0325/**/*.pth
0325/**/*.ckpt
0325/**/*.mp4
0325/**/*.wav
0325/**/*.m4a
0325/**/__pycache__/

# Large local archives
data.tar
*.tar
*.tar.gz
*.zip

# Local generated media
*.mp4
*.mov
*.avi
*.wav
*.m4a
```

단, repo에 의도적으로 작은 demo media를 넣을 경우에는 `docs/assets/demo/` 같은 whitelist를 별도로 둔다.

### 10.6 Pre-commit 검증

```powershell
cd C:\LipSyncAnim_push_prep

C:\LipSyncAnim\venv\Scripts\python.exe -m py_compile `
  0325\scripts\wav2npy_layer6.py `
  0325\scripts\prepare_static_liprect_face_root.py

$env:PYTHONPATH = "$PWD\0325\src"
C:\LipSyncAnim\venv\Scripts\python.exe -m stage1_0319.infer --help
C:\LipSyncAnim\venv\Scripts\python.exe -m stage1_0319.infer_teeth_scalar --help
C:\LipSyncAnim\venv\Scripts\python.exe -m stage1_0319.combine_geometry_teeth_scalar --help
C:\LipSyncAnim\venv\Scripts\python.exe -m pose_aware_roi_generator.infer_v3 --help
C:\LipSyncAnim\venv\Scripts\python.exe -m face_ai_blender.infer --help

git status --short
git diff --check
```

Large file guard:

```powershell
git diff --cached --name-only | ForEach-Object {
  $p = Join-Path (Get-Location) $_
  if (Test-Path $p) {
    $item = Get-Item $p
    if ($item.Length -gt 50MB) { "$($_) $([math]::Round($item.Length/1MB,2)) MB" }
  }
}
```

### 10.7 Commit strategy

권장 commit 분리:

```text
commit 1: add 0325 stage1, ROI renderer, face blender source/config docs
commit 2: add full inference README and static MediaPipe lip-tight preprocessing
commit 3: add optional GFPGAN ROI restoration postprocess after dependency decision
```

또는 논문 제출용 snapshot이라면 한 commit으로 묶는다.

```text
feat: add demucs-mediapipe full inference pipeline
```

### 10.8 Push 방식

Approval 전에는 실행하지 않는다.

안전한 방식:

```powershell
git push -u origin feature/full-inference-pipeline
```

그 후 GitHub에서 PR 또는 compare로 `p030610`에 merge한다.

직접 `p030610` 업데이트가 필요하다는 승인이 있으면:

```powershell
git push origin HEAD:p030610
```

현재 상태에서는 직접 push보다 feature branch push를 추천한다. 이유는 기존 `C:\LipSyncAnim` worktree가 dirty하고, 공개 browser에서는 target URL이 404로 확인되어 remote branch/auth 상태를 먼저 확인해야 하기 때문이다.

## 11. Direct Perioral Completion 개편

기존 `face_ai_blender`는 비교 기준으로 보존한다. 새 실험 경로는
`0325/src/perioral_completion`에 구현한다. 두 모델의 차이는 다음과 같다.

```text
기존:
GT 또는 generated ROI paste draft
  -> 제한된 residual과 alpha 예측
  -> GFPGAN/Telea/fixed-mask 후처리

신규:
original face with original/generated union-mouth hole
+ frozen ROI renderer predicted draft
+ optional GFPGAN high-frequency detail
+ original/generated lip masks
+ geometry81 + pose6
  -> direct completed perioral RGB
  -> opaque union core + constrained learned feather
```

### 11.1 구현상 핵심 보장

- 원본 입은 모델 입력 전에 union core에서 항상 제거한다. intact original mouth를 입력으로 주지 않는다.
- 모델은 `draft + residual`이 아니라 completed RGB를 직접 출력한다.
- original/generated lip union core의 최종 alpha는 항상 `1`이다.
- alpha network는 core 바깥의 좁은 feather ring만 조절한다.
- feather 바깥 alpha는 항상 `0`이므로 나머지 얼굴은 원본과 정확히 동일하다.
- geometry81과 pose6는 ROI renderer뿐 아니라 completion bottleneck의 FiLM condition에도 들어간다.
- GFPGAN 결과 전체를 정답처럼 붙이지 않고 high-frequency detail condition으로 제공한다.

최종 alpha는 고정 feather `W`와 제한된 예측값 `a`로 계산한다.

```text
A_ring = clamp(W + W(1-W) * 0.25 * tanh(a), 0, 1)
A_core = 1
F = A * completed_RGB + (1-A) * original_RGB
```

`W(1-W)` 항 때문에 예측 보정은 alpha가 `0` 또는 `1`인 endpoint를 변경할 수 없다.

### 11.2 Renderer-error-aware dataset

새 모델은 GT ROI를 draft로 사용하지 않는다. frozen ROI renderer가 만든 실제
`pred_roi_rgb.npy`를 원본 얼굴에 배치하고, 해당 프레임의 원본 얼굴을 target으로
사용한다.

```text
다른 reference ROI + GT geometry81_t + GT pose6_t
  -> frozen ROI renderer
  -> artifact를 포함한 predicted ROI_t
  -> direct completion input

target = intact original face_t
```

데이터 준비 단계에서 ParseNet은 original/generated lip mask를 각각 저장하고,
GFPGAN은 optional detail source를 만든다. 학습 augmentation은 위치, scale, blur,
색감, 검은 border 오차를 predicted source에 추가한다.

프레임 정렬은 엄격하게 검사한다. face, predicted ROI, geometry81, pose6의 개수가
다르면 중단하며 `linspace`로 조용히 resampling하지 않는다. 특히 P5_56처럼
누락 frame index가 있는 데이터는 먼저 index 기준 alignment manifest를 만들어야 한다.

### 11.3 실행 순서

전체 학습 manifest를 한 번에 생성하는 권장 명령:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTHONPATH = $PWD\0325\src

python 0325\scripts\build_perioral_training_dataset.py `
  --face-root data\processed\masked_landmark_out `
  --geometry-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets `
  --pose-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose `
  --roi-root C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image `
  --renderer-checkpoint 0325\runs\pose_aware_roi_generator_v22_gan_texture\checkpoint_best.pth `
  --checkpoint-root C:\VideoRetalking\checkpoints `
  --output-root 0325\runs\perioral_completion_dataset `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --train-videos P1_1 P1_44 P1_47 P1_43 P7_3 P8_70 P5_3 P4_70 P1_8 P1_72 P1_64 P1_16 `
  --val-videos P8_143 P8_132
```

현재 로컬에서 생성된 manifest는 train 666프레임, val 94프레임이다. 모든 clip은
face, GT geometry81, pose6, GT ROI frame index가 완전히 일치하는 데이터만 사용했다.
중단 후에는 동일 명령 끝에 `--resume`을 추가한다.

이미 생성된 단일 `pred_roi_rgb.npy`만 manifest에 추가하려면 다음 명령을 쓴다.

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTHONPATH = $PWD\0325\src

python 0325\scripts\prepare_perioral_completion_dataset.py `
  --face-root data\processed\masked_landmark_out `
  --video-id P8_57 `
  --roi-npy <pred_roi_rgb.npy> `
  --geometry <geometry81.npy-or-directory> `
  --pose <pose6.npy-or-directory> `
  --output-root 0325\runs\perioral_completion_dataset `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --split train `
  --checkpoint-root C:\VideoRetalking\checkpoints

python 0325\scripts\train_perioral_completion.py `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --out-dir 0325\runs\perioral_completion_v1

python 0325\scripts\infer_perioral_completion.py `
  --checkpoint 0325\runs\perioral_completion_v1\best.pt `
  --manifest 0325\runs\perioral_completion_dataset\manifest.jsonl `
  --split val `
  --output 0325\runs\perioral_completion_v1\val.mp4
```

### 11.4 실제 학습 결과

train 666프레임, val 94프레임으로 40 epoch 학습했다. validation loss와 PSNR이
가장 좋았던 epoch는 30이며 `best.pt`가 이 checkpoint를 가리킨다. 35~40 epoch에서는
train 성능은 계속 좋아지지만 validation 성능은 소폭 악화되어 약한 overfitting이 보인다.

```text
best epoch: 30
validation loss: 0.08914
validation PSNR, batch 평균: 33.71 dB
last epoch validation loss: 0.09264
last epoch validation PSNR: 33.30 dB
```

동일한 94개 validation frame 전체를 누적 MSE 기준으로 다시 계산한 raw/completion 비교:

| 영역 | Raw predicted draft | Direct completion |
|---|---:|---:|
| Full PSNR | 26.02 dB | 33.25 dB |
| Union core PSNR | 15.63 dB | 20.23 dB |
| Feather ring PSNR | 16.75 dB | 36.94 dB |
| Full MAE | 0.01313 | 0.00323 |

```text
0325/runs/perioral_completion_v1/best.pt
0325/runs/perioral_completion_v1/val_raw_vs_completion_metrics.json
0325/runs/perioral_completion_v1/P8_143_completion_best.mp4
0325/runs/perioral_completion_v1/P8_143_raw_vs_completion_vs_gt.mp4
```

시각적으로 rectangular patch와 경계 색 차이는 크게 감소한다. 다만 일부 frame의
completed mouth가 GT보다 평균적인 입 모양으로 수렴한다. 따라서 다음 ablation은
generated lip landmark consistency, raw-source structure preservation, teeth consistency loss를
추가해 direct completion이 geometry81 제어를 약화시키지 않는지 검증해야 한다.

현재 구현은 frame-wise다. temporal feature/flow loss와 P5_56 index-aligned inference는
별도 후속 실험으로 남긴다.

### 11.5 Region-preserving perioral completion

Direct completion은 ROI seam 제거에는 효과적이지만 generated mouth 전체를 다시 회귀하므로
치아와 입술의 고주파가 평균화될 수 있다. 이를 방지하기 위해 다음과 같이 역할을 분리한다.

```text
M_keep = adaptive erosion(generated mouth)
M_hole = original mouth - M_keep
M_ring = generated inner transition + union outer feather

GFPGAN restored mouth -> M_keep에서 정확히 보존
learned completion    -> union - M_keep 영역만 복원
learned RGB residual  -> M_ring에서만 제한적으로 적용
original face         -> 나머지 영역 유지
```

384 px face crop 기준 설정은 `keep_erode=8`, `keep_feather=6`이다. 작은 닫힌 입에서는
adaptive erosion이 자동으로 반경을 줄여 M_keep이 사라지지 않게 한다. 새 구조에서는 source
shift/scale augmentation을 비활성화한다. 이 augmentation은 1~3 px 크기의 치아 디테일을
target과 어긋나게 하여 source를 평균화하도록 학습시키기 때문이다.

Clean fine-tuning 결과는 epoch 10이 best였으며 validation total loss는 0.12680에서
0.12280으로, inner+outer ring loss는 0.03942에서 0.03620으로 감소했다.

```text
checkpoint: 0325/runs/perioral_completion_region_v3_clean/best.pt
P5_56: 0325/runs/perioral_completion_p5_56/P5_56_region_v3_clean_best_with_audio.mp4
comparison: 0325/runs/perioral_completion_p5_56/P5_56_direct_vs_region_v3_clean_vs_gt_with_audio.mp4
```

P5_56에서는 direct completion보다 치아와 구강 내부 디테일이 유지된다. 다만 GFPGAN 입
형상과 completion shell 차이가 큰 프레임에는 작은 내부 transition이 남을 수 있다. 다음
ablation은 ParseNet class 10(mouth interior)과 class 11/12(upper/lower lip)를 분리해
M_keep을 semantic하게 구성하는 것이다.

### 11.6 Stage별 blending visualization

![P5_56 region-preserving blending pipeline](assets/P5_56_region_v3_blending_pipeline_sheet_frame0088.png)

위 시트는 P5_56 frame 88을 동일한 384×384 model 좌표계에서 표시한다.

1. **Inputs**: 원본 얼굴 `O`, raw ROI draft `R`, GFPGAN 복원 `G`, original/generated mouth mask와 union support를 보여준다.
2. **Region partition**: `M_keep`, `A_keep`, `M_hole`, completion support, inner/outer ring을 분리해 표시한다.
3. **Learned synthesis**: network completion `C`, 보존되는 `G × A_keep`, completion 적용부, source face `S`, ring에만 적용되는 `delta_RGB`, 최종 alpha를 보여준다.
4. **Output comparison**: 기존 direct completion, region-preserving 결과, GT를 전체 얼굴과 mouth zoom으로 비교한다.

합성식은 다음과 같다.

```text
S  = A_keep * G + (1 - A_keep) * C
F0 = A_union * S + (1 - A_union) * O
F  = clip(F0 + max(M_inner_ring, M_outer_ring) * delta_RGB)
```

`M_keep core` 내부는 GFPGAN pixel을 정확히 유지한다. `C`는 원래 입을 지워야 하는 hole과
keep 바깥 completion support를 담당하며, bounded `delta_RGB`는 두 transition ring에만
적용된다.
