# LipSyncAnim Improved Blending Pipeline README

이 문서는 `P5_56` 실험에서 만든 개선된 blending pipeline을 설명한다. 핵심 목표는 LipSyncAnim의 explicit geometry/teeth control은 유지하면서, VideoReTalking식 pretrained restoration prior와 semantic/ROI 기반 blending을 후단에 붙여 visual quality ceiling을 확인하는 것이다.

현재 최종 demo 기준 결과물은 다음 세 가지다.

```text
previous pipeline
with teeth scalar
without teeth scalar
```

최종 clean 3-view 영상:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\three_way_video\P5_56_previous_with_teeth_without_teeth_clean_3view_notion_h264.mp4
```

## 1. 문제 정의

기존 LipSyncAnim 후단은 다음 흐름이었다.

```text
audio
  -> 40 mouth points + teeth scalar
  -> geometry81 = coords80 + teeth
  -> 192x192 mouth ROI generator
  -> face_ai_blender
  -> final face crop
```

이 구조는 제어성이 좋지만, 최종 `face_ai_blender`가 주로 local residual 보정기라서 다음 문제가 남았다.

- 치아, 입안, 입술 경계 texture가 흐려짐.
- mouth ROI 주변 seam/artifact가 생김.
- raw generated face 전체 질감이 original face crop과 다르게 보임.
- frame count가 맞지 않는 소스를 섞으면 mask/ROI가 1-2프레임 밀림.

개선 pipeline은 이 중 texture/artifact 문제를 줄이기 위해 후단에 restoration prior와 2-stage local blending을 붙인 것이다.

## 2. 전체 구조

개선된 pipeline은 다음과 같다.

```text
LipSyncAnim raw face output
  -> GFPGAN restoration
  -> restored face에서 semantic mouth mask 추출
  -> LipSyncAnim masked mouth-hole ROI로 semantic mask 제한
  -> restored mouth만 raw generated face 위에 1차 blend
  -> mouth/ROI 영역만 original background face crop 위에 2차 blend
  -> final restored-on-original-background output
```

더 짧게 쓰면 다음 구조다.

```text
raw generated face
+ GFPGAN restored mouth prior
+ LipSyncAnim mouth-hole ROI
+ original face crop background
-> VRT-ROI 2-stage blend
```

### 2.1 실제 frame 088 기준 blending step

아래 그림은 P5_56 `FRAME 088`에서 실제 개선 pipeline이 어떤 이미지를 어떤 순서로 섞는지 보여준다.

![P5_56 VRT-ROI blending steps](assets/p5_56_vrt_roi_blending_steps_frame088.png)

패널 의미:

```text
1. Raw output
   기존 LipSyncAnim face_ai_blender 결과다.
   입 motion은 들어 있지만, 치아/입술 texture와 seam이 아직 불안정하다.

2. GFPGAN restore
   raw output을 GFPGAN에 통과시킨 결과다.
   이 얼굴 전체를 최종 결과로 쓰지는 않는다.
   목적은 mouth/teeth/lip texture prior를 얻는 것이다.

3. Mouth mask
   GFPGAN restored frame에서 face parser로 semantic mouth mask를 얻고,
   LipSyncAnim mouth-hole ROI bbox 안으로 제한한 mask다.

4. Restored on raw
   1차 blend 결과다.
   GFPGAN restored mouth만 raw output 위에 얹는다.

5. Original bg
   corrected 167-frame original/background face crop이다.
   최종 얼굴의 피부, 눈, 안경, 배경 기준이 된다.

6. Final output
   2차 blend 결과다.
   restored-on-raw의 mouth/ROI 영역만 original bg 위에 얹는다.
```

따라서 핵심은 `GFPGAN face 전체를 쓰는 것`이 아니라, `GFPGAN이 복원한 mouth region만 original face crop 위에 국소적으로 붙이는 것`이다.

## 3. 핵심 아이디어

### 3.1 Raw output 전체를 믿지 않는다

기존 raw `face_ai_blender` 결과는 입 모양 motion은 어느 정도 따라가지만, 얼굴 전체 질감이나 입 주변 artifact가 남는다. 개선 pipeline에서는 raw face를 최종 배경으로 쓰지 않는다.

raw face는 다음 용도로만 쓴다.

```text
1. GFPGAN에 넣을 input
2. restored mouth를 얹는 1차 중간 canvas
```

최종 배경은 corrected original face crop video를 쓴다.

### 3.2 GFPGAN 얼굴 전체를 쓰지 않는다

GFPGAN output 전체를 쓰면 identity나 안경/피부 texture가 변할 수 있다. 그래서 GFPGAN output에서 입/입술/치아에 해당하는 부분만 semantic mask로 추출한다.

```text
GFPGAN restored face
  -> face parser mouth classes
  -> mouth/lip semantic mask
```

### 3.3 Semantic mask를 LipSyncAnim ROI로 제한한다

face parser가 잡은 mouth semantic mask를 그대로 쓰면 너무 넓게 퍼질 수 있다. 그래서 LipSyncAnim의 `masked` crop에 존재하는 검은 mouth-hole을 찾아 bbox를 만든 뒤, semantic mouth mask를 이 bbox 안으로 제한한다.

```text
masked face crop
  -> dark hole mask threshold
  -> largest connected component
  -> mouth-hole bbox
  -> bbox expand
  -> optional top trim for nose protection
  -> semantic mouth mask gate
```

P5_56에서 사용한 대표 설정:

```text
--mask-source vrt_roi
--roi-bbox-expand 1.35
--roi-mask-top-trim 0.0
--mask-dilate 7
--mask-blur 13
--blend-method laplacian
```

정지 portrait나 코와 입의 거리가 가까운 crop에서는 ROI bbox 상단이 코 하단을 덮을 수 있다. 이 경우 `--roi-mask-top-trim 0.15~0.25`로 expanded bbox의 위쪽 일부를 잘라 코 영역을 original background로 유지한다.

### 3.4 2-stage blending

최종 blending은 한 번에 끝내지 않는다.

1차:

```text
GFPGAN restored mouth -> raw generated face
```

2차:

```text
restored-on-raw mouth/ROI -> original background face crop
```

이렇게 하면 GFPGAN의 mouth prior는 가져오되, 얼굴 주변부와 배경은 original crop 기준으로 유지된다.

## 4. 주요 구현 파일

### `0325/scripts/apply_gfpgan_roi_restoration.py`

개선 blending의 핵심 구현이다.

주요 함수:

```text
build_vrt_roi_mouth_mask()
build_vrt_roi_paste_mask()
blend_with_mask()
blend_vrt_roi()
```

역할:

- GFPGAN/GPEN restoration prior 초기화.
- `--mask-source vrt_roi` 모드 처리.
- LipSyncAnim masked crop에서 mouth-hole mask 추출.
- face parser mouth semantic mask 생성.
- Laplacian/Poisson/alpha blend 수행.
- background video 위에 mouth/ROI만 합성.

### `scripts/render_p5_56_teeth_ablation_aligned_diag.py`

진단용 side-by-side 영상을 만드는 스크립트다.

역할:

- original teeth scalar 유지 버전과 teeth scalar 0 버전 비교.
- geometry81 mouth vertices 시각화.
- teeth scalar timeline 시각화.
- source crop mapping과 mouth-hole bbox 표시.
- raw/restored 결과의 alignment 문제 확인.

이 스크립트는 최종 논문/demo footage가 아니라 debug/diagnostic 용도다.

### `scripts/render_blending_pipeline_visualization.py`

README용 blending step 시각화 자료를 생성하는 스크립트다.

생성 파일:

```text
0325/docs/assets/p5_56_vrt_roi_blending_steps_frame088.png
0325/docs/assets/p5_56_vrt_roi_mask_construction_frame088.png
0325/docs/assets/p5_56_vrt_roi_final_sanity_frame088.png
```

역할:

- P5_56 frame 088을 읽는다.
- raw frame, corrected background, masked crop을 같은 frame index로 맞춘다.
- GFPGAN restoration을 한 프레임에 대해 수행한다.
- `build_vrt_roi_mouth_mask()`와 `build_vrt_roi_paste_mask()`로 실제 mask를 만든다.
- 1차 blend와 2차 blend 중간 결과를 이미지로 저장한다.

## 5. P5_56 기준 입력 산출물

### Raw previous pipeline output

기존 pipeline 결과:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_face_ai_blend_silent.mp4
```

스펙:

```text
167 frames
29.97 fps
310x310
```

### Teeth scalar 유지 geometry

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\a3_arch_plus_teeth_scalar_p5_56\P5_56_c\P5_56_a3_arch_plus_independent_teeth_scalar_geometry81.npy
```

형태:

```text
shape = (167, 81)
coords = geometry[:, :80]
teeth = geometry[:, 80]
```

P5_56 기준 teeth scalar 통계:

```text
min  = 0.001189
max  = 0.999198
mean = 0.351052
```

### Teeth scalar 0 ablation geometry

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\P5_56_a3_arch_plus_independent_teeth_scalar_teeth0_geometry81.npy
```

형태:

```text
shape = (167, 81)
geometry[:, 80] = 0.0
```

### Corrected original background

최종 restored pipeline에서는 original face crop background가 필요하다.

사용한 corrected background:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_original_167_bgfix_silent.mp4
```

주의:

기존에 `P5_56_original_167_silent.mp4`라는 이름의 파일이 있었지만 실제로는 61프레임이었다. 이 파일을 background로 쓰면 `apply_restoration_prior.py`가 background가 끝난 뒤 마지막 frame을 반복하기 때문에 59-61프레임 이후 얼굴이 멈춰 보인다.

따라서 P5_56 restored 결과는 반드시 `bgfix` background를 기준으로 해석해야 한다.

## 6. Frame alignment 정책

P5_56에서는 source crop 수와 inference frame 수가 다르다.

```text
masked/original crop count = 166
geometry/ROI/video frames  = 167
```

따라서 masked/original crop은 167프레임으로 resample해서 사용한다.

```python
idx = np.rint(np.linspace(0, len(paths) - 1, 167)).astype(np.int64)
```

대표 mapping:

```text
FRAME 001 -> crop_f0_p1_mask.jpg
FRAME 086 -> crop_f84_p1_mask.jpg
FRAME 088 -> crop_f86_p1_mask.jpg
FRAME 106 -> crop_f104_p1_mask.jpg
FRAME 116 -> crop_f114_p1_mask.jpg
FRAME 126 -> crop_f124_p1_mask.jpg
FRAME 167 -> crop_f165_p1_mask.jpg
```

중요:

`with_audio`로 mux된 165-frame 파일을 restoration이나 diagnostic input으로 쓰면 mask resampling 기준이 달라져 mouth ROI가 밀린다. 품질 판단과 debug에는 167-frame silent source를 기준으로 사용한다.

## 7. VRT-ROI mask 생성 상세

`--mask-source vrt_roi`는 VideoReTalking 후단과 유사하게 semantic mouth mask와 ROI gate를 결합한다.

아래 그림은 mask가 만들어지는 과정을 frame 088 기준으로 보여준다.

![P5_56 VRT-ROI mask construction](assets/p5_56_vrt_roi_mask_construction_frame088.png)

패널 의미:

```text
A. Masked crop
   LipSyncAnim이 mouth patch를 넣기 위해 입 주변을 검게 뚫어둔 crop이다.

B. Dark-hole mask
   masked crop에서 threshold <= 8인 어두운 영역을 찾고,
   가장 큰 connected component를 mouth-hole로 사용한다.

C. ROI bbox
   mouth-hole mask의 bounding box를 확장한 영역이다.
   이 bbox가 semantic mouth mask의 gate 역할을 한다.

D. Semantic mouth
   GFPGAN restored frame에 face parser를 적용한 semantic mask다.
   parser가 입 외 영역에 일부 반응하더라도 이 단계에서는 아직 허용된다.

E. ROI-gated mouth
   D의 semantic mask를 C의 ROI bbox 안으로 clip한 결과다.
   최종적으로 복원 prior를 가져올 영역은 이 local mouth mask다.

F. Paste mask
   ROI-gated mouth mask와 원래 dark-hole gate를 결합하고 dilate/blur를 적용한 mask다.
   이 mask로 2차 blend에서 original background 위에 붙일 영역을 정한다.
```

이 그림에서 중요한 점은 face parser semantic mask를 그대로 믿지 않는다는 것이다. semantic mask가 눈이나 안경 주변에 일부 반응해도, LipSyncAnim의 mouth-hole ROI bbox로 강하게 제한하기 때문에 최종 blend는 입 주변에 국소화된다.

### 7.1 Mouth-hole mask

LipSyncAnim masked crop에서 어두운 영역을 찾는다.

```text
masked_frame_bgr
  -> grayscale
  -> threshold <= 8
  -> connected components
  -> largest component
  -> morphology close
```

이 mask는 LipSyncAnim이 실제로 mouth patch를 넣으려던 위치를 나타낸다.

### 7.2 ROI bbox

mouth-hole mask에서 bbox를 계산하고 expand한다.

```text
hole mask
  -> boundingRect
  -> expand_bbox(scale=1.35)
  -> trim_bbox_top(ratio=--roi-mask-top-trim)
```

이 bbox는 semantic mask가 얼굴 전체로 퍼지는 것을 막는 gate다.
`--roi-mask-top-trim`은 이 gate의 위쪽을 줄이는 옵션이다. 예를 들어 Tracer static portrait에서는 기존 expanded bbox가 코 하단까지 올라가서 `0.20`을 사용했고, upper lip/mouth는 유지하면서 코 변형을 줄였다.

### 7.3 Semantic mouth mask

GFPGAN restored frame에 face parser를 적용한다.

```text
restored_bgr
  -> face_parser.process(restored_bgr, MOUTH_MASK)
  -> semantic mouth mask
```

그 후 semantic mask를 ROI bbox 안에서만 사용한다.

```text
local_mask = semantic[y:y+h, x:x+w]
full_mask[y:y+h, x:x+w] = postprocess(local_mask)
```

semantic mask가 비어 있으면 fallback으로 mouth-hole mask를 사용한다.

### 7.4 Mask postprocess

P5_56에서 사용한 값:

```text
dilate = 7
blur   = 13
```

역할:

- `dilate`: mouth/lip 영역이 너무 작게 잡혀 seam이 생기는 문제 완화.
- `blur`: hard edge를 soft mask로 바꿔 blend 경계를 부드럽게 함.

### 7.5 ROI mouth-hole 기반 mask variant

기본 `vrt_roi`는 다음 mask를 1차 mouth restoration blend에 사용한다.

```text
semantic mouth mask clipped by LipSyncAnim ROI bbox
```

하지만 face parser semantic mask가 눈/안경 쪽에 일부 반응하는 frame이 있을 수 있다. 이 경우 semantic mouth mask 대신 LipSyncAnim의 ROI mouth-hole mask를 primary mask로 쓰는 variant를 사용할 수 있다.

```powershell
--mask-source vrt_roi `
--vrt-mask-base hole
```

지원 옵션:

```text
--vrt-mask-base semantic      # 기존 방식: semantic mouth clipped to ROI bbox
--vrt-mask-base hole          # ROI dark mouth-hole mask를 primary mask로 사용
--vrt-mask-base roi           # expanded ROI bbox 전체를 사용
--vrt-mask-base union         # semantic ROI mask와 hole mask의 union
--vrt-mask-base intersection  # semantic ROI mask와 hole mask의 intersection
--roi-mask-top-trim 0.20      # ROI bbox 상단을 잘라 코/인중 상단 보호
```

차이:

```text
semantic
  장점: 입술/입 semantic boundary를 더 잘 따라갈 수 있음
  단점: parser가 잘못 반응하면 불필요한 영역이 mask에 들어갈 수 있음

hole
  장점: LipSyncAnim이 실제 mouth patch를 넣으려던 ROI에 강하게 고정됨
  단점: semantic lip boundary보다 둔하고, rectangular/patch-like mask가 될 수 있음

roi
  장점: ROI 내부 전체를 붙이므로 semantic miss가 거의 없음
  단점: bbox가 위로 크면 코/인중 상단까지 over-blend될 수 있어 top trim이 필요할 수 있음

union
  장점: semantic이 놓친 mouth-hole 영역까지 포함
  단점: 가장 넓게 붙으므로 over-blend 가능성 있음

intersection
  장점: 가장 보수적이고 국소적
  단점: mask가 너무 작아져 restored mouth prior가 충분히 들어가지 않을 수 있음
```

현재 P5_56 최종 demo는 기존 `semantic` 기반으로 만들었지만, ROI 위치가 안정적이고 parser가 흔들리는 case에서는 `hole` 또는 `union`이 더 안정적일 수 있다.

## 8. 2-stage blend 상세

실제 `blend_vrt_roi()` 흐름은 다음과 같다.

```text
restored_bgr = GFPGAN(raw_bgr)
raw_bgr = LipSyncAnim face_ai_blender output
background_bgr = original face crop
masked_frame_bgr = LipSyncAnim masked crop

mouth_mask, roi_bbox = build_vrt_roi_mouth_mask(...)

restored_on_raw = blend_with_mask(
    restored_bgr,
    raw_bgr,
    mouth_mask,
    method="laplacian",
)

paste_mask = build_vrt_roi_paste_mask(
    masked_frame_bgr,
    mouth_mask,
    roi_bbox,
)

final = blend_with_mask(
    restored_on_raw,
    background_bgr,
    paste_mask,
    method="laplacian",
)
```

### 8.1 1차 blend

```text
GFPGAN restored mouth -> raw generated face
```

목적:

- GFPGAN이 복원한 치아/입술/입안 texture를 raw output에 주입.
- raw generated face의 입 motion과 GFPGAN prior를 결합.

### 8.2 2차 blend

```text
restored-on-raw ROI -> original background
```

목적:

- 얼굴 전체 texture는 original crop을 유지.
- raw/GFPGAN artifact가 눈, 피부, 안경, 배경으로 퍼지는 것을 줄임.
- mouth/ROI 부근만 생성 결과를 사용.

### 8.3 Laplacian blending

기본 blend method:

```text
--blend-method laplacian
```

`blend_with_mask()`는 soft mask가 있을 때 512x512 공간에서 Laplacian pyramid blending을 수행하고, 결과를 원래 frame 크기로 되돌린다.

지원 method:

```text
alpha
laplacian
poisson
laplacian_poisson
```

P5_56 최종 demo에서는 `laplacian`이 가장 안정적이었다.

## 9. P5_56 재현 명령어

### 9.1 With-teeth restored output

```powershell
python scripts\apply_restoration_prior.py `
  --input "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_face_ai_blend_silent.mp4" `
  --background "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_original_167_bgfix_silent.mp4" `
  --output "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P5_56_original_audio_gfpgan_vrt_roi_context_aligned167_bgfix_silent.mp4" `
  --restore-mode gfpgan `
  --blend-scope mouth `
  --mask-source vrt_roi `
  --face-root "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\data\processed\masked_landmark_out" `
  --video-id P5_56 `
  --roi-bbox-expand 1.35 `
  --mask-dilate 7 `
  --mask-blur 13 `
  --blend-method laplacian `
  --crf 14 `
  --preset slow
```

### 9.2 Without-teeth restored output

```powershell
python scripts\apply_restoration_prior.py `
  --input "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio_teeth0\P5_56_face_ai_blend_silent.mp4" `
  --background "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_original_167_bgfix_silent.mp4" `
  --output "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P5_56_original_audio_teeth0_gfpgan_vrt_roi_context_aligned167_bgfix_silent.mp4" `
  --restore-mode gfpgan `
  --blend-scope mouth `
  --mask-source vrt_roi `
  --face-root "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\data\processed\masked_landmark_out" `
  --video-id P5_56 `
  --roi-bbox-expand 1.35 `
  --mask-dilate 7 `
  --mask-blur 13 `
  --blend-method laplacian `
  --crf 14 `
  --preset slow
```

### 9.3 Clean 3-view Notion video

```powershell
$prev = 'C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_face_ai_blend_silent.mp4'
$withTeeth = 'C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P5_56_original_audio_gfpgan_vrt_roi_context_aligned167_bgfix_silent.mp4'
$withoutTeeth = 'C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P5_56_original_audio_teeth0_gfpgan_vrt_roi_context_aligned167_bgfix_silent.mp4'
$wav = 'C:\LipSyncAnim_EC2_Restore\data\lipsync\raw\audio\P5_16khz\P5_56.wav'
$out = 'C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\three_way_video\P5_56_previous_with_teeth_without_teeth_clean_3view_notion_h264.mp4'

$filter = "[0:v]fps=30000/1001,scale=720:720:flags=lanczos,format=yuv420p[v0];[1:v]fps=30000/1001,scale=720:720:flags=lanczos,format=yuv420p[v1];[2:v]fps=30000/1001,scale=720:720:flags=lanczos,format=yuv420p[v2];[v0][v1][v2]hstack=inputs=3,format=yuv420p[v]"

ffmpeg -y -i $prev -i $withTeeth -i $withoutTeeth -i $wav `
  -filter_complex $filter `
  -map "[v]" -map 3:a:0 `
  -c:v libx264 -preset slow -crf 18 `
  -profile:v high -level 5.1 -pix_fmt yuv420p `
  -c:a aac -b:a 192k `
  -movflags +faststart `
  $out
```

## 10. 최종 산출물

### Clean footage

With-teeth:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\example_footage\P5_56_with_teeth_restored_bgfix_footage.mp4
```

Without-teeth:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\example_footage\P5_56_without_teeth_restored_bgfix_footage.mp4
```

Clean 3-view:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\three_way_video\P5_56_previous_with_teeth_without_teeth_clean_3view_notion_h264.mp4
```

### Diagnostic side-by-side

Restored diagnostic with audio, Notion compatible:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\geometry_side_by_side_aligned167\P5_56_teeth_original_vs_teeth0_restored_bgfix_aligned167_geometry_roi_sbs_with_audio_notion_h264.mp4
```

Diagnostic manifest:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\geometry_side_by_side_aligned167\P5_56_teeth_ablation_aligned167_manifest.json
```

### Comparison images

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\comparison_images\P5_56_3view_previous_withteeth_teeth0_contact_sheet.jpg
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\comparison_images\P5_56_3view_previous_withteeth_teeth0_frame088_labeled.png
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\teeth_zero_ablation\P5_56\comparison_images\P5_56_3view_previous_withteeth_teeth0_frame088_clean.png
```

## 11. 품질상 관찰

### 좋아진 점

- mouth 내부 texture가 raw previous보다 선명해짐.
- teeth scalar 유지 버전에서 치아 구조가 더 명확하게 보임.
- original background를 사용하므로 얼굴 전체 artifact가 덜 퍼짐.
- semantic mouth mask와 ROI gate를 결합해 mouth 주변 변화가 더 국소화됨.
- Notion용 H.264 export를 만들면 웹 임베드 호환성이 좋아짐.

### 여전히 남는 한계

- ROI 위치 자체가 틀린 frame에서는 blending만으로 위치 문제가 해결되지 않는다.
- 특히 큰 pose 변화나 입 모양 변화 구간에서 raw ROI/paste가 이미 어긋나 있으면 restored 결과도 그 위치 오차를 일부 상속한다.
- GFPGAN prior는 texture를 좋아지게 하지만, geometry/motion을 새로 맞추지는 않는다.
- 이 pipeline은 visual ceiling/demo layer에 가깝고, 논문용 핵심 모델 개선으로 주장하려면 별도 학습 기반 refiner나 alignment module이 필요하다.

## 12. Troubleshooting

### 12.1 59프레임 이후 얼굴이 멈춘다

원인:

background video가 실제 frame count보다 짧다. `apply_restoration_prior.py`는 background video가 끝나면 마지막 background frame을 재사용한다.

해결:

```text
P5_56_original_167_bgfix_silent.mp4
```

같은 corrected 167-frame background를 사용한다.

### 12.2 mouth ROI가 1-2프레임 밀린다

원인:

165-frame `with_audio` muxed video를 restoration input으로 사용했을 가능성이 높다.

해결:

quality/debug 기준에서는 167-frame silent source를 사용한다.

```text
P5_56_face_ai_blend_silent.mp4
P5_56_original_167_bgfix_silent.mp4
```

### 12.3 Notion에서 mp4가 표시되지 않는다

원인:

OpenCV `VideoWriter`가 만든 `mpeg4 Simple Profile` mp4는 브라우저/Notion에서 안 보일 수 있다.

해결:

H.264/AAC/yuv420p/faststart로 재인코딩한다.

```powershell
ffmpeg -y -i input.mp4 `
  -c:v libx264 -preset slow -crf 18 `
  -profile:v high -pix_fmt yuv420p `
  -c:a aac -b:a 192k `
  -movflags +faststart `
  output_notion_h264.mp4
```

## 13. 해석 기준

이 개선 pipeline은 다음 주장에는 적합하다.

```text
Pretrained restoration prior와 semantic/ROI local blending을 붙이면
LipSyncAnim의 geometry-control output에서도 visual quality ceiling이 크게 올라간다.
```

하지만 다음 주장에는 아직 부족하다.

```text
Core LipSyncAnim model 자체가 VideoReTalking 수준의 photoreal renderer가 되었다.
```

현재 결과는 후단 복원/합성 layer의 효과를 보여주는 실험이다. 다음 구조적 개선은 `face_ai_blender`의 bbox-resize paste를 landmark/affine 기반 paste로 바꾸거나, 81D geometry 뒤에 high-resolution learned refiner를 붙이는 방향이 더 적절하다.

## 14. P5_56 정량 metric

아래 표는 P5_56 원음 기준 결과를 corrected original/background face crop과 비교한 값이다.

Ground truth:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_original_167_bgfix_silent.mp4
```

비교 대상:

```text
Previous raw pipeline
Improved VRT-ROI bgfix, with teeth
Improved VRT-ROI bgfix, teeth=0
```

모든 값은 같은 `167-frame` timeline에서 계산했다.

| Method | Frames | Full PSNR ↑ | Mouth ROI PSNR ↑ | Full SSIM ↑ | Mouth ROI SSIM ↑ | Official LPIPS ↓ | VGG perceptual proxy ↓ | Mouth ROI VGG proxy ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous raw pipeline | 167 | 28.770 | 22.684 | 0.9219 | 0.7771 | N/A | 0.3954 | 0.5247 |
| Improved VRT-ROI bgfix, with teeth | 167 | 29.636 | 22.479 | 0.9442 | 0.7801 | N/A | 0.2679 | 0.5095 |
| Improved VRT-ROI bgfix, teeth=0 | 167 | 29.385 | 22.207 | 0.9434 | 0.7750 | N/A | 0.2685 | 0.5067 |

Delta vs previous raw:

| Method | Δ Full PSNR | Δ Mouth ROI PSNR | Δ Full SSIM | Δ Mouth ROI SSIM | Δ VGG proxy | Δ Mouth ROI VGG proxy |
|---|---:|---:|---:|---:|---:|---:|
| Improved VRT-ROI bgfix, with teeth | +0.865 | -0.205 | +0.0223 | +0.0030 | -0.1275 | -0.0151 |
| Improved VRT-ROI bgfix, teeth=0 | +0.614 | -0.477 | +0.0215 | -0.0020 | -0.1269 | -0.0180 |

해석:

- Full-frame PSNR/SSIM은 새 pipeline이 유리하다. 새 pipeline은 mouth ROI 밖을 corrected original background로 유지하기 때문이다.
- Mouth ROI PSNR은 새 방법에서 약간 낮아진다. PSNR은 pixel-wise metric이라 GFPGAN이 더 자연스러운 texture를 hallucination하면 GT와 픽셀 단위로는 멀어질 수 있다.
- Mouth ROI SSIM은 with-teeth에서 소폭 상승한다.
- VGG perceptual proxy는 full/ROI 모두 새 방법이 낮다. 즉 pixel PSNR보다 perceptual feature 기준에서는 개선이 보인다.
- Official LPIPS는 현재 로컬 환경에 `lpips` package와 learned calibration weight가 없어 계산하지 못했다.
- `VGG perceptual proxy`는 cached ImageNet VGG16 feature L1 distance다. LPIPS가 아니며, 낮을수록 perceptual feature가 가깝다는 보조 지표로만 해석해야 한다.

Metric 산출 파일:

```text
C:\VideoRetalking\metrics\P5_56_blending_metrics.md
C:\VideoRetalking\metrics\P5_56_blending_metrics.csv
C:\VideoRetalking\metrics\P5_56_blending_metrics.json
```

재계산 스크립트:

```text
C:\VideoRetalking\scripts\evaluate_p5_56_blending_metrics.py
```
