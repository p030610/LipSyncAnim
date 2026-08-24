# VideoReTalking vs LipSyncAnim 품질 차이 아키텍처 분석

작성일: 2026-07-08  
비교 대상:

- VideoReTalking 로컬 프로젝트: `C:\VideoRetalking`
- LipSyncAnim 복원 프로젝트: `C:\LipSyncAnim_EC2_Restore\LipSyncAnim`
- LipSyncAnim 복원 데이터: `C:\LipSyncAnim_EC2_Restore\data`

## 0. 핵심 결론

VideoReTalking과 LipSyncAnim은 겉으로는 둘 다 lip-sync 파이프라인이지만, 실제 목표 함수와 표현 방식이 다르다.

VideoReTalking은 **photoreal retalking**이 목표다. 얼굴을 FFHQ 스타일로 정렬하고, 3DMM 기반 canonical-expression 안정화, 이미지 기반 audio-to-lip 생성, StyleGAN 계열 고해상도 enhancement, GFPGAN/GPEN/face parsing/Poisson blending까지 이어지는 다단계 이미지 생성 시스템이다.

LipSyncAnim은 **제어 가능한 mouth representation**이 목표다. 현재 최종 경로는 `audio -> 40 mouth points + teeth scalar -> 192px ROI renderer -> face residual blender`다. 제어성은 훨씬 좋지만, 중간 표현이 81D geometry로 좁아지면서 치아 모양, 혀, 입안 그림자, 입술 주름, wetness, 비대칭 texture 같은 고주파 시각 정보가 사라진다.

따라서 현재 품질 차이의 가장 큰 원인은 다음 4개다.

1. **표현 병목**: VideoReTalking은 이미지 feature/dense flow/style code를 유지하지만, LipSyncAnim은 `40x2 + 1` 값으로 입 내부 appearance를 압축한다.
2. **학습 target 병목**: LipSyncAnim의 processed ROI target 자체가 작은 crop을 192로 키운 경우가 많아, supervised renderer가 선명한 HR mouth를 배울 근거가 부족하다.
3. **강한 얼굴 prior 부재**: VideoReTalking은 GFPGAN, GPEN, face parser, StyleGAN류 ENet을 후단에 붙인다. LipSyncAnim의 face blender는 local residual 보정기라 복원 capacity가 제한적이다.
4. **정렬/합성 방식 차이**: VideoReTalking은 FFHQ 정렬, STIT paste, face parsing mask, Laplacian/Poisson blending을 결합한다. LipSyncAnim은 dark-hole mask와 ROI bbox paste에 크게 의존한다.

한 줄로 요약하면, **VideoReTalking은 흐린 mouth를 만들고 복원하는 모델이 아니라, 처음부터 강한 얼굴 생성/복원 prior 안에서 mouth를 재합성하는 시스템**이다. 반면 현재 LipSyncAnim은 **정확한 geometry control을 작은 ROI 이미지로 번역한 뒤 얼굴에 붙이는 시스템**이라 photorealism에서 구조적 손실이 생긴다.

## 1. 확인한 로컬 근거

VideoReTalking 주요 파일:

- `C:\VideoRetalking\inference.py`
- `C:\VideoRetalking\models\DNet.py`
- `C:\VideoRetalking\models\LNet.py`
- `C:\VideoRetalking\models\ENet.py`
- `C:\VideoRetalking\models\base_blocks.py`
- `C:\VideoRetalking\utils\inference_utils.py`
- `C:\VideoRetalking\utils\ffhq_preprocess.py`
- `C:\VideoRetalking\utils\alignment_stit.py`

LipSyncAnim 주요 파일:

- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\docs\CURRENT_TOTAL_PIPELINE_KR.md`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\docs\ROI_GENERATOR_ACCURACY_SUMMARY.md`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\stage1_0319\models\stage1_model.py`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\stage1_0319\models\audio_encoder.py`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\stage1_0319\models\structured_decoder.py`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\pose_aware_roi_generator\model.py`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\pose_aware_roi_generator\model_v3.py`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\pose_aware_roi_generator\rasterizer.py`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\face_ai_blender\model.py`
- `C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\src\face_ai_blender\dataset.py`

## 2. 전체 파이프라인 비교

### VideoReTalking

```text
input face video/image
  -> FFHQ-style face crop/alignment at 512
  -> keypoint extraction
  -> 3DMM coefficient extraction
  -> DNet canonical-expression stabilization
       MappingNet: 3DMM sequence -> descriptor
       WarpingNet: dense flow -> warped image
       EditingNet: warped image + input -> stabilized face
  -> audio mel chunks
  -> LNet low-res audio-driven mouth synthesis
       visual encoder: masked/cropped face + reference face
       audio encoder: mel -> descriptor
       decoder: FFC/ADAIN residual blocks
  -> ENet high-res style enhancement
       reference style encoder
       StyleConv/ToRGB upsampling
  -> GFPGAN mouth restoration
  -> faceparser mouth mask
  -> Laplacian pyramid blend
  -> GPEN/Poisson face enhancement
  -> STIT/inverse alignment paste back
  -> ffmpeg mux
```

근거:

- GPEN/GFPGAN 초기화: `inference.py:52-55`
- FFHQ crop 512: `inference.py:90-100`
- 3DMM 추출: `inference.py:112-138`
- DNet stabilization: `inference.py:172-193`
- LNet/ENet lip synthesis: `inference.py:249-257`
- GFPGAN, faceparser, Laplacian, GPEN 처리: `inference.py:288-302`
- STIT crop/paste: `inference.py:367-379`

### LipSyncAnim 현재 최종 경로

```text
audio
  -> Wav2Vec2 layer6 feature [T, 768]
  -> A3_arch_control geometry model
  -> coords80: 40 mouth points x/y

same audio feature
  -> independent teeth scalar regressor
  -> teeth scalar [0, 1]

coords80 + teeth
  -> geometry81

geometry81 + pose6 + reference ROI
  -> pose-aware ROI generator V22/V3
  -> 192x192 RGB mouth ROI

generated ROI + original face crop + masked face crop + masks
  -> Face AI Blender V1
  -> final face crop
```

근거:

- Stage1 output `coords`, `teeth`, `geometry`: `stage1_model.py:10-62`
- decoder output `40x2 + 1`: `structured_decoder.py:24-107`
- raster condition 8채널: `rasterizer.py:9-84`
- pose-aware ROI generator: `model.py:96-145`, `model_v3.py:12-137`
- residual face blender: `face_ai_blender\model.py:44-79`
- dark-hole mask, ROI draft, mask maps: `face_ai_blender\dataset.py:49-247`

## 3. 체크포인트/모델 규모 비교

아래 수치는 로컬 체크포인트에서 모델 본체 state_dict만 분리해 대략 계산한 floating tensor parameter 수다. optimizer state는 제외했다.

| System | Component | File size | Model tensor params |
|---|---|---:|---:|
| VideoReTalking | DNet EMA | 172.07 MB | 22.52M |
| VideoReTalking | LNet | 1463.60 MB | 127.83M |
| VideoReTalking | ENet | 546.70 MB | 80.65M |
| VideoReTalking | GFPGAN | 332.48 MB | 87.14M |
| VideoReTalking | GPEN | 270.93 MB | 71.01M |
| VideoReTalking | face3d recon | 275.48 MB | 24.09M |
| VideoReTalking | ParseNet | 81.38 MB | 21.32M |
| VideoReTalking | RetinaFace | 104.43 MB | 27.35M |
| LipSyncAnim | A3 geometry | 11.82 MB | 3.09M |
| LipSyncAnim | teeth scalar | 11.03 MB | 2.89M |
| LipSyncAnim | ROI V22 generator | 48.27 MB | 11.06M |
| LipSyncAnim | Face blender generator | 24.99 MB | 4.97M |

VideoReTalking의 주요 모델 합은 약 **462M params**이고, LipSyncAnim 최종 경로의 생성/회귀 모델 합은 약 **22M params**다. 단순히 크기 차이만으로 설명할 문제는 아니지만, VideoReTalking은 각 단계에 대규모 pretrained image prior가 붙어 있고, LipSyncAnim은 작은 controlled renderer 계열이라는 점이 수치로도 드러난다.

## 4. 단계별 아키텍처 차이

### 4.1 정렬과 좌표계

VideoReTalking은 초반에 FFHQ-style alignment를 수행한다. 첫 프레임에서 얼굴 landmark를 잡고, eye/mouth geometry 기반 crop rectangle을 만든 뒤 512 기준으로 얼굴을 정렬한다. 이후 256/384 계열 모델 입력으로 처리하면서도 같은 정렬 좌표계를 유지한다.

LipSyncAnim은 mouth ROI와 masked face crop을 별도로 다룬다. ROI generator는 `geometry81 + pose6 + reference ROI`의 192 domain에서 동작하고, face blender는 384 face crop에서 dark-hole mask를 찾아 ROI를 다시 붙인다. 이 구조는 제어하기 쉽지만, 다음 mismatch가 생긴다.

- ROI 좌표계와 face crop 좌표계가 다르다.
- bbox/mask가 frame마다 조금씩 흔들리면 ROI placement jitter가 생긴다.
- 작은 ROI를 face crop 구멍에 맞추며 stretch/crop/pad interpolation 손실이 생긴다.
- mouth shape 오차와 paste bbox 오차가 합쳐진다.

### 4.2 중간 표현의 정보량

VideoReTalking의 DNet은 3DMM expression/pose/crop sequence를 descriptor로 만들고, dense flow field를 예측해 이미지를 warp한 뒤 editing network로 보정한다. 즉 motion은 3DMM으로 제어하지만, 실제 appearance는 이미지 feature와 dense warp 안에 계속 남아 있다.

LipSyncAnim Stage1은 audio에서 `40 mouth points x/y + teeth scalar`를 만든다. 이 표현은 명시적이고 제어 가능하지만, photoreal mouth에 필요한 다음 정보를 담지 못한다.

- 치아 개별 형태, 치열, 잇몸 경계
- 혀 위치와 색
- 입안 어두운 cavity의 깊이/그림자
- 윗입술/아랫입술 texture, wrinkle, highlight
- speaker-specific asymmetric mouth fold
- occlusion ordering
- motion blur와 frame-level exposure variation

따라서 ROI generator는 `geometry81`에서 사라진 appearance를 reference ROI와 학습 prior로 다시 hallucinate해야 한다. 여기서 품질 손실이 구조적으로 발생한다.

### 4.3 Canonicalization/stabilization

VideoReTalking은 lip-sync 전에 DNet으로 expression을 canonical center나 smile expression으로 안정화한다. `inference.py:187-190`에서 expression coefficient를 덮어쓴 뒤 DNet을 통과시킨다. 이 단계는 원본 얼굴의 표정/입 상태/pose variation을 줄여 LNet이 더 쉬운 문제를 풀게 만든다.

LipSyncAnim은 canonical geometry와 pose6를 쓰지만, full-face dense expression normalization은 없다. 즉 입 모양 좌표는 canonical하더라도, 실제 reference ROI/face crop의 texture와 주변 얼굴 상태는 그대로 남는다. 이 때문에 ROI renderer와 blender가 다음을 동시에 해결해야 한다.

- canonical geometry를 current pose view로 변환
- speaker-specific mouth texture를 유지
- target frame의 lighting/blur에 맞춤
- hole mask와 seam 처리

VideoReTalking은 이 문제를 DNet/ENet/restoration으로 나눠서 푼다. LipSyncAnim은 대부분 ROI generator와 local residual blender에 몰려 있다.

### 4.4 Audio-to-visual 합성

VideoReTalking LNet은 mel audio와 face image를 같이 입력으로 받는다. Visual encoder는 masked/cropped input과 reference를 별도 downblock으로 인코딩하고, 후반부에서 cross-attention/Transformer와 reference feature concat을 쓴다. Decoder는 FFC/ADAIN residual block과 skip connection으로 이미지를 생성한다.

LipSyncAnim Stage1은 Wav2Vec2 feature window를 Conv1d temporal encoder로 처리하고, latent에서 graph-like node decoder로 40개 point를 낸다. 이 자체는 좋은 geometry regressor지만, 이미지 생성기는 아니다. 즉 audio-to-image 경로가 다음처럼 분리된다.

```text
audio -> geometry error
geometry -> ROI rendering error
ROI -> face blending error
```

VideoReTalking은 audio와 visual feature가 같은 generator 안에서 만난다.

```text
audio + reference/masked face -> generated face/mouth image
```

이 차이는 매우 크다. LipSyncAnim은 Stage1 오차가 작아도, 작은 geometry 오차가 치아/입술 경계에서는 큰 시각 오차로 증폭된다.

### 4.5 High-resolution/detail generation

VideoReTalking ENet은 frozen LNet의 low-res output을 style-based generator로 키운다. reference face를 256으로 인코딩해 style code를 만들고, StyleConv/ToRGB로 96 -> 192 -> 384 계열 업샘플링을 수행한다. 즉 저해상도 입 움직임 위에 speaker-specific texture를 다시 입힌다.

LipSyncAnim ROI V22/V3는 V1 coarse renderer 뒤에 detail enhancer를 붙인다. V3는 reference high-pass를 texture gate로 복사하는 경로도 있다. 하지만 이 enhancer는 여전히 192 ROI target을 supervised로 맞추는 local residual 성격이다. VRT의 ENet/GFPGAN/GPEN처럼 대규모 얼굴 복원 prior를 쓰는 구조는 아니다.

### 4.6 Blending/post-processing

VideoReTalking은 generated patch를 넣은 뒤 GFPGAN으로 mouth region을 복원하고, faceparser로 mouth mask를 만들고, Laplacian pyramid blending을 적용한 뒤 GPEN/Poisson blending을 수행한다.

LipSyncAnim face blender는 `draft + residual * alpha` 구조다. 코드 주석 그대로 “full face를 새로 replace하지 않고 draft 위 local residual을 soft mouth mask 안에 적용”한다. 이 설계는 identity/background 보존에는 좋지만, 입력 draft가 흐리거나 치아 구조가 틀리면 복원 한계가 분명하다.

## 5. LipSyncAnim 기존 정량 진단

### 5.1 ROI target 자체의 선명도 문제

`P5_56_source_crop_vs_processed_roi_sharpness_summary.json` 기준:

| Metric | Source crop 192 median | Processed ROI 192 median | Ratio |
|---|---:|---:|---:|
| Laplacian variance | 2308.29 | 76.56 | source/processed median 24.24x |
| Gradient mean | 33.49 | 19.18 | source/processed median 1.72x |

이 수치는 매우 중요하다. 같은 192로 맞춰도 source crop 쪽 고주파가 processed ROI보다 훨씬 많다. 즉 현재 ROI generator가 배우는 target 자체가 이미 강하게 smoothing된 상태일 가능성이 크다.

`ROI_GENERATOR_ACCURACY_SUMMARY.md`의 P8_57 진단도 같은 결론이다.

- native ROI median width 118, median height 57
- 192보다 작은 frame 비율 100%
- 예시 `P8_57_f133`: native `126x71`, Laplacian variance 24.76
- 192 Lanczos upscale 후 Laplacian variance 3.65

따라서 ROI generator loss를 아무리 조정해도, supervised target이 흐리면 모델은 흐린 mouth를 잘 재현하는 방향으로 수렴한다.

### 5.2 P5_56 Stage1은 어느 정도 맞지만 end-to-end ROI에서 떨어짐

`P5_56_a3_arch_plus_independent_teeth_scalar_vs_gt_summary.json`:

- coord MSE: 0.00266
- coord MAE: 0.04111
- teeth MAE: 0.06773
- teeth corr: 0.88979

Stage1 teeth/geometry가 완전히 나쁜 것은 아니다. 하지만 ROI compare로 가면:

- V1 GT ROI compare: mean MSE 0.00966, mean PSNR 20.15
- A3 end-to-end pred geometry ROI compare: mean MSE 0.01333, mean PSNR 18.75

즉 품질 하락은 Stage1만의 문제가 아니라, `geometry -> RGB ROI -> face blend` 구간에서 상당히 커진다.

### 5.3 V22도 perceptual은 좋아지지만 sharpness ceiling은 낮음

`ROI_GENERATOR_ACCURACY_SUMMARY.md`의 P8_57 비교:

| Model | MSE | MAE | PSNR | Gradient ratio | LPIPS Alex |
|---|---:|---:|---:|---:|---:|
| V1 coarse renderer | 0.007725 | 0.067520 | 21.121 | 0.798 | 0.203000 |
| V22 texture/GAN | 0.009113 | 0.072687 | 20.403 | 0.802 | 0.185428 |

V22는 LPIPS가 개선되지만 pixel metric은 떨어지고, gradient ratio도 사람 눈에 충분히 선명해질 정도는 아니다. 이것도 “architecture가 약하다”라기보다, current ROI target과 표현 병목이 만든 ceiling으로 보는 것이 맞다.

## 6. 왜 VideoReTalking이 더 좋아 보이는가

### 이유 1. 이미지 feature를 버리지 않는다

VideoReTalking은 DNet/LNet/ENet 모두 이미지 feature를 계속 들고 간다. Audio는 mouth motion을 drive하지만, texture는 reference image와 face prior에서 온다. 반면 LipSyncAnim은 audio를 먼저 81D geometry로 접는다. 이 순간부터 texture 복원은 추론 문제가 아니라 hallucination 문제가 된다.

### 이유 2. Dense flow가 있다

DNet은 `flow_field`를 예측하고 `warp_image`를 만든다. 입술 주변 texture는 새로 그리는 것이 아니라 먼저 움직여 놓고, editing net이 보정한다. LipSyncAnim ROI generator는 heatmap condition에서 RGB를 직접 생성한다. Reference high-pass copy가 있더라도 dense correspondence가 약하다.

### 이유 3. 고해상도 face prior가 있다

VideoReTalking의 ENet/GFPGAN/GPEN은 얼굴/입의 자연스러운 texture manifold를 이미 알고 있다. LipSyncAnim의 ROI generator와 face blender는 프로젝트 데이터의 ROI/face crop domain에서 supervised로 배운다. 데이터가 작거나 target이 흐리면 그 이상을 복원하기 어렵다.

### 이유 4. Mask와 blend가 의미론적이다

VideoReTalking은 face parser로 mouth 관련 class mask를 얻고, Laplacian/Poisson blending을 한다. LipSyncAnim은 masked frame의 어두운 구멍을 connected component로 찾고, 그 bbox에 ROI를 fit한다. heuristic mask는 빠르고 실용적이지만, 입술 경계/치아/입안 semantic을 알지 못한다.

### 이유 5. 모델 capacity보다 objective가 다르다

LipSyncAnim의 목적은 논문/시스템 관점에서 매우 좋은 “controllable representation”이다. VideoReTalking의 목적은 photoreal output이다. 현재 LipSyncAnim을 VideoReTalking급 visual quality로 보이게 만들려면, 제어 표현 뒤에 **photoreal renderer/restorer layer**가 추가되어야 한다.

## 7. 품질 저하 원인 우선순위

### P0. 81D geometry bottleneck

가장 근본적인 문제다. `40x2 + teeth scalar`는 mouth aperture와 lip contour 제어에는 충분하지만, photoreal RGB 생성에는 부족하다.

개선 방향:

- geometry81을 유지하되, reference texture warp/dense flow branch를 추가한다.
- mouth interior latent를 별도 예측한다. 예: tongue/teeth/cavity code, speaker-specific dental code.
- ROI renderer에 optical-flow supervised loss나 correspondence loss를 넣는다.

### P0. Low-resolution processed ROI target

현재 processed ROI가 source crop보다 훨씬 흐리다. 이 상태로는 renderer가 선명한 output을 학습하면 오히려 GT와 멀어질 수 있다.

개선 방향:

- processed ROI 대신 원본 face crop에서 high-res mouth crop을 재생성한다.
- ROI target을 192가 아니라 256/384로 올린다.
- 원본 crop affine/bbox를 저장해 ROI와 face crop 좌표계를 하나로 통일한다.

### P0. Restoration prior 부재

V22 detail/GAN enhancer와 face_ai_blender GAN은 작은 PatchGAN 수준이다. VideoReTalking의 GFPGAN/GPEN처럼 얼굴 복원에 특화된 pretrained prior가 없다.

개선 방향:

- 우선 실험으로 LipSyncAnim final face crop 뒤에 GPEN/GFPGAN/CodeFormer 계열을 붙여 ceiling을 본다.
- 단, 치아/입 모양 hallucination 위험이 있으므로 raw metric과 enhanced demo를 분리해야 한다.

### P1. Dense canonicalization 부재

VideoReTalking은 DNet으로 expression을 안정화한 후 lip-sync한다. LipSyncAnim은 geometry는 canonical이지만 image domain canonicalization이 없다.

개선 방향:

- 3DMM/DECA/MediaPipe 3D face 기반 canonical face crop을 만들고, mouth ROI를 canonical domain에서 학습한다.
- pose/view deformation을 raster map이 아니라 learned dense warp로 처리한다.

### P1. Blender가 너무 보수적임

ResidualFaceBlender는 identity 보존에는 좋지만, draft가 틀리면 크게 고치기 어렵다.

개선 방향:

- residual-only가 아니라 `masked face + generated ROI + reference`에서 mouth region을 직접 재생성하는 generator를 추가한다.
- alpha를 soft mask에만 제한하지 말고, semantic lip/mouth/skin 영역별 alpha를 학습한다.
- face parser 기반 mask를 사용한다.

### P1. Temporal consistency

LipSyncAnim은 Stage1, ROI renderer, bbox/mask, blender가 분리되어 있어 각 단계의 작은 jitter가 최종 영상에서 눈에 띈다. VideoReTalking도 완벽하지는 않지만, detection smoothing, canonical stabilization, aligned crop pipeline이 누적 jitter를 줄인다.

개선 방향:

- ROI generator에 temporal window 또는 recurrent/ref sequence conditioning 추가.
- face blender에 optical-flow temporal loss 추가.
- bbox/mask smoothing을 face parser/landmark 기반으로 교체.

## 8. 개선 로드맵

### 8.1 가장 빠른 품질 ceiling 실험

현재 LipSyncAnim output에 VideoReTalking의 후단 복원기와 유사한 prior를 붙여 본다.

```text
LipSyncAnim final face crop
  -> GFPGAN or GPEN or CodeFormer
  -> face parsing mouth mask blend
```

목표는 최종 솔루션이 아니라, “pretrained restoration prior가 붙으면 얼마나 좋아지는가”를 측정하는 것이다. 만약 여기서 품질이 크게 오르면, bottleneck은 ROI renderer만이 아니라 post-restoration 부재에도 있다는 뜻이다.

실험 스크립트:

```powershell
cd C:\VideoRetalking
python scripts\apply_restoration_prior.py `
  --input "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P8_57_english_demucs\P8_57_face_ai_blend_with_audio.mp4" `
  --output "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P8_57_english_demucs_gfpgan_mouth.mp4" `
  --restore-mode gfpgan `
  --blend-scope mouth `
  --crf 14 `
  --preset slow
```

현재 구현은 `GFPGAN -> GPEN face parser mouth/lip mask -> Laplacian masked blend -> audio remux` 흐름이다. `--restore-mode gpen` 또는 `--restore-mode gfpgan_then_gpen`도 가능하게 해 두었다. 이 결과는 raw reconstruction metric에 섞지 않고, visual ceiling/demo 산출물로 분리해서 보는 것이 안전하다.

입 주변 seam/artifact를 더 줄이기 위해 `--background` 옵션도 추가했다. 이 모드는 raw generated face를 최종 배경으로 쓰지 않고, raw generated face에서 복원한 mouth/lip만 original face crop 위에 합성한다. VideoReTalking의 "generated patch를 원본 frame 기준으로 다시 blend"하는 방식에 더 가깝다.

```powershell
python scripts\apply_restoration_prior.py `
  --input "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_face_ai_blend_with_audio.mp4" `
  --background "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\face_ai_blender_v1_infer\P5_56_original_audio\P5_56_original_with_audio.mp4" `
  --output "C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P5_56_original_audio_gfpgan_mouth_on_original_bg.mp4" `
  --restore-mode gfpgan `
  --blend-scope mouth `
  --blend-method laplacian
```

생성된 예시:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P8_57_english_demucs_gfpgan_mouth.mp4
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P8_57_english_demucs_original_vs_gfpgan_mouth.mp4
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\0325\runs\restoration_prior_ceiling\P5_56_original_audio_gfpgan_mouth_on_original_bg.mp4
```

### 8.2 데이터 target 재구축

가장 중요한 장기 개선이다.

```text
original frame / aligned face crop
  -> high-res mouth crop target
  -> exact affine metadata
  -> ROI target 256/384
```

현재 processed ROI 대신 source crop 기반 target을 만들면, renderer가 배울 수 있는 정답의 고주파가 크게 늘어난다.

### 8.3 Geometry-conditioned dense warp renderer

현재 ROI generator:

```text
reference ROI + heatmap condition -> RGB
```

권장 구조:

```text
reference ROI + geometry81 + pose6
  -> dense flow / correspondence
  -> warped reference texture
  -> occlusion/mouth interior generator
  -> RGB ROI
```

입술 texture는 warp로 보존하고, 입안/치아/혀처럼 새로 필요한 부분만 generator가 그리게 해야 한다.

### 8.4 Face-level generator를 residual 보정기보다 강하게

현재 face_ai_blender는 local residual이다. 더 높은 품질을 원하면 다음 구조가 맞다.

```text
masked face crop + reference face + generated ROI + semantic mask
  -> face-level mouth inpainting generator
  -> pretrained face prior / perceptual identity loss
```

이때 identity/background 보존을 위해 전체 얼굴을 바꾸지 않되, mouth semantic region 안에서는 더 과감하게 재생성해야 한다.

### 8.5 VideoReTalking teacher distillation

VideoReTalking 로컬 모델을 teacher로 쓸 수 있다.

```text
same face/audio
  -> VideoReTalking output
  -> LipSyncAnim geometry/control output
  -> train refiner to match VRT visual quality while preserving our geometry
```

장점:

- 실제 photoreal target을 얻는다.
- 우리 controllable geometry를 유지하면서 texture/refinement를 배울 수 있다.

주의:

- teacher artifact를 같이 배울 수 있다.
- VRT output이 ground truth는 아니므로 논문 metric과 demo metric을 분리해야 한다.

## 9. 결론

현재 LipSyncAnim의 낮은 output quality는 단일 버그나 hyperparameter 문제가 아니다. 구조적으로는 다음 문장으로 정리된다.

```text
VideoReTalking:
  image/video retalking system with dense warp + style enhancement + pretrained face restoration

LipSyncAnim:
  controllable mouth geometry system with small ROI rendering + conservative residual blending
```

LipSyncAnim이 VideoReTalking만큼 photoreal해지려면, Stage1 geometry 정확도만 더 올려서는 부족하다. 핵심은 geometry 뒤쪽에 **high-resolution target, dense texture warp, semantic face blending, pretrained restoration prior**를 넣는 것이다.

가장 추천하는 다음 실험 순서는 다음이다.

1. P5_56/P8_57의 source-crop 기반 high-res ROI dataset을 새로 만든다.
2. ROI renderer를 `RGB direct generation`에서 `reference dense warp + residual generation` 구조로 바꾼다.
3. face_ai_blender를 dark-hole residual 보정기에서 semantic mouth inpainting/refinement 모델로 확장한다.
4. GFPGAN/GPEN/CodeFormer 후단을 붙여 visual ceiling을 먼저 측정한다.
5. VideoReTalking output을 teacher로 삼아 LipSyncAnim refiner를 distill하는 실험을 별도로 둔다.

이 방향으로 가면 LipSyncAnim의 장점인 explicit control은 유지하면서, VideoReTalking이 갖고 있는 photoreal prior를 단계적으로 흡수할 수 있다.
