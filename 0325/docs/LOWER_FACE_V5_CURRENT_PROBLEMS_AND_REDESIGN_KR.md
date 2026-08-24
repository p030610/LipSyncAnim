# Lower-Face V5 현재 문제와 Identity/Viseme 개선 설계

작성 기준일: 2026-08-20  
분석 대상 checkpoint: `lower_face_texture_v5_full` epoch 16  
문서 상태: 현재 구현 진단 및 다음 renderer 설계안

## 1. 문서 목적

이 문서는 다음 세 가지를 구분해서 정리한다.

1. Lip-only ROI 방식부터 V4/R7까지 이전 구조에 어떤 문제가 있었는가.
2. 현재 exclusive-ownership V5가 무엇을 해결했고, 무엇을 해결하지 못했는가.
3. Lip identity와 저개구 viseme authority를 확보하려면 데이터, 모델, loss,
   평가를 어떻게 변경해야 하는가.

관련 문서:

- [기존 V5 구현 계획](LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN.md)
- [V5 아키텍처](LOWER_FACE_GENERATOR_ARCHITECTURE_V5.md)
- [V5 마스크 계약](LOWER_FACE_MASK_CONTRACT_V5.md)
- [Lower-face 구조 발전 과정](LOWER_FACE_RECONSTRUCTION_EVOLUTION_REVIEW.md)
- [실험 증거 모음](LOWER_FACE_EXPERIMENT_EVIDENCE_GALLERY.md)

이 문서는 위 문서의 과거 실험 기록을 유지하면서, 실제로 학습된 V5
checkpoint와 새 cross-driving 결과를 기준으로 현재 상태를 갱신한다.

---

## 2. 핵심 결론

현재 V5는 이전 구조의 가장 치명적인 문제였던 **두 개의 입술 contour가
동시에 섞이는 현상**을 pixel ownership으로 해결했다. 그러나 이를 위해
reference mouth RGB를 direct-mouth 경로에서 완전히 차단하면서 다음 문제가
새로운 병목으로 드러났다.

1. 생성 입이 source identity의 입술 두께, 색, 주름, 치아 형태를 유지하지 못한다.
2. Target geometry가 입력되어도 최종 RGB 입이 geometry를 충분히 따라가지 않는다.
3. `/i/`, `/ɯ/`, `/u/`, `/w/`, `/s/`처럼 개구도가 작고 차이가 미세한
   viseme이 평균적인 닫힌 입으로 수렴한다.
4. 현재 static V5에는 audio feature가 직접 입력되지 않는다.
5. 현재 PSNR은 same-frame lower-face edit 영역에서 계산되며, 넓은 skin 영역이
   작은 direct-mouth 오류를 희석한다.

따라서 현재 문제는 단순히 `lip identity 부족` 하나가 아니다.

```text
현재 주요 병목
= lip identity 부족
+ geometry/viseme authority 부족
+ oral-cavity 표현 부족
+ same-frame metric과 실제 cross-driving 품질의 불일치
```

현재 checkpoint를 더 오래 학습하면 RGB reconstruction loss는 더 감소할 수 있다.
하지만 모델에 존재하지 않는 identity 경로와 geometry-cycle supervision은 epoch를
늘린다고 생기지 않는다.

---

## 3. 분석 대상 V5의 정확한 식별

현재 분석 대상은 다음 checkpoint다.

```text
checkpoint:
0325/runs/tracer_suseong303_23_v5/checkpoint_best_epoch16_snapshot.pth

architecture:
lower_face_texture_v5_exclusive

parameters:
9,792,489

image size:
320 x 256

base channels:
32

references:
5

coordinate mode:
same_frame_reconstruction

mask contract:
lower_face_exclusive_ownership_v5
```

이 checkpoint는 약 `9.79M` parameter다. 이전 실험에서 사용한 `28.8M`급
generator와 동일한 모델로 간주하면 안 된다.

실제 구현 파일:

- [V5 renderer](../src/lower_face_generator_v2/texture_v5.py)
- [V5 dataset](../src/lower_face_generator_v2/dataset_v5.py)
- [V5 losses](../src/lower_face_generator_v2/losses_v5.py)
- [V5 trainer](../scripts/train_lower_face_texture_v5.py)

---

## 4. 구조 변화와 이전 방식의 문제

### 4.1 Lip-only ROI + post-processing 방식

초기 구조는 lip 또는 rectangular mouth ROI만 생성한 뒤 원본 얼굴에 다시 넣고,
GFPGAN, ProPainter, feathering 등으로 경계를 보정했다.

```text
audio/geometry
  -> raw mouth ROI
  -> original mouth erase
  -> generated mouth insertion
  -> GFPGAN/restoration
  -> feather or Poisson/Laplacian blending
```

#### 해결하려던 문제

- 작은 ROI만 생성해서 source identity와 배경을 최대한 유지한다.
- lip-sync generator가 다룰 공간을 줄인다.
- GFPGAN으로 입술과 치아의 고주파 detail을 복원한다.

#### 실제 문제

- 원본 입이 크게 열렸을 때 원본 mouth 흔적이 generated mouth 밖에 남았다.
- 입만 바꾸고 jaw, chin, cheek tension을 유지해서 발음과 얼굴 살의 움직임이
  서로 모순되었다.
- ROI alignment가 조금만 어긋나도 두 개의 입, ring, 색 차이, rectangular seam이
  나타났다.
- GFPGAN은 잘못된 geometry를 고치는 모델이 아니므로, 잘못 배치된 mouth를
  선명하게 만들 뿐이었다.
- Post-processing이 많아질수록 학습 모델의 실패 원인을 compositor가 가렸다.

결론적으로 lip-only 방식은 작은 수정에는 유리하지만, speech articulation 전체를
모델링하기에는 표현 범위가 너무 좁았다.

### 4.2 Full lower-face completion V2/M3-M9

다음 구조에서는 nose-safe lower-face 전체를 지우고 입술, jaw, chin, perioral
flesh를 함께 생성하도록 확장했다.

#### 개선점

- Lip motion과 jaw/flesh motion을 하나의 completion 문제로 다뤘다.
- HDTF와 VoxCeleb2를 identity-disjoint split으로 결합했다.
- 5개 same-identity reference와 temporal/audio 실험을 도입했다.

#### 실제 문제

- 넓은 영역의 RGB pixel regression이 평균적인 피부와 입을 생성해 결과가 흐렸다.
- Reconstruction loss가 낮아져도 target articulation을 실제로 사용하는지 알 수
  없었다.
- Frame-wise 모델이 temporal 또는 sync loss의 쉬운 경로를 이용할 수 있었다.
- 초기 coordinate와 projection 오류가 RGB generator 문제처럼 보이는 경우가 있었다.

### 4.3 V4B/R7E soft reference/direct mixture

V4에서는 geometry-first structure와 source-space reprojection을 도입했지만,
texture 단계에서 다음과 같은 soft mixture를 사용했다.

```text
completion
= aligned_reference_rgb * reference_skip
+ direct_completion * (1 - reference_skip)
```

#### 개선점

- Target geometry를 source pose와 crop 좌표로 재투영할 수 있게 되었다.
- Reference texture로 identity와 고주파 정보를 보완했다.
- Geometry, teeth, audio를 causal sweep으로 검사하기 시작했다.

#### 치명적 문제

- Aligned reference mouth와 direct generated mouth가 동일 pixel neighborhood에
  동시에 기여했다.
- 두 branch가 입술을 서로 다른 높이에 배치하면 두 contour가 모두 남았다.
- 이후 detail, geometry, audio, temporal adapter는 이미 잘못된 두 입을 refinement할
  뿐이었다.
- Numerical gate를 통과해도 visual single-mouth gate를 통과하지 못했다.

대표 artifact:

![V4/R7 duplicated lip artifact](assets/lower_face_double_lip_artifact_focus.jpg)

### 4.4 Current V5 exclusive ownership

V5는 동일 pixel을 여러 RGB branch가 공유하지 못하게 했다.

```text
D = direct mouth ownership
R = safe reference skin ownership
T = mouth-skin transition ownership
E = lower-face alpha

completed = D * direct_mouth_rgb
          + R * reference_skin_rgb
          + T * transition_rgb

final = source_rgb * (1 - E) + completed * E
```

`D`, `R`, `T`는 상호 배타적이며, nose와 edit 영역 외부는 source pixel을 정확히
유지한다.

#### V5가 해결한 것

- Reference mouth와 generated mouth의 pixel-level soft mixing을 제거했다.
- Ownership overlap과 unassigned edit pixel을 0으로 만들었다.
- Nose와 exterior를 exact source copy로 유지했다.
- 원본 mouth와 target mouth를 swept union 안에서 불투명하게 제거했다.

#### V5가 해결하지 못한 것

- Direct mouth decoder에 source lip identity를 전달하지 않는다.
- Geometry input을 final RGB가 따르도록 강제하지 않는다.
- Audio와 phoneme을 renderer가 직접 보지 않는다.
- Teeth scalar 이외의 구강 내부 상태를 표현하지 않는다.
- Same-frame reconstruction이 실제 cross-driving보다 훨씬 쉬운 과제다.

즉 V5는 **누가 pixel을 소유하는가**는 해결했지만, **그 pixel 안에 누구의 입을
어떤 발음으로 그릴 것인가**는 아직 해결하지 못했다.

---

## 5. 현재 V5의 실제 입력과 출력

### 5.1 입력

```text
source_rgb
source_masked
5 x references_skin_rgb
target_points_px
5 x reference_points_px
geometry81
source/target lip support masks
direct/reference/transition ownership masks
edit union / alpha / nose exclusion
```

주의할 점은 `references_skin_rgb`가 다음과 같이 만들어진다는 것이다.

```text
reference_skin = reference_image * (1 - reference_mouth_mask)
```

따라서 reference에는 피부 identity는 남지만 입술과 구강 identity는 제거된다.

### 5.2 Condition encoder가 실제로 보는 geometry

현재 condition encoder는 다음 12개 spatial channel을 본다.

```text
target heat
lip heat
jaw heat
flesh heat
teeth scalar map
7 exact masks
```

중요한 구현 사실:

```text
geometry81[0:80]은 MLP/vector condition으로 직접 사용되지 않는다.
geometry81[80] teeth score만 scalar map으로 사용된다.
geometry shape는 target_points_px를 rasterize한 heatmap으로만 전달된다.
```

따라서 `/i/`의 좌우 tension과 `/ɯ/`의 중립 저개구처럼 미세한 차이는
downsample된 heatmap에서 약해질 수 있다. 모델은 width, aperture, corner lift,
roundness를 명시적인 scalar 또는 vector로 보지 않는다.

### 5.3 Direct mouth branch

Direct branch는 reference tensor를 보기 전에 독립적으로 계산된다.

```text
source masked features + geometry/mask heatmaps
  -> direct decoder
  -> direct mouth RGB
```

이 구조는 reference articulation leakage를 막는 데는 성공한다. 그러나 source의
입술 색, 두께, 주름, vermilion contour, 치아 형태도 함께 차단한다. 결과적으로
direct decoder는 여러 identity에 대한 평균적인 generic mouth를 생성한다.

### 5.4 현재 학습 loss

실제 epoch 16 checkpoint의 loss 구성은 다음과 같다.

| Loss | Weight |
|---|---:|
| Direct RGB Charbonnier | 2.00 |
| Reference skin RGB Charbonnier | 1.00 |
| Transition RGB Charbonnier | 1.50 |
| Final RGB Charbonnier | 1.00 |
| Mouth edge | 0.35 |
| Transition gradient | 0.25 |
| Exterior exact-copy | 20.00 |
| Nose exact-copy | 20.00 |

현재 static 학습에 없는 항목:

```text
output geometry probe loss
correct-vs-shuffled geometry ranking
lip identity loss
lip/oral perceptual loss
audio conditioning
matched-vs-shuffled audio ranking
16-frame SyncNet loss
temporal consistency loss
```

기존 V5 계획서에는 이 항목들이 후속 milestone로 제안되어 있지만, 현재 epoch 16
static checkpoint에는 아직 적용되지 않았다.

---

## 6. 현재 결과에서 확인된 문제

### 6.1 Same-frame PSNR이 시각 품질보다 높게 보이는 이유

현재 validation PSNR은 전체 얼굴이나 direct mouth만의 PSNR이 아니다.

```text
MSE = sum((final - GT)^2 * edit_union)
    / (sum(edit_union) * 3)

PSNR = -10 * log10(mean sample MSE)
```

Epoch 16 결과:

| Domain | Edit-region PSNR |
|---|---:|
| HDTF | 27.8745 dB |
| VoxCeleb2 | 26.4133 dB |

하지만 audit sample에서 edit 영역의 구성은 다음과 같았다.

| Ownership | Edit 영역 내 비율 |
|---|---:|
| Direct generated mouth | 14.5-18.2% |
| Reference-derived skin | 73.5-78.2% |
| Transition | 7.0-8.3% |

같은 sample의 direct-mouth 최종 PSNR은 `23.35-25.46 dB`였다. 작은 direct-mouth
영역이 전체 squared error의 최대 `61.7%`를 만들었지만, 넓고 쉬운 skin 영역이
평균 MSE를 낮추었다.

시각 자료:

![V5 PSNR calculation area](../runs/lower_face_texture_v5_psnr_audit_epoch16/psnr_area_epoch_016.jpg)

- [PSNR audit report](../runs/lower_face_texture_v5_psnr_audit_epoch16/report.json)
- [PSNR audit script](../scripts/visualize_v5_psnr_area.py)

따라서 현재 지표의 정확한 이름은 `same-frame edit-union PSNR`이어야 한다.
이 값을 cross-driving lip quality로 해석하면 안 된다.

### 6.2 Cross-driving에서 lip identity가 사라짐

Held-out source `AnnMarieBuerkle_0`에 held-out driver `DanKildee_0`의 articulation
delta를 적용한 결과, source-specific lip texture와 치아 identity가 generic하고
흐린 mouth로 바뀌었다.

![V5 epoch 16 cross-driving contact sheet](../runs/lower_face_texture_v5_epoch16_cross_identity/contact_sheet.jpg)

- [4-view review video](../runs/lower_face_texture_v5_epoch16_cross_identity/AnnMarieBuerkle_0_by_DanKildee_0_v5_epoch16_review_with_driver_audio_h264.mp4)
- [Generated result only](../runs/lower_face_texture_v5_epoch16_cross_identity/AnnMarieBuerkle_0_by_DanKildee_0_v5_epoch16_generated_with_driver_audio_h264.mp4)
- [Cross-driving report](../runs/lower_face_texture_v5_epoch16_cross_identity/report.json)

이 테스트는 source neutral geometry에 driver articulation delta를 더하고 source
frame의 projection을 사용했다.

```text
target geometry
= source identity neutral geometry
+ (driver frame geometry - driver neutral geometry)
```

Driver audio는 영상 검수를 위해 mux했으며, renderer의 직접 입력은 아니다.
그러므로 이 결과는 audio regressor가 아니라 V5 RGB renderer의 identity 및
geometry 반응을 검사한다.

### 6.3 Geometry contour를 RGB가 충분히 따르지 않음

Review 영상의 오른쪽 panel에는 target lip geometry가 초록색으로 표시된다.
일부 frame에서는 target contour의 width 또는 aperture가 크게 바뀌지만, 생성 RGB
mouth는 훨씬 작게 반응한다.

```text
target contour changes
but generated RGB remains near an average closed mouth
```

이는 geometry 정보가 아예 없는 것이 아니라, network가 이를 사용하지 않아도
RGB loss를 낮출 수 있다는 뜻이다.

### 6.4 저개구 viseme collapse

현재 모델은 `/a/`처럼 silhouette와 pixel 면적이 크게 변하는 발음은 비교적 쉽게
반응한다. 반면 다음 저개구 발음은 neutral mouth로 평균화되기 쉽다.

| Viseme | 필요한 시각 정보 | 현재 부족한 입력/감독 |
|---|---|---|
| `/i/` | 좌우 width, corner tension, 얇은 lip | explicit width/corner loss |
| `/ɯ/` | neutral low aperture, tongue position | direct audio/oral modeling |
| `/u/` | roundness, protrusion | 3D/roundness descriptor |
| `/w/` | 강한 원순 수축 | explicit roundness control |
| `/m,b,p/` | 완전 lip closure | closure-specific loss |
| `/s/` | 좁은 틈, teeth/tongue relation | teeth scalar 이상의 oral state |

특히 한국어 `/ɯ/`는 외부 2D lip contour만으로 완전히 판별하기 어렵다. `/i/`와
비슷한 저개구 상태에서도 실제 차이는 tongue와 oral cavity에 존재한다. 따라서
geometry81만으로 해결하려 하지 말고 audio-conditioned oral renderer가 필요하다.

---

## 7. 개선 목표

다음 renderer는 세 정보의 역할을 분리해야 한다.

```text
Reference mouths -> 누구의 입인가
Geometry         -> 입술, jaw, flesh가 어디에 있고 어떤 모양인가
Audio            -> 어떤 phoneme이며 teeth/tongue/oral cavity가 어떻게 보여야 하는가
```

최종 목표:

1. Source lip identity를 유지한다.
2. Geometry를 바꾸면 output lip geometry가 반드시 바뀐다.
3. Correct audio와 shuffled audio가 서로 다른 결과를 만든다.
4. `/i/`, `/ɯ/`, `/u/`처럼 aperture가 비슷한 발음을 구분한다.
5. V5의 exclusive ownership과 single-mouth 보장은 유지한다.

---

## 8. 제안 구조: Identity- and Viseme-Authoritative Renderer

문서 내 임시 명칭은 `V5-IV`로 한다. 정식 버전 번호는 구현 승인 후 결정한다.

```text
five unmasked same-identity reference lower faces
  + each reference geometry
            |
            v
geometry-normalized identity encoder
  -> identity code
  -> canonical lip/teeth texture feature bank
            |
            +------------------------------+
                                           |
target geometry80 + teeth + descriptors    |
  -> vector geometry encoder               |
  -> spatial rasterizer                    |
  -> geometry feature pyramid              |
            |                              |
            +-------------------+          |
                                |          |
16-frame multilingual audio     |          |
  -> audio-viseme encoder       |          |
  -> oral/phoneme feature       |          |
            |                   |          |
            +---------+---------+----------+
                      |
source lower-face context encoder
                      |
                      v
        identity-aware lower-face decoder
                      |
       +--------------+----------------+
       |              |                |
outer-lip RGB     oral/teeth RGB    skin/jaw residual
       |              |                |
       +--------------+----------------+
                      |
             transition/confidence
                      |
          V5 exclusive ownership compose
                      |
                 final output
```

### 8.1 Identity encoder

현재 mouth-free reference를 다음과 같이 바꾼다.

```text
기존:
reference image * (1 - mouth mask)

변경:
unmasked reference RGB + reference geometry
  -> geometry-normalized feature extraction
  -> identity feature only
```

Raw reference mouth RGB를 direct ownership에 그대로 복사해서는 안 된다. 그렇게 하면
V4의 duplicated-lip 문제가 재발한다. Reference geometry를 이용해 feature를 canonical
lip coordinates에 정렬한 뒤, decoder가 identity style과 detail만 사용하게 한다.

Reference 5장은 무작위 5장이 아니라 다음 articulation을 포함하도록 선택한다.

| Reference slot | 목적 |
|---|---|
| Neutral/closed | 기본 lip contour, 색, 두께 |
| Wide/spread | `/i/`형 corner identity |
| Open/teeth-visible | teeth와 oral identity |
| Rounded | `/u,w/`형 texture |
| Diverse fifth | 조명, 주름, pose 보완 |

Direct mouth decoder는 identity feature를 받지만, reference RGB가 direct region에
직접 skip되는 경로는 두지 않는다.

### 8.2 Full geometry condition

현재처럼 geometry80을 heatmap으로만 간접 전달하지 않는다.

```text
geometry80
+ teeth score
+ projection-aware target points
+ explicit articulation descriptors
  -> geometry MLP
  -> multi-resolution FiLM or cross-attention
  -> decoder condition
```

추가 descriptor 예시:

```text
mouth width
inner aperture
outer aperture
lip area
roundness
left/right corner lift
upper/lower lip thickness
jaw vertical offset
teeth exposure
asymmetry
```

Spatial raster는 위치와 shape를 전달하고, vector condition은 subtle articulation이
downsampling 과정에서 사라지지 않게 한다.

### 8.3 Audio-viseme encoder

Audio는 audio-to-geometry regressor에만 사용하지 않고 renderer에도 직접 전달한다.

```text
16-frame audio context
  -> Wav2Vec layer-6 or multilingual XLS-R/WavLM
  -> temporal audio embedding
  -> oral/teeth branch FiLM or cross-attention
```

권한 분담:

```text
geometry: outer lip contour, jaw, flesh, placement의 최종 권한
audio: teeth, tongue, oral cavity, phoneme timing의 보조 권한
F0/RMS: jaw/flesh motion intensity의 보조 정보
```

Audio가 geometry와 충돌할 때 outer contour는 geometry를 따라야 한다. Audio branch가
입술 위치를 독단적으로 바꾸면 alignment 문제가 다시 생긴다.

### 8.4 Output branches

하나의 RGB head가 모든 것을 평균화하지 않도록 최소한 다음 branch를 분리한다.

```text
outer-lip RGB
inner oral-cavity RGB
teeth/tongue detail
perioral skin/jaw residual
transition RGB
confidence/alpha
```

V5의 direct/reference/transition ownership은 유지하되, direct region 내부에서
lip과 oral cavity를 구조적으로 구분한다.

---

## 9. 학습 데이터 변경

### 9.1 재사용 가능한 데이터

다음 데이터는 재구축하지 않아도 된다.

```text
accepted HDTF/VoxCeleb2 face crops
lower-face landmarks
projection19
geometry81
pose6
V5 nose-safe edit masks
identity-disjoint splits
wav2vec layer-6 cache
```

### 9.2 새로 만들어야 하는 index/cache

```text
unmasked reference-frame bank
reference articulation descriptors
identity-balanced five-reference tuples
16-frame audio windows
low-aperture viseme bins
counterfactual geometry/audio pair index
```

전체 image dataset을 다시 decode할 필요는 없다. 기존 crop을 유지하고 reference
selection과 condition cache를 추가하면 된다.

### 9.3 Same-frame easy path 차단

Pixel GT는 same-frame reconstruction을 계속 사용할 수 있다. 대신 같은 masked
source/reference에 여러 condition을 넣는 counterfactual pass를 추가한다.

```text
correct geometry -> output_correct
shuffled geometry -> output_shuffled

probe(output_correct) must follow correct geometry
probe(output_shuffled) must follow shuffled geometry
```

Shuffled output에는 RGB GT가 없더라도 geometry-cycle supervision을 적용할 수 있다.
이 방법은 pose가 다른 target RGB를 억지로 pixel GT로 사용하는 문제를 피하면서
network가 condition을 무시하는 easy path를 차단한다.

### 9.4 Low-aperture hard-negative sampling

다음 pair를 의도적으로 자주 sampling한다.

```text
similar aperture, different width: /i/ vs /ɯ/
similar aperture, different roundness: /ɯ/ vs /u/
closed vs almost closed: /m/ vs /s/
similar outer contour, different oral state: /ɯ/ vs /sɯ/
```

HDTF/VoxCeleb2는 영어 비중이 높으므로 한국어 `/ɯ/` 일반화를 주장하려면 실제
한국어 speaking-video validation 또는 fine-tuning data가 추가로 필요하다. Audio만
있는 한국어 녹음은 inference 검수에는 쓸 수 있지만 RGB training GT는 제공하지 않는다.

---

## 10. 제안 Loss

```text
L_total
= L_region_rgb
+ L_lip_oral_perceptual
+ L_geometry_probe
+ L_articulation_descriptor
+ L_geometry_counterfactual_rank
+ L_lip_identity
+ L_audio_rank
+ L_sync_16frame
+ L_temporal
+ L_boundary
+ L_ownership
```

### 10.1 Geometry-cycle loss

```text
generated RGB
  -> frozen geometry image probe
  -> predicted geometry81
  -> target geometry81과 비교
```

```text
L_geometry = SmoothL1(probe(generated), target_geometry81)
```

Probe는 generator와 함께 업데이트하지 않고 freeze한다. 함께 학습하면 probe와
generator가 실제 geometry 없이 서로 loss를 속일 수 있다.

### 10.2 Articulation descriptor loss

Landmark 좌표 평균만으로 subtle viseme 차이가 약해지지 않도록 width, aperture,
corner, roundness, jaw를 별도로 비교한다.

```text
L_descriptor
= L_width
+ L_aperture
+ L_corner
+ L_roundness
+ L_jaw
+ L_teeth
```

### 10.3 Counterfactual ranking

```text
distance(probe(output_correct), geometry_correct)
< distance(probe(output_wrong), geometry_correct)
```

또한 geometry를 실제로 바꾼 shuffled output은 바뀐 geometry를 따라야 한다. 단순히
correct output만 평가하면 모델이 평균 mouth를 생성해도 ranking을 우회할 수 있다.

### 10.4 Identity loss

Identity loss는 full-face ArcFace 하나만 사용하지 않는다. Full-face embedding은
입술 identity 변화에 둔감할 수 있다.

```text
reference lip identity encoder consistency
lip-region perceptual similarity
same-identity retrieval ranking
teeth-visible reference consistency
```

Identity feature는 articulation invariant해야 하므로, 동일 identity의 서로 다른
viseme reference가 가까운 embedding을 갖도록 학습한다.

### 10.5 Audio loss

```text
matched audio
shifted audio
shuffled-speaker audio
```

Correct audio가 shifted/shuffled audio보다 16-frame sync와 oral-state reconstruction에서
우수해야 한다. Audio effect가 단순한 noise injection이 아닌지도 counterfactual video로
확인한다.

### 10.6 Boundary와 ownership

현재 V5의 장점은 유지한다.

```text
direct/reference/transition overlap = 0
unassigned edit pixels = 0
nose alpha = 0
exterior exact copy
single connected lip contour
```

---

## 11. 새 평가 지표

Aggregate edit PSNR 하나로 checkpoint를 선택하지 않는다.

| 범주 | 지표 |
|---|---|
| Reconstruction | Same-frame edit PSNR/SSIM |
| Direct mouth | Direct-mouth PSNR, SSIM, LPIPS |
| Oral detail | Teeth/oral LPIPS, edge energy recovery |
| Geometry | Probe landmark RMSE, width/aperture/jaw error |
| Geometry causality | Correct-vs-shuffled margin, control correlation |
| Identity | Same-identity mouth retrieval, lip feature distance |
| Audio | Matched-vs-shuffled advantage, SyncNet score |
| Temporal | Landmark velocity/acceleration, warped RGB error |
| Boundary | Transition gradient, Lab discontinuity |
| Ownership | Overlap, unassigned, nose/exterior maximum error |

Checkpoint selection은 최소한 다음 multi-objective gate를 사용한다.

```text
single-mouth visual gate passes
AND direct-mouth quality improves
AND geometry authority improves
AND identity does not regress
AND exterior/nose exact-copy remains valid
```

PSNR이 높아도 이 조건 중 하나가 실패하면 best checkpoint로 채택하지 않는다.

---

## 12. 구현 Milestone

### M0. 현재 checkpoint causal audit

학습 없이 현재 failure를 수치화한다.

작업:

```text
/a/, /i/, /ɯ/, /u/, /w/, /m/, /s/형 geometry 자동 선별
fixed source/reference로 geometry sweep
generated RGB를 geometry probe로 재측정
target/output descriptor 비교
```

통과 목적은 모델 개선이 아니라 failure location 확정이다.

```text
target contour도 변하지 않음 -> upstream geometry 문제
target contour는 변하지만 output probe가 안 변함 -> renderer authority 문제
output geometry는 변하지만 appearance가 generic -> identity renderer 문제
```

### M1. Full geometry conditioning

변경:

```text
full geometry80 MLP
explicit articulation descriptors
multi-scale FiLM
frozen geometry-probe loss
counterfactual geometry pass
```

먼저 one-identity multi-viseme overfit을 수행하고, 다음으로 50-identity pilot을 수행한다.

Gate:

- Correct geometry가 shuffled geometry보다 모든 control axis에서 우수해야 한다.
- Width와 aperture output correlation이 현재 baseline보다 명확히 증가해야 한다.
- `/i/`, `/ɯ/`, `/u/` sweep이 서로 다른 output geometry를 만들어야 한다.
- Duplicated lip contour는 0이어야 한다.

### M2. Identity-conditioned direct mouth

변경:

```text
five unmasked reference encoder
geometry-normalized identity feature bank
identity-conditioned direct decoder
same-identity retrieval/perceptual losses
```

Gate:

- Source lip color, thickness, contour, teeth appearance가 baseline보다 개선되어야 한다.
- Reference 순서를 바꿔도 target geometry는 움직이지 않아야 한다.
- 다른 identity reference를 넣으면 identity appearance만 바뀌고 geometry는 유지되어야 한다.
- Raw reference mouth pixel이 direct region에 직접 복사되지 않아야 한다.

### M3. Audio-conditioned oral renderer

변경:

```text
16-frame audio encoder
oral/teeth branch conditioning
matched/shifted/shuffled ranking
optional multilingual audio backbone
```

Gate:

- Correct audio가 shuffled audio보다 oral-state와 sync에서 우수해야 한다.
- Geometry를 고정한 상태에서도 audio 변화가 teeth/tongue detail에 영향을 줘야 한다.
- Audio가 outer lip placement를 geometry와 무관하게 이동시키면 실패다.

### M4. Temporal authority

Static renderer가 M1-M3 gate를 모두 통과한 뒤에만 진행한다.

```text
16-frame temporal refinement
RGB/geometry/alpha temporal loss
long-video stitching
```

Blur 또는 wrong identity를 시간축 smoothing으로 감추지 않는다.

### M5. Full balanced training

Full HDTF/VoxCeleb2 학습은 M1-M4의 small pilot이 통과한 후 수행한다.

```text
domain-balanced sampling
identity-balanced sampling
low-aperture viseme-balanced sampling
fixed held-out identity validation
Korean low-aperture external validation
```

현재처럼 static architecture의 구조적 병목이 남은 상태에서 30 epoch full training을
먼저 수행하지 않는다.

---

## 13. 필수 검수 영상

### 13.1 Geometry authority sweep

```text
source fixed
reference fixed
audio fixed

neutral | /i/ | /ɯ/ | /u/ | /w/ | closed
```

각 panel에 다음을 표시한다.

```text
target geometry
generated RGB
output-probe geometry
width/aperture/roundness/teeth descriptors
```

### 13.2 Identity counterfactual

```text
same geometry + same audio

identity A references
identity B references
identity C references
```

입 모양과 timing은 고정되고 lip appearance만 reference identity에 따라 달라져야 한다.

### 13.3 Audio counterfactual

```text
same source + same references + same target geometry

matched audio
shifted audio
shuffled audio
zero audio
```

이 실험은 audio가 실제로 oral detail을 제어하는지 보여준다.

### 13.4 Final cross-driving

```text
driver GT or audio video
source identity video
generated result
result + target/output geometry overlay
```

최소 5개 held-out identity pair와 한국어 저개구 발음 sample을 사용한다.

---

## 14. 중단 조건

다음 중 하나가 발생하면 full training으로 넘어가지 않는다.

- Full geometry condition을 바꿔도 output-probe geometry가 거의 변하지 않는다.
- Unmasked reference를 넣은 뒤 duplicated lip이 다시 나타난다.
- Identity reference를 바꾸면 target mouth 위치까지 이동한다.
- Correct audio와 shuffled audio의 결과가 동일하다.
- `/i/`, `/ɯ/`, `/u/`가 모두 같은 low-aperture mouth로 collapse한다.
- Direct-mouth LPIPS가 개선되지 않은 채 edit PSNR만 상승한다.
- Nose 또는 edit exterior exact-copy가 깨진다.
- Temporal module이 static detail을 blur로 지운다.

---

## 15. 최종 판단

이전 lip-only 구조의 문제는 **생성 범위가 너무 작아서 jaw와 flesh articulation을
표현하지 못한 것**이었다. V4/R7 구조의 문제는 **reference mouth와 direct mouth를
동일 pixel에서 soft mixing한 것**이었다. 현재 V5의 문제는 그 soft mixing을 제거하는
과정에서 **lip identity source까지 제거했고, geometry/audio를 output에 강제하는
supervision을 아직 추가하지 않은 것**이다.

따라서 다음 개선의 핵심은 mask를 다시 바꾸거나 parameter 수만 늘리는 것이 아니다.

```text
exclusive ownership은 유지
+ unmasked reference identity는 feature로만 전달
+ full geometry80과 descriptors를 명시적으로 condition
+ generated RGB를 frozen probe로 역검증
+ audio는 oral/teeth branch에 직접 condition
+ low-aperture hard-negative로 causal authority를 강제
```

이 구조가 통과해야만 높은 PSNR이 아니라, 실제로 **source의 입처럼 보이면서 의도한
발음을 따르는 lower-face generator**라고 주장할 수 있다.
