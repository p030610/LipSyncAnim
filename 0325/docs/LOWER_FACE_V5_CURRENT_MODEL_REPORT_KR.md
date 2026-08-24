# Lower-Face Generation V5 현재 모델 및 개선 계획

작성일: 2026-08-20  
대상 체크포인트: `lower_face_texture_v5_full/checkpoint_best.pth`  
최고 성능 시점: epoch 16

## 1. 요약

현재 V5 모델은 얼굴 전체를 다시 생성하는 모델이 아니라, 원본 얼굴에서 코 아래의
lower-face 영역을 제거한 뒤 목표 입술·턱 geometry에 맞는 RGB를 복원하는
**geometry-conditioned static lower-face renderer**이다.

V5의 핵심 변경은 생성 영역의 픽셀 소유권을 다음처럼 상호 배타적으로 나눈 것이다.

```text
입술·치아·구강             -> direct mouth decoder
입에서 충분히 떨어진 피부   -> reference-skin decoder
입과 피부 사이 경계          -> transition decoder
코 및 edit 영역 외부         -> 원본 source RGB
```

이 구조는 이전 V4 계열에서 발생했던 reference mouth와 generated mouth의 중첩,
즉 이중 입술 artifact를 RGB 합성 단계에서 구조적으로 차단하기 위해 도입되었다.

현재 모델이 입증한 범위는 다음과 같다.

- HDTF와 VoxCeleb2를 합친 대규모 mixed-domain 데이터에서 lower-face 정적 복원이 가능하다.
- source/target geometry를 source crop 좌표로 배치하고, 생성 픽셀의 소유권을 중복 없이 유지한다.
- 코와 edit 영역 바깥의 source 픽셀을 정확히 보존한다.
- held-out validation identity에서 다른 화자의 geometry를 적용할 수 있다.

그러나 현재 V5 RGB 모델은 음성을 직접 입력받지 않으며, 학습도
`same_frame_reconstruction`이다. 따라서 현재 결과만으로 음소-입 모양 동기화나
진정한 cross-driving 성능이 충분히 입증되었다고 해석해서는 안 된다.

## 2. 데이터 구성

### 2.1 현재 V5 manifest

| 항목 | 클립 수 | 프레임 수 |
|---|---:|---:|
| HDTF | 412 | 1,427,622 |
| VoxCeleb2 | 4,632 | 744,453 |
| 전체 | 5,044 | 2,172,075 |

| Split | 클립 수 | 프레임 수 |
|---|---:|---:|
| Train | 4,548 | 1,959,298 |
| Validation | 254 | 98,362 |
| Test | 242 | 114,415 |

Identity-disjoint split을 사용하므로 validation/test identity는 학습 identity와 분리된다.
학습 sampler는 HDTF와 VoxCeleb2 domain을 번갈아 선택한 다음 각 domain 안에서
identity를 균등하게 순회한다. 따라서 프레임 수가 많은 HDTF가 학습 batch 전체를
지배하지 않도록 구성되어 있다.

### 2.2 프레임별 전처리 정보

```text
원본 video frame
  -> MediaPipe 3D face landmarks
  -> 안정화된 320 x 256 lower-face crop
  -> canonical lower-face geometry [93, 3]
  -> source crop landmark [93, 2]
  -> frontalized lip geometry80 + teeth score = geometry81
  -> projection19 + face_to_crop affine
  -> native lower-face edit mask + MediaPipe nose exclusion
```

Lower-face crop은 입술만 포함하는 작은 ROI가 아니라, 코 아래의 입술·턱·볼·구강 및
발화 시 움직이는 피부를 함께 포함한다. 이 변경은 입술만 교체했을 때 원본 턱과
입 주변 주름이 남아 새로운 음소와 충돌하던 문제를 해결하기 위해 도입되었다.

### 2.3 현재 학습 tuple

현재 texture V5 학습은 pixel-aligned reconstruction을 우선하기 위해 다음 구조를 사용한다.

```text
source_rgb = target_rgb
source_masked = target_rgb * (1 - edit_union)

+ target lower-face landmarks
+ geometry81
+ 동일 identity의 reference frame 5장
+ reference landmark
+ V5 ownership masks
```

Reference는 target frame과 8프레임 이상 떨어진 후보에서 선택되며, 다양한 geometry를
포함하도록 구성된다. 각 reference의 mouth support는 RGB 입력에서 제거되므로
reference mouth가 target 위치에 그대로 복사되는 것을 방지한다.

## 3. V5 Mask 및 좌표 계약

### 3.1 Source 좌표계 배치

Cross-driving에서는 target geometry를 target frame 좌표로 바로 사용하지 않는다.

```text
target canonical lower-face geometry
  + source projection19
  + source face_to_crop affine
      -> source 320 x 256 crop의 target_points_px
```

이 과정을 통해 목표 입 모양은 source identity의 위치, 크기, pose 및 crop 좌표에 배치된다.

### 3.2 Edit 영역 생성

```text
source_lip_support
+ reprojected target_lip_support
+ source와 target 입 사이 swept_mouth_union
+ source_native_edit
+ target_driven_support
- nose_exclusion
    -> edit_union
```

`edit_union` 내부는 다시 다음 세 영역으로 완전히 분할된다.

| Mask | 역할 |
|---|---|
| `direct_rgb_ownership` | 입술, 치아, 구강 및 mouth uncertainty 영역 |
| `safe_reference_skin` | target mouth에서 충분히 떨어진 identity skin 영역 |
| `mouth_skin_transition` | direct mouth와 reference skin 사이의 경계 영역 |
| `alpha_target` | opaque core와 외곽 7px distance-transform feather |
| `nose_exclusion` | 생성 alpha가 항상 0인 원본 보존 영역 |

세 ownership mask는 겹치지 않으며, 그 합은 `edit_union`을 완전히 덮어야 한다.

## 4. 현재 모델 아키텍처

### 4.1 전체 흐름

```mermaid
flowchart LR
    S[Masked source RGB] --> SE[Source encoder]
    M[Edit/alpha masks + XY coordinates] --> SE

    G[Target lower-face points 93x2] --> R[Geometry rasterizer]
    T[Teeth score] --> C[Condition encoder]
    O[V5 ownership masks] --> C
    R --> C

    RF[Five mouth-masked references] --> RE[Reference encoder]
    RP[Reference points] --> RS[Geometry-indexed sampler]
    G --> RS
    RE --> RS

    SE --> D[Direct mouth decoder]
    C --> D
    D --> DR[Direct mouth RGB]

    SE --> RD[Reference-skin decoder]
    C --> RD
    RS --> RD
    RD --> RR[Aligned skin RGB + residual]

    D --> TD[Transition decoder]
    RD --> TD
    SE --> TD
    C --> TD
    TD --> TR[Transition RGB]

    DR --> HC[Hard ownership composition]
    RR --> HC
    TR --> HC
    O --> HC
    HC --> LF[Completed lower face]

    LF --> AC[Deterministic alpha composite]
    S2[Original source RGB] --> AC
    AC --> F[Final output]
```

### 4.2 모델 입력

| 입력 | Shape | 용도 |
|---|---:|---|
| `source_rgb` | `3 x 256 x 320` | 최종 외부 영역 보존 |
| `source_masked` | `3 x 256 x 320` | lower-face hole이 있는 source context |
| `references_skin_rgb` | `5 x 3 x 256 x 320` | 동일 identity의 mouth-free skin texture |
| `target_points_px` | `93 x 2` | source crop에 배치된 목표 lower-face geometry |
| `reference_points_px` | `5 x 93 x 2` | reference feature 정렬 |
| `geometry81` | `81` | 현재 구현에서는 주로 index 80의 teeth score 사용 |
| V5 masks | 각 `1 x 256 x 320` | branch별 공간 소유권 및 alpha 계약 |

중요하게도 `geometry81[:80]`의 2D lip 좌표는 decoder에 벡터로 직접 입력되지 않는다.
공간 geometry는 `target_points_px`를 rasterize한 target/lip/jaw/flesh heatmap으로 전달되고,
`geometry81[80]`의 teeth score만 scalar map으로 직접 전달된다.

### 4.3 Encoder 입력 채널

**Source encoder, 7 channels**

```text
masked source RGB 3
+ edit_union 1
+ alpha_target 1
+ normalized X/Y coordinates 2
```

**Condition encoder, 12 channels**

```text
target heat 1
+ lip heat 1
+ jaw heat 1
+ flesh heat 1
+ teeth score map 1
+ exact V5 condition masks 7
```

### 4.4 세 개의 RGB branch

1. **Direct mouth decoder**
   - Reference tensor를 전혀 사용하지 않는다.
   - Source context와 target geometry만으로 입술·치아·구강 RGB를 생성한다.
   - Reference mouth contour가 생성 입과 중첩되는 경로를 구조적으로 차단한다.

2. **Reference-skin decoder**
   - Five-reference feature를 geometry-indexed sampler로 target 위치에 정렬한다.
   - 정렬된 skin RGB에 최대 `0.20` 범위의 residual을 더한다.
   - `safe_reference_skin` 영역에서만 픽셀 소유권을 갖는다.

3. **Transition decoder**
   - Direct, reference, source 및 condition feature를 함께 사용한다.
   - 입과 피부 사이의 색상·조명·gradient 경계를 생성한다.

### 4.5 파라미터 수

| Module | Parameters |
|---|---:|
| Source encoder | 1,175,328 |
| Condition encoder | 1,176,768 |
| Reference encoder | 1,174,176 |
| Direct decoder | 2,740,032 |
| Reference-skin decoder | 3,477,312 |
| Transition branch 및 RGB heads | 48,873 |
| **전체** | **9,792,489** |

Checkpoint는 optimizer state를 포함해 약 113 MB이다.

## 5. 합성 방식

세 RGB branch는 soft mixture가 아니라 deterministic ownership으로 합성된다.

```text
completed_lower_face =
    direct_mouth_rgb   * direct_rgb_ownership
  + reference_skin_rgb * safe_reference_skin
  + transition_rgb     * mouth_skin_transition

final_output =
    source_rgb          * (1 - alpha_target)
  + completed_lower_face * alpha_target
```

`alpha_target`은 네트워크가 자유롭게 예측하는 값이 아니라 전처리에서 정해진 mask이다.
Opaque core에서는 생성 결과가 완전히 사용되고, fractional alpha는 edit 영역 외곽의
좁은 feather에서만 허용된다. 코와 edit 영역 외부는 source RGB와 bit-exact하게 동일하다.

현재 V5 core에는 GFPGAN, ProPainter 또는 Poisson blending이 포함되지 않는다.

## 6. 실제 학습 설정

| 설정 | 값 |
|---|---:|
| 목표 epoch | 30 |
| 현재 완료 epoch | 19 |
| Best epoch | 16 |
| Samples per epoch | 200,000 |
| Batch size | 6 |
| Steps per epoch | 33,333 |
| Train workers | 6 |
| Validation workers | 0 |
| Prefetch factor | 4 |
| Base channels | 32 |
| Optimizer | Fused AdamW |
| Learning rate | `2e-4` |
| Weight decay | `1e-4` |
| Gradient clipping | `5.0` |
| Precision | CUDA FP16 AMP |
| Memory format | Channels-last |
| Sampling | Domain/identity-balanced grouped batches |
| Seed | 531 |

초기에는 batch size 2와 worker 2로 시작했으나 GPU utilization 개선 후 batch size 6,
worker 6으로 재개했다. Checkpoint에는 model과 AdamW optimizer state가 모두 저장되어
중단 epoch부터 이어서 학습할 수 있다.

## 7. Loss 구성

| Loss | Weight | 평가 영역 및 목적 |
|---|---:|---|
| Direct RGB Charbonnier | 2.00 | direct mouth ownership의 입·치아·구강 복원 |
| Reference RGB Charbonnier | 1.00 | safe reference skin 복원 |
| Transition RGB Charbonnier | 1.50 | mouth-skin transition 복원 |
| Final edit RGB Charbonnier | 1.00 | 전체 edit union 복원 |
| Mouth-edge gradient | 0.35 | 입술 및 구강 경계 보존 |
| Transition gradient | 0.25 | 합성 경계의 gradient 연속성 |
| Exterior source preservation | 20.0 | edit 외부의 source 픽셀 보존 |
| Nose source preservation | 20.0 | 코 영역의 source 픽셀 보존 |

현재 loss에는 LPIPS/perceptual loss, adversarial loss, SyncNet loss 및 temporal loss가 없다.
따라서 pixel reconstruction에는 유리하지만 미세한 입술 identity와 치아 texture가
평균화되어 흐려질 가능성이 있다.

## 8. 현재 정량 결과

PSNR은 전체 `320 x 256` crop이 아니라 **`edit_union` 내부 RGB만** 대상으로 계산한다.

| Checkpoint | HDTF edit PSNR | VoxCeleb2 edit PSNR | Domain 평균 |
|---|---:|---:|---:|
| Epoch 1 | 26.3034 dB | 24.8991 dB | 25.6013 dB |
| Epoch 8 | 27.7226 dB | 26.1404 dB | 26.9315 dB |
| Epoch 14 | 27.8845 dB | 26.3656 dB | 27.1250 dB |
| **Epoch 16, best** | **27.8745 dB** | **26.4133 dB** | **27.1439 dB** |
| Epoch 19, last | 27.7908 dB | 26.1815 dB | 26.9862 dB |

Train loss는 epoch 19까지 계속 감소했지만 validation PSNR은 epoch 16 이후 소폭
하락했다. 현재 기록은 경미한 overfitting 또는 pixel loss 최적화와 perceptual quality의
불일치를 시사하므로, 현 단계의 대표 모델은 epoch 16 checkpoint가 적절하다.

Validation은 identity당 2개의 deterministic frame을 사용하며 현재 평가 표본은
HDTF 34장, VoxCeleb2 72장이다. 이 수치는 checkpoint 선택에는 일관적이지만 전체
validation frame의 분포를 충분히 대표하는 대규모 평가로 보기는 어렵다.

## 9. Cross-driving 검증 영상

### 9.1 10개 validation identity pair

[10-sample 5-view 연결 영상](../runs/lower_face_texture_v5_epoch16_cross_identity_10x_5view/lower_face_v5_epoch16_cross_identity_validation_10x_5view_noalpha_concat_with_audio_h264.mp4)

패널 순서:

```text
audio-source face
| identity-source face
| completed lower face without alpha/source RGB
| alpha-blended result
| blended result + target geometry
```

![10-sample validation sheet](../runs/lower_face_texture_v5_epoch16_cross_identity_10x_5view/qa_10_samples_sheet.jpg)

사용한 pair는 다음과 같다.

1. AnnMarieBuerkle source / DanKildee driver
2. BenCardin source / NancyPelosi driver
3. BillCassidy source / ChrisCoons driver
4. BillPascrell source / JohnYarmuth driver
5. JohnKasich source / DanKildee1 driver
6. JohnThune source / KevinBrady driver
7. MarkWarner source / Radio2 driver
8. MichaelSteele source / MittRomney driver
9. NancyPelosi source / SamBrownback driver
10. ChrisCoons source / AnnMarieBuerkle driver

영상은 `1600 x 256`, 25 FPS, 2,500 frames, 총 100초이며 H.264/AAC로 인코딩했다.

### 9.2 해석 시 주의사항

이 영상의 cross-driving 조건은 다음과 같다.

```text
driver held-out GT lower-face geometry
  - driver neutral geometry
  + source neutral geometry
      -> source projection19로 재투영
      -> V5 RGB rendering
```

Driver audio는 geometry와 동기화되어 영상에 mux되지만 V5 RGB 모델의 입력은 아니다.
따라서 이 영상은 **geometry-to-RGB controllability와 compositing을 평가**하며,
audio-to-viseme 예측 정확도를 직접 평가하는 영상은 아니다.

## 10. 현재 모델의 주요 한계

### 10.1 Same-frame reconstruction의 쉬운 학습 경로

학습 source와 target이 같은 frame이므로 모델은 hole 주변의 texture와 동일 identity
reference를 이용해 현재 articulation을 복원하는 데 최적화되어 있다. 다른 articulation을
강제로 적용하는 상황은 학습 loss에서 직접 감독되지 않는다.

PSNR이 높아도 target geometry를 무시하거나 평균적인 입 모양을 생성할 수 있으므로,
PSNR만으로 controllability를 판단할 수 없다.

### 10.2 Direct mouth branch의 lip identity 부족

이중 입술을 막기 위해 direct mouth branch는 reference RGB를 전혀 보지 않는다.
이 설계는 contour leakage를 막는 데 효과적이지만, 동시에 사람마다 다른 입술 두께,
색상, 치아 형태 및 구강 texture를 전달할 appearance condition이 부족하다.

현재 관찰되는 부드러운 입술과 identity 약화는 단순히 epoch 부족만이 아니라 이 입력
계약의 한계일 가능성이 높다.

### 10.3 Geometry authority를 직접 강제하는 loss 부재

Target landmark heatmap은 입력되지만, 생성 RGB에서 다시 추출한 landmark가 목표
geometry와 일치하도록 강제하는 loss는 없다. 따라서 네트워크가 geometry channel을
부분적으로 무시해도 reconstruction loss를 만족할 수 있다.

### 10.4 Audio authority 부재

현재 V5 RGB checkpoint에는 Wav2Vec feature, phoneme condition, F0/RMS prosody,
matched/shuffled audio ranking 또는 SyncNet supervision이 없다. 실제 임의 음성 추론은
별도 audio-to-geometry regressor의 정확도에 전적으로 의존한다.

### 10.5 Learned jaw/flesh motion 부재

Static portrait 추론에서 lip geometry는 audio regressor로 얻지만, jaw와 flesh movement는
lip displacement로부터 계산한 source-relative heuristic rig이다. 입술과 턱의 연동을
데이터에서 직접 학습한 motion model이 아니다.

### 10.6 Temporal consistency 부재

V5 renderer는 프레임 단위 모델이다. 16-frame temporal context, optical-flow consistency,
Conv3D refinement 및 temporal alpha supervision이 없으므로 미세 jitter를 구조적으로
억제하지 못한다.

### 10.7 평가 지표의 범위

현재 edit PSNR은 same-frame RGB fidelity를 측정하지만 다음을 직접 측정하지 않는다.

- target landmark/geometry 일치도
- phoneme-viseme synchronization
- lip identity preservation
- single-lip contour 여부
- 시간축 jitter
- 경계에서의 색상 및 gradient discontinuity
- 임의 cross-speaker audio 일반화

## 11. 우선순위별 개선 계획

### Priority 1: Geometry authority를 먼저 강화

모델 크기나 epoch을 늘리기 전에 생성 결과가 target geometry를 실제로 따르는지
강제해야 한다.

1. Frozen RGB-to-lower-face geometry probe를 `direct_mouth_rgb`와 `final_output`에 적용한다.
2. Probe가 예측한 lip/jaw landmark와 `target_points_px` 사이의 landmark loss를 추가한다.
3. Correct geometry와 shuffled geometry의 target error를 비교하는 ranking loss를 추가한다.
4. Mouth opening, width, upper-lip height, jaw opening 및 teeth score를 독립적으로 sweep한다.
5. Source/reference articulation을 바꾸어도 target mouth가 이동하지 않는지 측정한다.

통과 기준 예시:

```text
correct geometry error < shuffled geometry error
geometry sweep가 단조로운 landmark 변화를 생성
source/reference swap에 의한 target lip drift < 1 px
single connected lip contour 유지
```

### Priority 2: Contour leakage 없는 lip identity condition 추가

Direct decoder에 raw reference mouth RGB를 spatial skip으로 제공하면 이중 입술 문제가
재발할 수 있다. 대신 articulation과 분리된 identity code를 전달해야 한다.

권장 구조:

```text
five mouth-masked references
  -> global identity/appearance encoder
  -> lip color, thickness, skin tone, teeth appearance code
  -> FiLM/AdaIN으로 direct mouth decoder modulation
```

Identity code는 위치 정보를 가진 mouth RGB를 직접 warp하지 않으므로 reference contour가
target contour와 중첩되는 경로를 만들지 않는다.

추가 loss 후보:

- Lip/perioral LPIPS
- Multi-scale Laplacian/high-frequency reconstruction
- Teeth/oral-cavity gradient loss
- Reference-swap identity consistency
- Generated lip color/texture identity contrastive loss

### Priority 3: Audio authority를 geometry와 분리해 도입

Geometry가 모든 입 모양 정보를 이미 제공하면 네트워크는 audio를 무시할 수 있다.
따라서 geometry는 coarse articulation을, audio는 fine viseme timing을 담당하도록 역할을
분리해야 한다.

```text
coarse frontal geometry + jaw pose
    -> spatial placement

Wav2Vec2 layer-6 temporal window
    -> direct/transition decoder FiLM
    -> lip closure, frication, teeth exposure 등 미세 viseme 보정
```

학습 시 다음 검증이 필요하다.

- Matched audio와 shuffled audio의 reconstruction/SyncNet ranking
- Audio를 바꾸고 geometry를 고정한 counterfactual test
- Geometry를 바꾸고 audio를 고정한 counterfactual test
- 16-frame Stable SyncNet supervision
- `/i/`, `/s/`, `/ɯ/`처럼 개구도만으로 구분하기 어려운 음소별 평가

### Priority 4: Learned jaw/flesh motion

Audio-to-geometry 모델의 출력을 lip 40 points에 한정하지 않고 lower-face 93-point motion
또는 compact motion latent로 확장한다.

```text
Wav2Vec + F0 + RMS
  -> lip geometry
  -> jaw displacement
  -> chin/cheek flesh displacement
  -> uncertainty/confidence
```

F0와 RMS는 음소 자체보다 억양과 발화 강도를 설명하는 보조 condition으로 사용하며,
phoneme/viseme 정보의 대체재로 사용하지 않는다.

### Priority 5: Temporal refinement

Static RGB와 geometry authority가 통과한 후 16-frame temporal adapter를 추가한다.

- Causal/dilated Conv3D 또는 lightweight temporal transformer
- RGB temporal difference loss
- Landmark velocity/acceleration loss
- Alpha 및 mask boundary temporal consistency
- Optical-flow-warped feature consistency

Temporal model을 먼저 적용하면 잘못된 입 모양을 시간축으로 부드럽게 유지할 뿐이므로,
geometry/audio authority 검증 후에 진행하는 것이 타당하다.

### Priority 6: 평가 체계 확장

| 평가 축 | 권장 지표 |
|---|---|
| Reconstruction | edit PSNR, SSIM, LPIPS |
| Geometry | lip/jaw landmark RMSE, contour IoU |
| Audio synchronization | SyncNet confidence/distance, matched-shuffled advantage |
| Identity | lip/perioral embedding distance, reference-swap stability |
| Boundary | ring color error, gradient error, exterior exact-copy |
| Temporal | landmark jitter, RGB temporal error, alpha temporal excess |
| Artifact | connected lip contour 수, duplicate-lip detection |

## 12. 권장 다음 실험 순서

1. Epoch 16 checkpoint를 V5 static baseline으로 동결한다.
2. Frozen geometry probe와 correct-vs-shuffled geometry loss를 추가한 V5.1 pilot을 학습한다.
3. Causal geometry sweep와 10-pair held-out cross-driving으로 authority를 검증한다.
4. Spatial mouth RGB를 전달하지 않는 global lip-identity condition을 추가한다.
5. Regional perceptual/high-frequency loss를 추가하고 lip identity 및 선명도를 평가한다.
6. Audio FiLM, matched/shuffled ranking 및 16-frame SyncNet을 추가한다.
7. Learned jaw/flesh motion과 temporal refinement를 순차적으로 도입한다.
8. 마지막으로 전체 mixed-domain full training과 test-split 최종 평가를 수행한다.

현재 단계에서 가장 중요한 개선은 단순한 추가 epoch이나 모델 확대가 아니다.
**생성 RGB가 target geometry를 따르도록 직접 감독하고, contour leakage 없이 lip identity를
전달하는 것**이 우선이다. 그 두 조건이 통과한 뒤에 audio authority와 temporal model을
도입해야 각 모듈의 효과를 독립적으로 입증할 수 있다.

## 13. 주요 코드 및 산출물

| 항목 | 경로 |
|---|---|
| V5 model | `0325/src/lower_face_generator_v2/texture_v5.py` |
| V5 dataset | `0325/src/lower_face_generator_v2/dataset_v5.py` |
| V5 mask contract | `0325/src/lower_face_generator_v2/mask_contract_v5.py` |
| V5 losses | `0325/src/lower_face_generator_v2/losses_v5.py` |
| Training entrypoint | `0325/scripts/train_lower_face_texture_v5.py` |
| PowerShell wrapper | `0325/scripts/train_lower_face_texture_v5.ps1` |
| Best checkpoint | `0325/runs/lower_face_texture_v5_full/checkpoint_best.pth` |
| Last checkpoint | `0325/runs/lower_face_texture_v5_full/checkpoint_last.pth` |
| Metric history | `0325/runs/lower_face_texture_v5_full/history.json` |
| 10-sample validation video | `0325/runs/lower_face_texture_v5_epoch16_cross_identity_10x_5view/lower_face_v5_epoch16_cross_identity_validation_10x_5view_noalpha_concat_with_audio_h264.mp4` |

