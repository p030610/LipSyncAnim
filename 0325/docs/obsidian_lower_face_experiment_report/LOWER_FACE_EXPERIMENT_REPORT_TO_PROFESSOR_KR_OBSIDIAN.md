# 음성 구동 하안면 생성 연구 실험 보고서

보고일: 2026년 8월 14일  
기반 문서: `LOWER_FACE_EXPERIMENT_EVIDENCE_GALLERY.md`

## 1. 연구 개요

본 연구는 입력 음성에 맞는 입술 움직임을 생성할 때 입술 영역만
교체하는 기존 방식의 한계를 분석하고, 입술뿐 아니라 턱, 턱끝,
입 주변 피부와 주름을 함께 생성하는 **음성 구동 하안면 생성기**를
개발하는 것을 목표로 한다.

기존 lip-only 파이프라인은 생성된 입술 자체가 비교적 선명하더라도
원본 프레임의 턱 위치, 입꼬리 장력, 입 주변 주름과 생성 입술이 서로
다른 발음을 나타내는 문제가 있었다. 특히 원본 입과 생성 입이 모두
남거나, 입 주변 경계에서 색상 차이와 이중 윤곽이 발생하였다.

이에 연구 범위를 다음과 같이 확장하였다.

```text
기존: 작은 mouth ROI 생성 및 합성

개선: 원본 하안면 articulation 제거
      + 목표 입술/턱/피부 geometry
      + 화자 identity reference
      + 음성 condition
        -> 일관된 하안면 전체 재구성
```

## 2. 핵심 연구 질문

본 연구에서 검증하려는 질문은 다음과 같다.

1. 입술만 생성하는 것보다 하안면 전체를 생성할 때 발음과 얼굴
   움직임의 일관성이 향상되는가?
2. 생성 결과가 단순히 정답 이미지를 복원하는 것이 아니라, 입력된
   geometry와 teeth scalar를 실제로 따르는가?
3. geometry가 제공되더라도 모델이 음성의 phoneme/viseme 정보를
   독립적으로 사용하는가?
4. 시간축 모델이 단순한 프레임 평활화를 넘어 일관된 발음 궤적을
   생성하는가?
5. reference texture와 직접 생성 RGB를 함께 사용할 때 발생하는 이중
   입술 문제를 구조적으로 제거할 수 있는가?

## 3. 데이터와 입력 표현

### 3.1 데이터셋

HDTF와 VoxCeleb2를 결합한 mixed-domain 데이터셋을 사용하였다.
MediaPipe 검출과 하안면 crop QA를 통과한 clip만 학습 대상으로
사용하고, identity-disjoint train/validation/test split을 유지하였다.

두 데이터셋은 다음과 같은 역할을 한다.

- **HDTF:** 비교적 정면이고 고해상도인 장시간 발화 영상
- **VoxCeleb2:** 다양한 화자, 자세, 조명, 해상도를 포함하는 실제 환경
  영상

### 3.2 프레임별 학습 입력

```text
masked source lower-face crop       [3, 256, 320]
same-identity reference crops       5장
canonical lower-face geometry       [93, 3]
source projection                   projection19 + crop affine
projected source-space landmarks
lip / motion / edit / nose masks
target lower-face RGB
```

목표 geometry는 source 프레임의 `projection19`와 crop affine을 통해
source 좌표계로 재투영한다. 따라서 canonical geometry와 실제 영상 내
배치 정보를 분리하면서도, 목표 입 모양을 source 얼굴의 자세와 위치에
맞게 배치할 수 있다.

음성 실험에서는 Wav2Vec2 layer-6 temporal feature를 사용하였다. 초기
M7 cross-driving 실험은 Wav2Vec feature와 별도 prosody feature를 함께
사용했지만, 후속 V4I/R7C renderer는 주로 Wav2Vec condition과 SyncNet
감독을 사용한다. F0와 RMS energy의 명시적 통합은 향후 V5 확장
대상이다.

## 4. 실험 설계 원칙

### 4.1 복원 성능과 제어 성능의 분리

PSNR이 높다는 사실만으로 모델이 입력 geometry나 audio를 사용한다고
판단하지 않았다. 모델이 source 또는 reference 이미지를 복사해도
복원 loss를 낮출 수 있기 때문이다.

따라서 다음과 같은 counterfactual 실험을 추가하였다.

```text
source/reference 고정 + geometry만 변경
source/reference/geometry 고정 + audio만 shuffle
정확한 geometry 대 shuffled geometry
matched audio 대 shifted/shuffled audio
teeth scalar 0 대 1
```

### 4.2 정량 지표와 시각 검수의 병행

사용한 주요 지표는 다음과 같다.

- Edit-region PSNR/SSIM/LPIPS
- Lip, jaw, flesh landmark error
- Teeth scalar MAE
- Boundary color/gradient error
- Alpha temporal excess
- Geometry intervention response와 monotonicity
- Matched-versus-shuffled audio advantage
- 16-frame temporal/sync 평가

모든 정량 gate를 통과하더라도 이중 입술, 비정상 경계 또는 identity
붕괴가 보이면 최종 모델로 채택하지 않았다.

## 5. 단계별 실험과 결과

### 5.1 Lip-only 방식에서 하안면 전체 재구성으로 전환

기존 방식은 작은 입 ROI를 원본 얼굴 위에 합성하였다. 이 방식은 원본
턱과 입 주변 피부가 유지되므로 생성 입술과 원본 발화 표정이 충돌했다.

새 데이터셋에서는 코 아래의 안전한 하안면 영역을 제거하고, 입술,
구강, 턱, 턱끝, 입 주변 피부를 하나의 completion 문제로 정의하였다.
이 변화는 이후 실험 전체의 기본 문제 정의가 되었다.

### 5.2 M3: 다중 reference 하안면 생성

**변경 사항:** 한 장의 reference 대신 동일 화자의 서로 다른 프레임
5장을 사용하였다.

| 지표 | Reference 1장 | Reference 5장 | 변화 |
|---|---:|---:|---:|
| Edit PSNR | 21.55 dB | 22.03 dB | +0.48 dB |
| Geometry error | 7.25 px | 7.00 px | -0.25 px |
| Lip error | 5.51 px | 5.19 px | -0.32 px |
| Teeth MAE | 0.222 | 0.189 | -0.033 |

다중 reference는 identity texture와 치아 정보를 보완했지만, 생성
결과가 전체적으로 흐리고 하안면 상단에 수평 경계가 남았다.

**M3 결과 영상**

![[media/lower_face_generator_v2_milestone3_final__heldout_hdtf_source_gt_generated_h264.mp4]]

### 5.3 M4-M7F: 경계와 합성 안정화

**M4 변경 사항:** 경계 색상, gradient, alpha target, alpha smoothness
loss를 추가하였다.

- Boundary color error: 27.9% 감소
- Boundary gradient error: 44.1% 감소
- Ring alpha error: 83.3% 감소

**M5-M6 변경 사항:** 수평 경계를 pose-aware 곡선으로 교체하고,
상단 overlap band에 supervised alpha를 도입하였다.

- Upper-boundary color error: 36.0% 감소
- Upper-alpha error: 92.5% 감소
- 대신 Edit PSNR은 약 0.26 dB 감소

**M6 상단 경계 비교 영상**

![[media/lower_face_generator_v2_m6_upper_overlap_v2_comparison__heldout_hdtf_source_gt_generated_h264.mp4]]

**M7F 변경 사항:** source와 generated 영역 사이의 low-frequency 색상
차이를 boundary-conditioned correction으로 보정하였다.

- Upper-boundary color error: 추가 33.6% 감소
- HDTF PSNR: +0.086 dB
- VoxCeleb2 PSNR: -0.170 dB

즉 경계는 개선되었지만, 강한 yaw와 저품질 영상에서 구조 불일치는
남았다.

**M7F 경계 보정 영상**

![[media/lower_face_generator_v2_m7f_comparison__hdtf_m7e_vs_m7f_h264.mp4]]

### 5.4 M7: 초기 cross-speaker audio-driving

`AnnMarieBuerkle_0`을 source identity로 사용하고,
`DanKildee1_0`의 음성을 driving input으로 사용하였다.

```text
DanKildee audio
  -> Wav2Vec-L6 + prosody
  -> identity-factored audio-motion120
  -> AnnMarie source projection19
  -> lower-face generation
```

이 실험에서는 Dan의 GT geometry를 사용하지 않았다. 따라서 실제
cross-speaker audio-driving 예시에 해당한다. 다만 후속 coordinate와
causal-authority 수정 이전 결과이므로 최종 성능을 대표하지는 않는다.

**M7 음성 포함 cross-driving 영상**

![[media/lower_face_generator_v2_m7_cross_drive__AnnMarieBuerkle_source_DanKildee_audio_crossdriven_3view_h264.mp4]]

### 5.5 M8: 전체 accepted pool 학습

50-identity pilot에서 전체 accepted mixed-domain 데이터로 학습 범위를
확장하였다.

| 지표 | M7F | M8 | 변화 |
|---|---:|---:|---:|
| Edit PSNR | 20.181 | 20.811 dB | 향상 |
| Edit SSIM | 0.6049 | 0.6357 | 향상 |
| LPIPS | 0.1222 | 0.1189 | 향상 |
| Geometry error | 9.223 | 8.215 px | 향상 |
| Teeth MAE | 0.1908 | 0.1546 | 향상 |

M8은 M-series 중 가장 우수한 frame checkpoint가 되었지만, 이 결과만
으로는 입력 geometry가 생성 결과의 원인이라는 사실을 증명할 수
없었다.

### 5.6 M9/M9B: 시간축 refinement

M8을 고정하고 causal temporal residual adapter를 추가하였다. M9B는
lip Laplacian, high-frequency distillation, LPIPS loss를 추가하였다.

| 지표 | M8 frame | M9B temporal |
|---|---:|---:|
| Edit PSNR | 20.307 | 20.870 dB |
| Temporal RGB | 0.03473 | 0.03400 |
| Alpha temporal excess | 0.04320 | 0.00355 |
| LPIPS | 0.13034 | 0.13270 |

시간 안정성과 pixel reconstruction은 개선되었지만 LPIPS는 악화되었다.
즉 temporal adapter가 영상을 부드럽게 만들면서 세부 질감을 일부
평균화한 것으로 판단하였다.

**M8/M9B 시간축 비교 영상**

![[media/lower_face_generator_v2_m9b_acceptance__hdtf_m8_vs_m9_025x_h264.mp4]]

### 5.7 V3: 파라미터 증가 실험의 부정적 결과

모델 크기를 3.76M에서 11.93M으로 늘리고 refinement tower를 추가했다.
고정된 articulation의 선명도는 일부 향상되었지만, geometry 변화가
출력 변화의 원인이 되지는 않았다.

이 실험을 통해 **모델 용량 증가나 추가 epoch만으로 controllability가
생기지 않는다**는 결론을 얻었다. 이후 구조를 geometry-first 방식으로
재설계하였다.

### 5.8 V4A: Geometry-only structure network

V4A는 RGB, source, reference, audio를 전혀 입력받지 않고 projected
geometry만으로 다음 구조를 예측한다.

```text
lip/oral support
jaw/flesh motion support
full edit support
structure confidence
```

| 지표 | HDTF | VoxCeleb2 |
|---|---:|---:|
| Lip/oral IoU | 0.9728 | 0.9462 |
| Motion IoU | 0.9550 | 0.9052 |
| Edit IoU | 0.9611 | 0.9209 |

Target retrieval accuracy는 1.0, counterfactual response ratio는 0.9097을
기록하였다. 이 결과는 geometry가 appearance와 독립적으로 공간 구조를
제어할 수 있음을 보여준다.

![[media/lower_face_structure_v4a_mixed50__preview_epoch_001.jpg]]

*V4A mixed-domain 결과*

### 5.9 V4B: Geometry-indexed texture decoder

V4B는 5개 reference의 feature를 각 landmark 위치에서 추출하고, 목표
landmark 위치에 배치하여 identity texture를 복원한다. 동시에 direct
RGB decoder가 움직이는 입과 피부를 생성한다.

| 지표 | HDTF | VoxCeleb2 |
|---|---:|---:|
| Edit PSNR | 23.71 dB | 22.19 dB |
| Reference-swap geometry drift | 1.04 px | 1.95 px |
| Correct geometry probe error | 7.48 px | 11.02 px |
| Shuffled geometry probe error | 17.10 px | 19.87 px |

Correct geometry가 shuffled geometry보다 명확히 우수했으므로 geometry
condition의 영향은 확인되었다. 그러나 reference RGB와 direct RGB를
soft mixture로 결합한 설계가 후속 단계에서 이중 입술의 원인이 되었다.

![[media/lower_face_texture_v4b_final__preview_epoch_005.jpg]]

*V4B texture 결과*

### 5.10 R0-R5: 좌표계와 배치 오류 수정

R0-R3에서는 crop 좌표, landmark 좌표, canonical geometry, source pose를
명시적으로 분리하였다. 목표 geometry를 source의 `projection19`와 affine
transform을 통해 정확히 재투영하고, 모든 mask를 source 좌표에서 다시
생성하였다.

R5는 `AnnMarieBuerkle_0` source frame과 동일 clip의 `+60 frame` geometry를
사용하여 time-shifted articulation 배치를 검증하였다.

**R5 source-pose alignment 검수 영상**

![[media/lower_face_v4_r5_alignment__AnnMarieBuerkle_0_r5_alignment_review_h264.mp4]]

이 실험은 이전에 RGB 생성 문제로 보였던 일부 오류가 실제로는 좌표계
불일치와 잘못된 mask 배치 때문이었음을 확인하였다.

### 5.11 R6: 고주파 detail 복원

**R6A:** frozen renderer 위에 identity/detail residual을 추가하였다.
다만 target 고주파 에너지의 약 29-32%만 복원하였다.

**R6A identity/detail 영상(동기화된 driver 음성 포함)**

![[media/lower_face_identity_detail_v4e_crossdrive__AnnMarieBuerkle_0_r5_alignment_review_with_driver_audio_h264.mp4]]

이 영상의 음성은 `+60 frame`의 driving geometry와 같은 시간대에서
후처리로 mux한 검수용 음성이다. R6A 모델 자체에는 audio가 입력되지
않았다.

**R6C:** lip, teeth, skin에 geometry-conditioned regional PatchGAN을
적용하였다. 짧은 pilot에서는 detail이 개선되었지만 full-data 학습에서는
입술, 치아, 수염 주변의 edge-dominant residual이 증가하여 중단하였다.

**R6A/R6C 비교 영상**

![[media/lower_face_adversarial_v4g_crossdrive__AnnMarieBuerkle_0_r6a_vs_r6c.mp4]]

이 결과는 adversarial loss를 장시간 적용하는 것보다 영역별 강도와
checkpoint gate를 엄격히 관리해야 함을 보여준다.

### 5.12 R7A-R7B: Geometry와 teeth causal authority

R7A는 source와 reference를 고정하고 다음 변수만 각각 5단계로
변경하였다.

```text
mouth opening
mouth width
upper-lip height
jaw opening
corner smile
teeth scalar
```

**R7A causal geometry sweep 영상**

![[media/lower_face_r7a_causal_audit__hdtf_r7a_causal_sweeps_h264.mp4]]

R7A는 기존 모델이 일부 lip 변수는 따르지만 HDTF jaw와 VoxCeleb2 teeth
condition을 무시한다는 사실을 발견하였다.

R7B에서는 bounded authority adapter와 독립 teeth branch를 추가하고,
source/reference가 동일한 counterfactual jaw/teeth pair로 학습하였다.
그 결과 두 도메인에서 6개 control gate가 모두 통과하였다. Epoch 1의
PSNR 감소는 HDTF 0.187 dB, VoxCeleb2 0.181 dB로 제한되었다.

![[media/lower_face_r7b_selected_causal_audit__hdtf_r7a_causal_sheet.jpg]]

*R7B HDTF causal 결과*

![[media/lower_face_r7b_selected_causal_audit__voxceleb2_r7a_causal_sheet.jpg]]

*R7B VoxCeleb2 causal 결과*

### 5.13 R7C-R7E: Audio authority와 temporal sync

R7C의 초기 실험에서는 exact target geometry가 이미 발음을 설명하므로
audio가 무시되었다. 이를 방지하기 위해 audio-causal branch에서 세부
lip opening과 teeth 정보를 일부 제거하고, matched audio가 해당 정보를
복원하도록 설계하였다.

```text
17-step Wav2Vec-L6 window
  + coarse geometry
  -> audio residual

matched audio result must outperform shuffled audio result
```

| 도메인 | Audio advantage | Audio response |
|---|---:|---:|
| HDTF | +0.000470 | 0.002851 |
| VoxCeleb2 | +0.000147 | 0.003076 |

![[media/lower_face_r7c_audio_audit__r7c_matched_vs_shuffled_sheet.jpg]]

*R7C matched/shuffled audio*

R7D는 16-frame Stable SyncNet loss를 frame-wise adapter에 적용했으나,
sequence trajectory를 학습하지 않고 critic score만 낮추는 easy path가
나타나 기각하였다.

R7E는 dilated Conv3D를 이용해 16-frame temporal processing을 명시적으로
추가하였다. Timing, cross-speaker, geometry-regression 수치 gate는
통과했지만, 최종 시각 검수에서 이중 입술이 발견되어 기각하였다.

![[media/assets__lower_face_double_lip_artifact_focus.jpg]]

*이중 입술 artifact 확대 비교*

위 그림에서 `ALIGNED REFERENCE`와 `DIRECT RGB`는 서로 다른 높이와
형태의 입을 가진다. `V4B TEXTURE`의 soft mixture에서 두 수평 입술
윤곽이 동시에 나타나며, 이 잘못된 구조가 `R7C OUTPUT`과 `R7E OUTPUT`
까지 유지된다. `HARD LIP OWNERSHIP`은 원인 확인을 위한 inference
ablation이며, 최종 해결책은 V5 ownership mask로 renderer를 다시
학습하는 것이다.

![[media/lower_face_r7e_visual_audit__r7e_target_vs_r7c_vs_temporal_sheet.jpg]]

*R7E 결과 비교*

![[media/lower_face_r7e_ghosting_audit__ghosting_path_sheet.jpg]]

*R7E branch별 이중 입술 분석*

분석 결과 이중 입술은 temporal model에서 새로 발생한 것이 아니었다.
V4B 단계에서 서로 다른 위치의 aligned reference mouth와 direct-generated
mouth를 soft blend하면서 처음 발생했고, 후속 detail, geometry, audio,
temporal adapter가 이미 잘못된 이미지를 보정하는 구조였다.

## 6. 현재 제안 구조: V5 Exclusive Ownership

V5는 다음과 같이 각 픽셀의 생성 주체를 상호 배타적으로 정의한다.

```text
direct mouth decoder  -> 입술과 구강만 독점
reference decoder     -> 입이 제외된 안전한 identity skin만 담당
transition decoder    -> mouth/skin 경계만 담당
original source RGB   -> 코와 edit 영역 외부를 그대로 유지
```

기존 V4B의 문제 식은 다음과 같다.

```text
completion = aligned_reference * reference_skip
           + direct_rgb * (1 - reference_skip)
```

V5에서는 reference mouth와 generated mouth가 동일한 픽셀 주변에 동시에
기여하는 것을 금지한다. 하안면 core는 불투명하게 삽입하고, soft alpha는
외부 2-3 px feather와 상단 transition에만 허용한다.

![[media/assets__lower_face_mask_contract_v5.jpg]]

*V5 same-frame GT mask QA*

![[media/assets__lower_face_mask_contract_v5_cross_articulation.jpg]]

*V5 cross-articulation mask placement*

주의할 점은 V5 mask contract와 visualization은 구현되었지만, V5 RGB
renderer와 downstream geometry/audio/temporal adapter의 재학습은 아직
수행되지 않았다는 것이다. 따라서 현재 V5는 최종 결과가 아니라,
R7E에서 확인된 구조적 문제를 해결하기 위한 다음 실험 설계이다.

## 7. 현재까지의 주요 결론

1. **입술만 교체하는 문제 정의는 불충분하다.** 자연스러운 발화를 위해
   턱, 턱끝, 입 주변 피부를 함께 생성해야 한다.
2. **좌표계 오류는 생성기 성능과 분리해 검증해야 한다.** Source-pose
   reprojection을 통해 실제 배치 오류를 줄일 수 있었다.
3. **높은 PSNR은 controllability의 증거가 아니다.** Geometry/audio
   counterfactual이 별도로 필요하다.
4. **모델 크기나 epoch 증가만으로 condition 사용을 강제할 수 없다.**
   Easy path를 차단하는 architecture와 loss가 필요하다.
5. **Frame-wise SyncNet 적용만으로 시간적 발음 궤적이 생기지 않는다.**
   명시적인 sequence model이 필요하다.
6. **이중 입술 문제는 blending 후처리가 아니라 RGB branch ownership
   문제이다.** 따라서 V4B부터 다시 학습해야 한다.

## 8. 한계

- R7C audio advantage는 양수지만 절대 크기가 작고, 일부 sample에서는
  matched audio가 shuffled audio보다 우수하지 않았다.
- R7E는 수치 gate를 통과했으나 이중 입술로 인해 최종 사용이 불가능하다.
- VoxCeleb2의 pose, facial hair, 낮은 해상도는 HDTF보다 어렵다.
- 현재 main renderer에는 F0, RMS energy 등 명시적인 prosody condition이
  통합되어 있지 않다.
- V5의 성능 향상은 아직 학습 결과로 검증되지 않았다.

## 9. 다음 실험 계획

1. Accepted HDTF/VoxCeleb2 전체에 V5 source-space ownership mask를
   생성하고 same-frame/cross-articulation QA를 분리한다.
2. V4A geometry structure는 유지하되 V4B soft RGB mixture를 제거한다.
3. Audio와 temporal adapter 없이 V5 static RGB renderer를 먼저 학습한다.
4. Single-contour, geometry-shuffle, reference/source articulation invariance,
   held-out identity gate를 통과시킨다.
5. Geometry/teeth authority를 V5 output distribution에서 재학습한다.
6. Wav2Vec matched/shuffled ranking을 재도입하고, 필요하면 F0/RMS prosody
   branch를 geometry를 침범하지 않는 보조 condition으로 추가한다.
7. 마지막으로 16-frame SyncNet 및 Conv3D temporal refinement를 학습한다.

## 10. 대표 영상 목록

| 실험 | 영상 | 입력 성격 | 음성 |
|---|---|---|---|
| M3 | **하안면 최초 생성**

![[media/lower_face_generator_v2_milestone3_final__heldout_hdtf_source_gt_generated_h264.mp4]] | Same-identity reconstruction | 없음 |
| M6 | **상단 overlap 개선**

![[media/lower_face_generator_v2_m6_upper_overlap_v2_comparison__heldout_hdtf_source_gt_generated_h264.mp4]] | Same-identity reconstruction | 없음 |
| M7 | **Cross-speaker audio driving**

![[media/lower_face_generator_v2_m7_cross_drive__AnnMarieBuerkle_source_DanKildee_audio_crossdriven_3view_h264.mp4]] | AnnMarie source + Dan audio | AAC 있음 |
| M7F | **Low-frequency boundary correction**

![[media/lower_face_generator_v2_m7f_comparison__hdtf_m7e_vs_m7f_h264.mp4]] | Boundary ablation | 없음 |
| M9B | **Frame/temporal 비교**

![[media/lower_face_generator_v2_m9b_acceptance__hdtf_m8_vs_m9_025x_h264.mp4]] | 16-frame reconstruction | 없음 |
| R5 | **Source-pose alignment**

![[media/lower_face_v4_r5_alignment__AnnMarieBuerkle_0_r5_alignment_review_h264.mp4]] | Same-identity +60 frame geometry | 없음 |
| R6A | **Identity/detail residual**

![[media/lower_face_identity_detail_v4e_crossdrive__AnnMarieBuerkle_0_r5_alignment_review_with_driver_audio_h264.mp4]] | R5와 동일한 geometry 입력 | 검수용 AAC 후처리 mux; 모델 입력 아님 |
| R6C | **Regional PatchGAN 비교**

![[media/lower_face_adversarial_v4g_crossdrive__AnnMarieBuerkle_0_r6a_vs_r6c.mp4]] | R6A/R6C ablation | 없음 |
| R7A | **Causal geometry sweep**

![[media/lower_face_r7a_causal_audit__hdtf_r7a_causal_sweeps_h264.mp4]] | 고정 source + 합성 control | 없음 |

## 11. 최종 요약

본 연구의 현재 성과는 단순히 더 큰 lip-sync 모델을 학습한 것이 아니라,
하안면 생성 문제에서 실패 원인을 **문제 정의, 좌표계, geometry authority,
audio authority, temporal authority, pixel ownership**으로 분해하고 각각을
통제 실험으로 검증했다는 점에 있다.

현재까지 가장 중요한 발견은 다음 두 가지이다.

1. 하안면 전체 생성은 lip-only 합성보다 올바른 연구 방향이다.
2. 현재 최종 품질을 제한하는 핵심 원인은 모델 크기가 아니라 V4B의
   reference/direct mouth soft mixture이다.

따라서 다음 단계에서는 기존 checkpoint를 단순히 추가 학습하지 않고,
V5 exclusive-ownership renderer를 새로 학습하여 이중 입술 문제를
구조적으로 제거한 뒤 geometry와 audio controllability를 다시 검증할
예정이다.
