# Lower-Face Generator V5 구현 및 실험 계획

작성일: 2026년 8월 15일  
상태: 영문 canonical 계획의 한국어 companion 문서

향후 V5 구현과 milestone 판단은 영문 canonical 문서
[`LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN.md`](LOWER_FACE_GENERATOR_V5_IMPLEMENTATION_PLAN.md)를
기준으로 한다.

관련 문서:

- [V5 전체 아키텍처](LOWER_FACE_GENERATOR_ARCHITECTURE_V5.md)
- [V5 마스크 계약](LOWER_FACE_MASK_CONTRACT_V5.md)
- [기존 실험 증거 정리](LOWER_FACE_EXPERIMENT_EVIDENCE_GALLERY.md)
- [교수님 보고용 실험 보고서](LOWER_FACE_EXPERIMENT_REPORT_TO_PROFESSOR_KR.md)

## 1. 개발 목적

V5의 목적은 기존 V4B/R7E에서 발생한 이중 입술 artifact를 후처리로
가리는 것이 아니라, RGB 생성 단계에서 구조적으로 발생하지 못하게
하는 것이다.

기존 V4B는 다음과 같이 reference RGB와 direct RGB를 같은 픽셀에서
soft blending하였다.

```text
completion = aligned_reference_rgb * reference_skip
           + direct_completion * (1 - reference_skip)
```

Reference 입과 direct-generated 입의 위치가 다를 경우 두 입술 윤곽이
동시에 남는다. 이후 geometry, audio, temporal adapter는 이미 잘못된
completion을 입력으로 받기 때문에 근본적인 해결이 불가능하다.

V5에서는 입, 피부, 경계, 원본 보존 영역의 픽셀 소유권을 상호
배타적으로 분리한다.

```text
입술/치아/구강       -> direct mouth decoder
안전한 하안면 피부   -> reference skin decoder
입-피부 전이 영역    -> transition decoder
코와 edit 영역 외부  -> original source RGB
```

## 2. 유지할 요소와 교체할 요소

### 2.1 유지

- HDTF/VoxCeleb2 accepted mixed-domain 데이터셋
- Identity-disjoint split
- `320 x 256` 하안면 crop 계약
- Canonical lower-face geometry `93 x 3`
- `projection19`와 `face_to_crop_affine`
- Target geometry의 source-pose 재투영
- V4A geometry-first structure network
- 동일 화자의 reference 5장
- MediaPipe 기반 nose exclusion
- R7A causal geometry 검증 프로토콜
- Matched/shuffled audio 검증 프로토콜
- 16-frame temporal/SyncNet 평가 방식

### 2.2 교체 또는 재학습

- V4B의 `reference_skip` 기반 mouth RGB soft mixture
- V4B completion 위에서 학습된 V4F/R6C detail checkpoint
- V4H/R7B geometry/teeth authority checkpoint
- V4I/R7C audio authority checkpoint
- V4K/R7E temporal checkpoint

후속 checkpoint를 재학습하는 이유는 해당 모델들이 V4B의 이중 입술
분포를 이미 입력으로 사용했기 때문이다.

## 3. V5 마스크 계약

### 3.1 Articulation support

```text
source_lip_support
  = source 프레임에서 검출된 입술/구강 영역

target_lip_support
  = target geometry를 source pose로 재투영한 입술/구강 영역

aligned_reference_guard
  = reference 정렬 오차를 허용하기 위한 target mouth 주변 guard

swept_mouth_union
  = source mouth에서 target mouth까지 연결한 전체 articulation 이동 영역
```

`swept_mouth_union`은 source의 기존 입을 제거하고 target 입이 이동할
공간을 확보한다. Raw reference 좌표는 source mask에 직접 합치지 않는다.

### 3.2 Anatomical support

```text
source_native_edit
  = source의 코 아래 하안면 영역

target_driven_support
  = target lower-face motion을 source 좌표로 배치한 영역

edit_union
  = source_native_edit
  U target_driven_support
  U swept_mouth_union
  - nose_exclusion
```

Disconnected component는 제거하고 source native lower face와 연결된
component만 유지한다.

### 3.3 Pixel ownership

```text
direct_rgb_ownership
  = 입술, 치아, 구강 및 mouth uncertainty core

safe_reference_skin
  = edit_union 내부 피부
  - dilated direct_rgb_ownership

mouth_skin_transition
  = edit_union
  - direct_rgb_ownership
  - safe_reference_skin
```

필수 조건:

```text
direct_rgb_ownership ∩ safe_reference_skin = 0
direct_rgb_ownership ∩ mouth_skin_transition = 0
safe_reference_skin ∩ mouth_skin_transition = 0
```

### 3.4 Alpha 계약

- `opaque_inpaint_core`: alpha를 1로 고정한다.
- `outer_feather`: edit 영역 바깥쪽 2-3 px에서만 fractional alpha를
  허용한다.
- `upper_transition`: nose-base/cheek 경계의 제한된 soft alpha 영역이다.
- `nose_exclusion`: 생성 alpha를 0으로 고정한다.
- Edit 영역 외부: source RGB와 bit-exact하게 동일해야 한다.

## 4. V5 Static RGB 아키텍처

```text
target geometry93x3
 + source projection19
 + face-to-crop affine
       -> source-space projected landmarks
       -> frozen/warm-start V4A structure fields

source RGB + edit_union
       -> completely masked lower-face source
       -> contextual source encoder

five reference RGB + reference landmarks
       -> geometry-indexed reference encoder
       -> aligned skin features

context + structure + geometry
       -> direct mouth/oral RGB decoder

aligned skin features + structure
       -> safe reference-skin decoder

context + mouth/skin boundary fields
       -> transition/illumination decoder

three exclusive RGB outputs + ownership masks
       -> completed lower-face RGB
       -> opaque core + narrow exterior feather
       -> final source-preserving frame
```

Audio와 temporal module은 static RGB renderer가 통과하기 전에는 연결하지
않는다.

## 5. 학습 Loss 계획

### 5.1 RGB reconstruction

- Direct mouth region Charbonnier/L1 loss
- Safe reference skin reconstruction loss
- Transition-region reconstruction loss
- Full edit-region reconstruction loss

각 loss는 담당 ownership mask 안에서만 계산한다.

### 5.2 Perceptual/detail

- Lip/oral LPIPS
- Regional Laplacian/high-frequency loss
- Teeth/oral gradient loss
- Safe-skin identity texture loss

PatchGAN은 static reconstruction이 통과한 뒤 짧은 pilot에서만 사용한다.
Full-data adversarial 학습은 detail error와 edge artifact stop gate를
통과할 때만 계속한다.

### 5.3 Geometry authority

- Correct geometry reconstruction
- Correct-versus-shuffled geometry ranking
- Rendered RGB geometry probe loss
- Jaw/teeth monotonic counterfactual loss
- Reference swap geometry invariance

### 5.4 Ownership and boundary

- Ownership overlap은 deterministic construction에서 0이어야 한다.
- Reference mouth leakage penalty
- Single connected lip-contour gate
- Transition color/gradient loss
- Outer feather alpha target/smoothness loss
- Nose/exterior exact-copy loss

### 5.5 Temporal and audio loss

Static renderer 승인 후 별도 milestone에서 추가한다.

- Matched-versus-shuffled Wav2Vec ranking
- Shifted audio ranking
- Optional F0/RMS prosody modulation
- Stable SyncNet 16-frame clip loss
- Temporal RGB/landmark/alpha loss
- Conv3D residual magnitude regularization

## 6. 구현 Milestone

## V5.0: 계약 고정 및 단위 테스트

구현 대상:

```text
0325/src/lower_face_generator_v2/mask_contract_v5.py
0325/tests/test_lower_face_mask_contract_v5.py
```

테스트 항목:

1. Target geometry의 source-space reprojection
2. Source/target lip support 생성
3. Swept union 연결성
4. Nose exclusion 적용
5. Ownership mask 상호 배타성
6. Opaque core와 feather 생성
7. Exterior bit-exact 보존

통과 기준:

- 모든 synthetic unit test 통과
- NaN/Inf 없음
- Ownership overlap pixel 수 0
- Nose generated-alpha pixel 수 0

## V5.1: 2-clip 데이터 pilot

대상:

- HDTF 1 clip
- VoxCeleb2 1 clip

각 clip에 대해 다음 cache를 생성한다.

```text
source_lip_support.npy
target_lip_support.npy
aligned_reference_guard.npy
swept_mouth_union.npy
edit_union.npy
nose_exclusion.npy
direct_rgb_ownership.npy
safe_reference_skin.npy
mouth_skin_transition.npy
opaque_inpaint_core.npy
outer_feather.npy
alpha_target.npy
```

QA sheet를 두 종류로 분리한다.

1. **Same-frame GT QA:** RGB, landmark, mask가 동일 timestamp
2. **Cross-articulation QA:** target `t`를 source `s`에 재투영하며 target
   RGB를 pixel GT로 취급하지 않음

통과 기준:

- Same-frame landmark/mask 육안 정렬
- Cross-articulation target control coverage 100%
- Direct/reference ownership overlap 0
- Edit/nose overlap 0
- Mask temporal disconnected island 없음

## V5.2: Accepted 전체 데이터 cache

V5.1 통과 후에만 HDTF/VoxCeleb2 accepted clip 전체를 변환한다.

필수 출력:

```text
manifest_v5.jsonl
summary_v5.json
errors_v5.jsonl
qa_rejected_v5.jsonl
```

진행률은 clip 단위가 아니라 전체 clip 기준으로 foreground에 표시한다.

```text
[completed / total] clips
accepted / rejected / failed
processed frames
ETA
```

기존 V2 데이터는 삭제하거나 덮어쓰지 않고 병렬 디렉터리에 보존한다.

## V5.3: Exclusive renderer 구현

구현 대상:

```text
0325/src/lower_face_generator_v2/texture_v5.py
0325/src/lower_face_generator_v2/dataset_v5.py
0325/src/lower_face_generator_v2/losses_v5.py
0325/scripts/train_lower_face_texture_v5.py
0325/scripts/train_lower_face_texture_v5.ps1
```

필수 출력 tensor:

```text
direct_mouth_rgb
reference_skin_rgb
transition_rgb
completed_lower_face
final_output
```

V5 모델 안에는 `reference_skip` 또는 reference/direct mouth soft blend가
존재해서는 안 된다.

## V5.4: One-identity overfit

목적은 모델 capacity와 ownership contract가 한 얼굴에서 성립하는지
확인하는 것이다.

검증:

- 서로 다른 source/target articulation 최소 8개
- Reference 5장
- Correct/shuffled geometry
- Reference articulation swap
- Teeth 0/1

통과 기준:

- Target retrieval accuracy 100%
- Correct geometry가 shuffled geometry보다 우수
- Reference swap으로 mouth 위치가 움직이지 않음
- 8개 articulation 모두 single lip contour
- Exterior maximum error 0
- Nose generated-alpha 0
- 육안상 이중 입술 없음

## V5.5: Mixed 50-identity pilot

HDTF와 VoxCeleb2를 identity-balanced하게 학습하고 도메인별로 별도
평가한다.

통과 기준:

- 두 도메인 모두 V4B 대비 심각한 PSNR/LPIPS 붕괴 없음
- Correct geometry가 shuffled geometry보다 유의하게 우수
- Reference-swap mouth drift가 2 px 이하
- Ownership leakage 0
- Single-contour visual gate 100%
- HDTF/VoxCeleb2 각각 cross-articulation 영상 검수 통과

정량 지표가 통과해도 하나의 명확한 이중 입술 사례가 발견되면
checkpoint를 기각한다.

## V5.6: Full static training

V5.5가 통과한 경우에만 accepted 전체 데이터로 학습한다.

운영 원칙:

- 짧은 checkpoint block 단위로 실행
- HDTF/VoxCeleb2 지표를 별도 기록
- Aggregate metric만으로 best checkpoint를 선택하지 않음
- 매 block마다 fixed cross-articulation sample 재생성
- Detail/adversarial pressure가 증가하면 자동 중단

Static V5 best checkpoint가 승인되기 전에는 audio 또는 temporal module을
학습하지 않는다.

## V5.7: Geometry/teeth authority 재학습

V5 static output distribution을 기준으로 R7B protocol을 다시 적용한다.

고정 조건:

```text
source RGB
five references
pose/projection
```

변경 조건:

```text
mouth_open
mouth_width
upper_lip_height
jaw_open
corner_smile
teeth scalar
```

통과 기준:

- 모든 control이 두 도메인에서 올바른 방향으로 변화
- Monotonicity gate 통과
- Teeth 0/1이 시각적으로 구별됨
- Geometry authority 추가 후 이중 입술 재발 없음

## V5.8: Audio authority

입력:

```text
Wav2Vec2 layer-6       phoneme/viseme
F0                     pitch
voiced probability     voiced/unvoiced 상태
RMS/log energy         발화 강도
F0/RMS derivative      prosody transition
```

역할 분리:

- Geometry: 입술과 턱의 공간 배치
- Wav2Vec: viseme와 발음 내용
- F0/RMS: 턱/피부 움직임의 강도와 prosody modulation

Prosody가 geometry 위치를 덮어쓰지 못하도록 residual/gate 범위를
제한한다.

통과 기준:

- Matched audio가 shuffled audio보다 우수
- Shifted audio의 sync score가 악화
- Cross-speaker audio에서도 identity 유지
- Audio 제거 시 geometry-only bypass가 bit-stable
- Audio branch가 새로운 입 윤곽을 중복 생성하지 않음

## V5.9: Temporal authority

Static/audio V5가 승인된 뒤 16-frame sequence model을 학습한다.

```text
per-frame V5 output
 + audio residual/code
 + lip/motion/edit masks
       -> Conv3D temporal adapter
       -> bounded RGB correction
```

통과 기준:

- Temporal RGB error 감소
- Landmark velocity 악화 없음
- Motion amplitude 보존
- Alpha temporal excess 감소
- LPIPS 허용 범위 내 유지
- Long-video stitching에서 boundary jump 없음
- 모든 프레임 single-contour gate 통과

## V5.10: 최종 full-pipeline 평가

평가 세트:

1. HDTF same-frame reconstruction
2. VoxCeleb2 same-frame reconstruction
3. Same-identity time-shifted geometry driving
4. Cross-speaker audio driving
5. Geometry scalar controllability sweep
6. Teeth score ablation
7. Prosody ablation
8. 16-frame 및 long-video temporal evaluation

필수 비교:

```text
GT 또는 audio driver
source
V4B/R7E baseline
V5 static
V5 + geometry/audio authority
V5 + temporal
```

## 7. 최종 Acceptance Gate

V5를 최종 모델로 인정하려면 다음 조건을 모두 만족해야 한다.

### 구조

- Reference/direct mouth RGB soft mixture 없음
- Ownership mask overlap 0
- Single connected lip contour 100%
- Nose와 exterior exact source 보존

### Geometry

- Correct geometry가 shuffled geometry보다 우수
- Source/reference articulation 변경으로 mouth 위치가 이동하지 않음
- Jaw/teeth를 포함한 causal sweep 통과

### Audio

- Matched audio advantage 양수
- Shifted/shuffled audio 대비 sync 향상
- Cross-speaker audio에서 identity 유지

### 영상 품질

- 두 도메인에서 PSNR/SSIM/LPIPS 보고
- Lip/oral detail과 teeth visibility 육안 검수
- Ring, upper boundary, nose boundary artifact 없음

### 시간축

- Frame jitter 감소
- 발음 전환이 연속적
- Long-video stitching 안정
- Temporal module이 static V5의 단일 입술을 훼손하지 않음

## 8. 중단 조건

다음 중 하나가 발생하면 해당 실험을 즉시 중단하고 원인을 먼저
분석한다.

- 이중 입술 1건 이상
- Reference mouth leakage 확인
- Mask coordinate mismatch
- Nose generated-alpha 발생
- Exterior source pixel 변화
- Shuffled geometry가 correct geometry와 동등하거나 우수
- Audio condition을 바꿔도 출력이 변하지 않음
- Adversarial training으로 edge artifact 증가
- Temporal training으로 LPIPS 또는 lip detail 급격히 악화

## 9. 즉시 수행할 다음 작업

첫 구현 작업은 full training이 아니다.

```text
V5.0 mask_contract_v5.py + unit tests
        ↓
V5.1 HDTF 1개 + VoxCeleb2 1개 cache
        ↓
same-frame / cross-articulation QA
        ↓
ownership overlap 및 nose/exterior gate 확인
```

이 pilot이 승인된 후에만 전체 데이터 cache와 V5 renderer 구현을
진행한다.
