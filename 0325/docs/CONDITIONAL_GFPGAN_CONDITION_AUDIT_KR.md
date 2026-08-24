# Conditional GFPGAN Condition Audit

## 결론

현재 평가 대상은 정식 pilot checkpoint가 아니라 1개 sample로 한 번 backward한 smoke checkpoint다. 16개 HDTF identity-disjoint validation sample에서 평가한 결과, 현재 enhanced RGB는 geometry, teeth scalar, wav2vec viseme condition을 의미 있게 따르지 않는다.

| Condition | Intervention | 관측 결과 | 판정 |
|---|---:|---:|---|
| Audio | correct vs shuffled candidate L1 | 0.0001655 | 변화는 있으나 정답 방향 아님 |
| Audio | shuffled MSE - correct MSE | -0.000000030 | 실패 |
| Geometry | requested opening delta | 0.12445 | 기준 |
| Geometry | observed probe opening delta | 0.000330 | 실패 |
| Geometry | response ratio | 0.00265, 0.265% | 실패 |
| Geometry | correct direction | 62.5% | 실패 |
| Teeth | requested score delta | 1.0 | 기준 |
| Teeth | observed probe score delta | 0.00000169 | 실패 |
| Teeth | correct direction | 56.25% | 실패 |

입력 condition에 대한 candidate RGB gradient도 매우 작다.

```text
geometry80 gradient L2 = 1.48e-8
teeth gradient abs     = 1.58e-9
audio gradient L2      = 1.93e-8
```

Geometry intervention에서 final RGB 차이가 `0.000665`로 candidate 차이 `0.000057`보다 크게 보이는 이유는 실제 mouth content가 바뀐 것이 아니라 geometry에 따라 support/alpha 위치가 움직였기 때문이다. Alpha delta는 `0.0261`이다.

## 직접 원인

### 1. 학습량

Smoke checkpoint는 한 sample, 한 optimizer step만 수행했다. Zero-initialized spatial adapter와 FiLM에서는 첫 step에 outer projection만 gradient를 받고 upstream condition encoder는 gradient를 받지 않는다.

동일 seed의 초기 모델과 비교한 실제 parameter 변화:

```text
spatial adapters delta L2 = 0.02018
global FiLM delta L2      = 0.07980
audio encoder delta L2    = 0
geometry/audio MLP delta  = 0
residual head delta L2    = 0.00294
alpha head delta L2       = 0.00170
```

### 2. Copy shortcut

V8 raw ROI는 이미 correct geometry, teeth, audio로 생성돼 있다. Enhancer는 learned alpha를 낮게 유지하고 raw RGB를 그대로 통과시키면 reconstruction, geometry cycle, teeth loss를 상당 부분 만족한다. 따라서 외부 condition을 읽을 필요가 없다.

### 3. GFPGAN prior identity mismatch

Vanilla GFPGAN prior RGB는 같은 얼굴의 입 디테일만 복원하는 것이 아니라 얼굴 identity와 표정까지 재해석한다. 현재 candidate가 `GFPGAN prior + residual`이므로 optimizer는 prior를 사용하는 대신 alpha를 닫는 방향으로 유도된다.

### 4. 조건 경로가 residual head에 간접적

Geometry/audio는 zero adapter와 SFT를 거쳐야만 최종 residual head에 도달한다. Teeth 1D는 81D geometry와 256D audio 안에서 희석된다. Audio도 full-face global FiLM이므로 작은 mouth interior 디테일에 대한 직접 경로가 약하다.

## V2 해결 구조

```text
raw face/ROI
  + frozen GFPGAN feature prior
  + projected geometry raster pyramid
  + explicit teeth map/embedding
  + wav2vec temporal tokens
             ↓
mouth-local detail decoder
             ↓
detail residual ΔRGB
boundary residual ΔLab/RGB

final = raw
      + fixed opaque mouth core * ΔRGB
      + learned boundary ring * ΔRGB_boundary
```

### 필수 변경

1. Candidate 기준을 `GFPGAN prior RGB`에서 `raw RGB + predicted residual`로 변경한다. GFPGAN은 RGB를 직접 덮는 모델이 아니라 frozen feature prior로만 사용한다.
2. Generated lip/mouth core는 learned alpha로 끌 수 없게 고정한다. `alpha_core=1`이고 학습 alpha는 바깥 2~5px boundary ring에서만 사용한다.
3. Geometry raster, teeth embedding, audio map을 최종 detail decoder 입력에 직접 concatenate한다.
4. Condition adapter의 마지막 layer는 정확한 zero가 아니라 `std=1e-4`의 작은 초기값을 사용해 첫 step부터 upstream gradient가 흐르게 한다.
5. Teeth는 별도 branch와 teeth-region loss를 사용한다. Geometry81 마지막 scalar에만 의존하지 않는다.

## 조건 사용을 강제하는 학습

### Mouth-core corruption

학습 입력 raw ROI의 mouth core에 blur, downsample, JPEG, partial erase를 적용한다. 피부와 경계는 유지하되 입 내부 texture는 condition 없이는 복원하기 어렵게 만든다.

### Counterfactual ranking

동일 raw input에 correct condition과 shuffled condition을 각각 입력한다.

```text
L_rank_geometry = margin + error(correct geometry) - error(shuffled geometry)
L_rank_teeth    = margin + error(correct teeth)    - error(flipped teeth)
L_rank_audio    = margin + error(correct audio)    - error(shuffled audio)
```

Geometry ranking에서는 measurement mask를 correct geometry 기준으로 고정해 mask 이동으로 점수를 속이지 못하게 한다.

### Audio 역할 및 16-frame supervision

Audio가 geometry를 다시 바꾸게 하지 않는다. Audio condition은 inner-mouth feature와 temporal detail에만 주입한다. 현재 V2는 frozen LatentSync Stable SyncNet의 16-frame loss를 사용한다. Correct mel과 shifted mel을 비교할 뿐 아니라, 동일 raw/geometry에서 wav2vec input만 4 frame 이동한 별도 출력도 만들어 correct-audio output보다 SyncNet 점수가 낮도록 ranking한다. 따라서 geometry만으로 sync를 만족하고 audio input을 무시하는 우회도 loss가 남는다.

### 보조 감독

- frozen geometry probe cycle loss
- teeth visibility BCE 또는 teeth segmentation loss
- 16-frame Stable SyncNet/AV contrastive loss
- adjacent-frame mouth-detail temporal loss
- fixed-core reconstruction 및 high-frequency loss

## 학습 전 통과 기준

작은 identity overfit 이후 다음 causal audit를 먼저 통과해야 한다.

```text
opening response ratio             >= 0.10
opening correct-direction fraction >= 0.75
teeth 0->1 probe response          >= 0.05
teeth correct-direction fraction   >= 0.75
correct audio GT advantage         > 0
audio candidate delta              >= 1e-4
outside-face change                < 1e-4
```

Best checkpoint를 PSNR 하나로 선택하지 않고 PSNR, geometry response, teeth response, audio advantage를 결합한 validation score로 선택해야 한다.

## 산출물

- 정량 JSON: `0325/runs/conditional_gfpgan_condition_audit_smoke/condition_audit.json`
- 개입 sheet: `0325/runs/conditional_gfpgan_condition_audit_smoke/condition_intervention_sheet.jpg`
- 진단기: `0325/src/conditional_gfpgan/audit_conditions.py`
