# V8 Base80 Scratch Training

## 목적

기존 V8 mixed 모델의 `base_channels=48`, 11.80M parameter 용량이 raw ROI
reconstruction의 병목인지 검증한다. 후단 detail residual은 사용하지 않고 V8 base
generator 전체를 random initialization부터 다시 학습한다.

## 모델 설정

| 항목 | 기존 V8 | Base80 scratch |
|---|---:|---:|
| Base channels | 48 | 80 |
| Parameters | 11,795,656 | 28,779,816 |
| Input/output | 192 x 192 | 192 x 192 |
| References | 5 | 5 |
| Batch size | 12 | 8 |
| Gradient accumulation | 2 | 3 |
| Effective batch | 24 | 24 |

학습되는 모듈은 source/reference/spatial encoder, geometry/audio conditioning,
deformation, FiLM, decoder 전체다. wav2vec feature와 frozen RGB-to-geometry probe는
데이터 및 supervision으로 재사용하지만 기존 V8 visual checkpoint는 읽지 않는다.

## 기본 학습 정책

- HDTF 65%, VoxCeleb2 35%
- VoxCeleb2 RGB quality weighting 활성화
- learning rate `5e-5`
- audio ranking: epoch 1-2 warm-up, epoch 3-5 ramp
- wrong-audio forward: batch당 최대 4 sample
- geometry cycle: epoch 1-2 warm-up, epoch 3-5 ramp
- mouth GAN: 기본 비활성화
- AMP FP16 및 channels-last 활성화
- epoch당 train 60,000 frame, validation 6,000 frame
- 총 30 epoch

GAN을 기본 비활성화한 이유는 모델 capacity 효과와 adversarial sharpness 효과를
분리하기 위해서다. Reconstruction baseline을 먼저 얻은 뒤 별도 실험으로 추가한다.

## Foreground 실행

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_roi_generator_v8_base80_scratch.ps1
```

중단된 epoch에서 최종 epoch 30까지 이어서 실행:

```powershell
.\0325\scripts\train_roi_generator_v8_base80_scratch.ps1 `
  -Epochs 30 `
  -ResumeCheckpoint "0325\runs\pose_aware_roi_generator_v8_base80_scratch\checkpoint_last.pth"
```

`-Epochs`는 추가 횟수가 아니라 최종 epoch 번호다. Resume할 때 최초 실행과 동일하게
`-MouthGan` 사용 여부를 유지해야 한다.

## 12GB 검증

RTX 4070 12GB에서 다음 smoke configuration이 실제 forward/backward와 validation,
checkpoint 저장까지 완료됐다.

```text
base_channels=80
parameters=28,779,816
batch_size=8
reference_count=5
image_size=192
AMP FP16
peak allocated=10.48 GB
peak reserved=10.67 GB
```

각 epoch 로그와 `history.json`에는 다음 메모리 계측값이 저장된다.

- `cuda_peak_allocated_gb`
- `cuda_peak_reserved_gb`

Batch 8은 RTX 4070 12GB에서 통과했지만 Windows desktop이나 브라우저가 VRAM을
많이 점유하면 여유가 작을 수 있다. 이 경우 architecture를 줄이기 전에 다음처럼
실행해 effective batch 24를 유지한다.

```powershell
.\0325\scripts\train_roi_generator_v8_base80_scratch.ps1 `
  -BatchSize 6 `
  -GradientAccumulationSteps 4
```

기존 전체-batch audio ranking은 batch 12에서 전용 VRAM 11.42GB와 shared GPU
memory 5.05GB를 사용해 WDDM paging을 일으켰다. Base80 launcher는 wrong-audio
forward만 최대 4개 sample로 제한해 이 문제를 방지한다. Correct-audio reconstruction
forward와 effective batch는 줄어들지 않는다.

## Capacity 판정

기존 48-channel mixed baseline의 validation PSNR은 약 `22.33 dB`다. 다음 항목을
동시에 비교한다.

- Full PSNR 및 mouth ROI PSNR
- HDTF와 VoxCeleb2 domain별 PSNR
- audio effect와 audio ranking
- geometry cycle accuracy
- cross-audio lip-motion controllability
- raw ROI의 입술 경계, 치아 및 혀 세부 묘사

Base80이 충분히 학습된 뒤에도 baseline을 거의 넘지 못하면 모델 parameter보다
JPEG target, loss 구성 또는 reference feature fusion이 주된 병목이다.
