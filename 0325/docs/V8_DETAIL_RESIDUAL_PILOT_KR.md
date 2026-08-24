# V8 Lip Detail Residual

## 목적

Mixed V8 epoch 24의 입 모양, audio/geometry controllability, 저주파 얼굴 구조는
고정하고 입 내부와 입술 경계의 세부 질감만 보정한다.

```text
frozen mixed V8 epoch 24
  -> base RGB, synthesis RGB, masked source
  -> geometry lip mask, inner-mouth mask
  -> detail residual head (78,916 parameters)
  -> lip-confined high-frequency residual
  -> base RGB + residual
```

Base V8의 모든 parameter는 frozen이다. Detail head의 마지막 convolution은 0으로
초기화되므로 학습 전 출력은 base epoch 24와 정확히 같다. Residual은 support mask
밖에서 정확히 0이다.

## V1 결과와 한계

V1은 target RGB와 generated RGB의 high-pass patch를 PatchGAN으로 구분했다.

- Full PSNR: `22.32991 -> 22.32944 dB`
- Mouth PSNR: `22.88806 -> 22.88413 dB`
- HF ratio: `0.49245 -> 0.51309`
- 정답 correction과 residual의 Pearson correlation: `0.10505`
- HF L1: `0.0065435 -> 0.0065913` (악화)

즉 고주파 에너지는 늘었지만 정답 디테일을 복원하지 못했다. JPEG block과 일반적인
미세 질감을 추가해 discriminator를 통과하는 shortcut이 관찰됐다. 따라서 V1 best
checkpoint는 실제 inference 기본값으로 사용하지 않는다.

## V2 구조

V2는 생성해야 할 correction 자체를 paired target으로 사용한다.

```text
ideal correction = HP(target RGB) - HP(frozen base RGB)
predicted correction = detail residual head output

L1(predicted correction, ideal correction)
+ cosine direction loss
+ pixel/high-pass/gradient fidelity loss
+ low-frequency preservation
+ residual energy regularization
```

PatchGAN도 RGB high-pass가 아니라 다음 paired correction을 판별한다.

```text
real: HP(target) - HP(base)
fake: predicted residual
condition: lip mask + inner-mouth mask
```

GAN은 epoch 1-3 동안 꺼져 있고 epoch 4부터 켜진다. 먼저 correction 방향을 학습한
뒤 adversarial detail을 추가하기 위한 순서다.

## V2 Support Mask

V1의 dilated outer-lip support는 ROI의 약 33.8%를 차지해 피부와 압축 잡음까지
수정했다. V2는 다음 합집합만 사용한다.

```text
inner-mouth mask
UNION
2 px lip boundary band
  -> 3 px dilation
  -> 7 px soft feather
```

실제 mixed-data smoke validation에서 support 평균은 `17.37%`였다. V1 대비 거의
절반이며, 입 내부와 입술 경계 밖의 원본 얼굴은 그대로 유지한다.

## 실행

Foreground full training:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_v8_detail_residual_v2.ps1
```

기본 설정은 8 epoch, batch 8, gradient accumulation 2, epoch당 60,000 train frame,
6,000 validation frame이다.

중단된 checkpoint에서 이어서 epoch 12까지 실행:

```powershell
.\0325\scripts\train_v8_detail_residual_v2.ps1 `
  -Epochs 12 `
  -ResumeCheckpoint "0325\runs\pose_aware_roi_generator_v8_detail_residual_v2\checkpoint_last.pth"
```

`-Epochs`는 추가 epoch 수가 아니라 최종 epoch 번호다.

## 검증 기준

V2 checkpoint는 단순 HF energy가 아니라 `detail_score`가 가장 높은 epoch를
`checkpoint_best.pth`로 저장한다. 다음 항목을 함께 확인한다.

- `correction_l1 < base_correction_l1`
- `residual_correlation`이 지속적으로 상승
- `psnr >= base_psnr`, 또는 하락이 사실상 0에 가까움
- `mouth_psnr >= base_mouth_psnr`
- residual preview가 입 구조를 따르며 grid/JPEG 패턴을 만들지 않음
- epoch 4 이후 `gan_active=1`, `adv`와 `d_loss`가 유한값

4-frame smoke 결과는 correction L1 `0.0094576 -> 0.0094488`, correlation
`0 -> 0.0308`, PSNR `+0.00031 dB`였다. 이는 품질 결론을 내릴 표본은 아니지만,
zero-initialized head의 실제 optimizer update와 전체 GAN 경로가 정상임을 확인한다.

## Inference

기존 V8 inference 명령에 다음 인자를 추가한다.

```powershell
--detail-checkpoint "0325\runs\pose_aware_roi_generator_v8_detail_residual_v2\checkpoint_best.pth"
```

V1 checkpoint에는 support 설정이 없으므로 loader가 기존 `outer_lip` 동작을
자동 적용한다. V2 checkpoint는 저장된 `inner_lip_edge` 설정을 자동 복원한다.
