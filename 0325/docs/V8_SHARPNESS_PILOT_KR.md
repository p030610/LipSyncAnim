# V8 ROI Sharpness Pilot

## 목적

현재 mixed HDTF/VoxCeleb2 V8의 pixel-regression blur를 줄이되 geometry/audio
controllability를 유지한다. 기존 epoch 24 generator를 warm-start하고 새 mouth
PatchGAN만 무작위 초기화한다.

## 변경된 supervision

```text
모든 HDTF frame
  -> RGB reconstruction + edge/Laplacian/high-frequency/perceptual + mouth GAN

모든 VoxCeleb2 frame
  -> audio ranking + geometry cycle + lip-mask supervision

고품질 VoxCeleb2 frame
  -> 위 supervision + full RGB detail supervision + mouth GAN

저품질 VoxCeleb2 frame
  -> native resolution에 따른 0.25~1.0 RGB loss weight
  -> edge/Laplacian/high-frequency/perceptual/GAN 제외
```

Vox 품질 점수는 ROI 생성 전 확대 배율, native lip width, native lip height의
최솟값으로 계산한다. HQ는 확대 배율 2.0 이하, native lip width 48px 이상,
native lip height 24px 이상을 모두 만족하는 frame이다.

## Mouth PatchGAN

- 입력: generated/GT RGB + geometry lip mask + inner-mouth mask
- 범위: mouth hole 주변을 1.5배 확장한 96 x 96 crop
- loss: hinge adversarial 0.005 + feature matching 0.1
- warm-up: pilot epoch 1~2는 reconstruction만, epoch 3부터 GAN 활성화
- motion freeze: geometry/audio/motion/spatial encoder를 고정하고 texture 경로를 조정

## 공정한 baseline 평가

실행 중인 기존 학습이 종료된 뒤 다음 두 명령을 각각 실행한다.

```powershell
.\0325\scripts\evaluate_v8_mixed_domains.ps1 `
  -Checkpoint "0325\runs\pose_aware_roi_generator_v8_hdtf_frontal2d_v2\checkpoint_best.pth" `
  -OutDir "0325\runs\eval_v8_hdtf_only_on_mixed"

.\0325\scripts\evaluate_v8_mixed_domains.ps1 `
  -Checkpoint "0325\runs\pose_aware_roi_generator_v8_hdtf_voxceleb2_pilot3\checkpoint_epoch_024.pth" `
  -OutDir "0325\runs\eval_v8_mixed_epoch024_on_mixed"
```

각 `evaluation.json`에는 다음 지표가 저장된다.

- `psnr_hdtf`, `mouth_psnr_hdtf`
- `psnr_voxceleb2`, `mouth_psnr_voxceleb2`
- `psnr_voxceleb2_hq`, `mouth_psnr_voxceleb2_hq`
- `psnr_voxceleb2_lq`, `mouth_psnr_voxceleb2_lq`

## 5 Epoch 파일럿

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
.\0325\scripts\train_roi_generator_v8_sharpness_pilot.ps1
```

출력 경로:

```text
0325/runs/pose_aware_roi_generator_v8_hdtf_voxceleb2_sharpness_pilot
```

평가 시 PSNR 하나로 결론 내리지 않는다. epoch별 raw ROI preview와 domain PSNR,
mouth PSNR, `adv`, `feature_matching`, `d_loss`, `hq_fraction`을 함께 비교한다.
