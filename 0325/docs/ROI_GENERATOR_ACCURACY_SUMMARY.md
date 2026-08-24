# ROI Generator Accuracy/Quality Summary

## 목적

이 문서는 `A3_arch + independent teeth scalar` stage1 결과를 입력으로 사용하는 pose-aware ROI generator 실험을 정리한다. 현재 결론은 ROI accuracy는 V1/V22까지 충분히 확인했으며, 더 이상의 sharpness 개선은 현재 GT ROI 해상도/정보량 한계 때문에 supervised renderer만으로는 제한적이라는 것이다.

## 현재 파이프라인

```text
audio
  -> A3_arch geometry regressor
  -> independent teeth scalar regressor
  -> geometry81 sequence
  -> pose-aware ROI generator
  -> RGB mouth ROI video
```

ROI generator 입력은 다음 세 가지다.

- `reference ROI image`: speaker identity, lip/teeth appearance source
- `geometry81`: 40개 mouth vertex `x/y` + teeth scalar
- `pose6`: `[sin yaw, cos yaw, sin pitch, cos pitch, sin roll, cos roll]`

## 구현된 버전

| Version | 성격 | 주요 설계 |
|---|---|---|
| V1 | coarse pose-aware renderer | `reference ROI + geometry81 + pose6 -> RGB ROI` 직접 회귀 |
| V2/V21 | detail-only enhancer | V1 coarse를 freeze하고 residual/detail enhancer만 학습 |
| V22 | texture/GAN enhancer | V1 freeze + stronger detail blocks + Laplacian/high-frequency/perceptual/PatchGAN 계열 loss |

V2/V22는 넓은 의미에서 restoration/detail module이 맞다. 다만 현재 GT ROI 자체가 low-resolution crop을 192로 키운 target이므로, 이 모듈들은 “선명한 HR mouth를 복원하는 강한 SR/restoration model”이라기보다 “현재 ROI-domain target을 더 그럴듯하게 맞추는 residual enhancer”에 가깝다.

## 학습 데이터와 한계

현재 ROI GT는 다음 경로를 사용한다.

```text
/home/ubuntu/data/lipsync/processed/Image/{subject}_roi/{video_id}_f{frame}.jpg
```

P8_57 기준 native ROI 크기는 대체로 192보다 작다.

| 항목 | 값 |
|---|---:|
| 측정 frame 수 | 264 |
| native ROI width | min 83, median 118, max 131 |
| native ROI height | min 23, median 57, max 96 |
| 192px보다 작은 frame 비율 | 100% |

즉 192x192 학습 target은 대부분 작은 crop을 upsample한 이미지다. 예를 들어 `P8_57_f133`은 native `126x71`이고, 이를 192로 키우면 고주파가 크게 줄어든다.

| Source | Size | Laplacian variance |
|---|---:|---:|
| GT ROI `P8_57_f133` native | 126x71 | 24.76 |
| GT ROI `P8_57_f133` 192 Lanczos upscale | 192x192 | 3.65 |
| V1 custom first frame | 192x192 | 2.44 |
| V22 custom first frame | 192x192 | 2.43 |

따라서 현재 흐림은 단순히 V22가 약한 문제가 아니라, target 자체가 이미 blur/low-frequency 중심이라는 문제가 크다.

## P8_57 GT Compare 결과

동일한 P8_57 GT ROI frame set 253개 기준이다.

| Model | MSE ↓ | MAE ↓ | PSNR ↑ | Gradient ratio ↑ | LPIPS Alex ↓ |
|---|---:|---:|---:|---:|---:|
| V1 coarse renderer | 0.007725 | 0.067520 | 21.121 | 0.798 | 0.203000 |
| V22 texture/GAN | 0.009113 | 0.072687 | 20.403 | 0.802 | 0.185428 |

해석은 다음과 같다.

- V1은 MSE/MAE/PSNR 기준으로 더 좋다.
- V22는 LPIPS-Alex가 약 8.66% 낮아 perceptual distance는 개선된다.
- V22는 gradient ratio도 미세하게 높지만, 사람이 보기에 충분히 선명해질 정도는 아니다.
- V22는 pixel-level fidelity를 일부 희생하고 perceptual/texture 방향으로 이동한 버전이다.

## Custom Audio 결과

`baseline_audio.m4a`를 P8_57 reference/pose 조건으로 inference했다.

주요 산출물은 다음과 같다.

- V1 custom ROI: `/home/ubuntu/LipSyncAnim/0325/runs/custom_inference/baseline_audio_p8_57_ref_pose_a3_teeth/roi_generation/pred_roi_with_audio.mp4`
- V22 custom ROI: `/home/ubuntu/LipSyncAnim/0325/runs/custom_inference/baseline_audio_p8_57_ref_pose_a3_teeth_v22/roi_generation/pred_roi_with_audio.mp4`
- GT reference / V1 / V22 side-by-side: `/home/ubuntu/LipSyncAnim/0325/runs/custom_inference/baseline_audio_p8_57_ref_pose_a3_teeth_v22/compare/P8_57_custom_audio_gt_vs_v1_only_vs_v22_with_audio.mp4`
- V22 post-sharpen preview: `/home/ubuntu/LipSyncAnim/0325/runs/custom_inference/baseline_audio_p8_57_ref_pose_a3_teeth_v22/postprocess/P8_57_custom_audio_v22_original_vs_unsharp_with_audio.mp4`

주의할 점은 custom audio에는 실제 GT mouth motion이 없다는 것이다. Side-by-side의 GT column은 custom utterance GT가 아니라, 원본 P8_57 GT ROI sequence를 같은 길이로 resample한 visual reference다.

## 결론

현재 보유한 GT ROI가 가장 높은 해상도라면, supervised ROI generator만으로 GT보다 선명한 디테일을 학습하기는 어렵다. 모델이 학습할 수 있는 정답 자체가 작은 ROI crop을 192로 키운 이미지이기 때문이다.

따라서 현재 단계의 결론은 다음과 같다.

- ROI reconstruction accuracy는 V1이 가장 안전하다.
- Perceptual metric/LPIPS 관점에서는 V22가 일부 개선된다.
- 시각적 sharpness는 V22에서도 충분하지 않다.
- 추가 개선은 renderer loss만 조정하는 문제가 아니라, restoration prior 또는 reference texture copy 문제에 가깝다.

## 앞으로의 선택지

| 방향 | 장점 | 리스크 |
|---|---|---|
| V1 raw renderer 사용 | MSE/PSNR 안정적, 논문 metric에 안전 | 영상이 흐릿함 |
| V22 renderer 사용 | LPIPS/perceptual 방향 개선 | PSNR/MSE 하락, 여전히 흐림 |
| 후처리 sharpening 사용 | 데모에서 즉시 선명도 상승 | artifact 가능, metric 악화 가능 |
| pretrained restoration/SR 사용 | 가장 강한 시각 개선 가능 | 치아/입 모양 hallucination 위험 |
| reference texture copy/warp 추가 | identity/teeth appearance 보존 가능 | geometry 변화가 클 때 artifact 가능 |

논문용으로는 raw renderer metric과 enhanced demo를 분리하는 것이 안전하다. 즉 reconstruction metric은 V1/V22 raw output으로 보고, visual demo는 post-sharpen 또는 restoration output을 별도 표기한다.

## 재현 경로

V22 학습 설정:

```text
/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v22_gan_texture/config.json
```

V22 checkpoint:

```text
/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v22_gan_texture/checkpoint_best.pth
```

LPIPS 비교 문서:

```text
/home/ubuntu/LipSyncAnim/0325/runs/pose_aware_roi_generator_v22_infer/lpips_v1_vs_v22/P8_57_lpips_comparison.md
```

ROI sharpness diagnostic:

```text
/home/ubuntu/LipSyncAnim/0325/runs/roi_sharpness_diagnostic/P8_57/README.md
/home/ubuntu/LipSyncAnim/0325/runs/source_crop_vs_processed_roi_sharpness/P8_57/README.md
```
