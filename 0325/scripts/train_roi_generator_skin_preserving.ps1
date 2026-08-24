$ErrorActionPreference = 'Stop'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$processed = 'C:\LipSyncAnim_EC2_Restore\data\lipsync\processed'
$env:PYTHONPATH = Join-Path $repo '0325\src'

Set-Location $repo

python -m pose_aware_roi_generator.train_v3 `
  --roi-root "$processed\Image" `
  --geometry-root "$processed\frontalized_facial81_with_only_trainsets" `
  --pose-root "$processed\pose" `
  --split-path "0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json" `
  --out-dir "0325\runs\pose_aware_roi_generator_v31_skin_preserving" `
  --v3-init-checkpoint "0325\runs\pose_aware_roi_generator_v22_gan_texture\checkpoint_best.pth" `
  --image-size 192 `
  --base-channels 64 `
  --detail-channels 64 `
  --detail-blocks 6 `
  --residual-scale 0.42 `
  --texture-scale 0.16 `
  --disc-channels 48 `
  --batch-size 8 `
  --num-workers 4 `
  --prefetch-factor 4 `
  --epochs 15 `
  --lr 0.00002 `
  --detail-lr-multiplier 1.0 `
  --disc-lr 0.00002 `
  --weight-decay 0.01 `
  --lambda-recon 0.35 `
  --lambda-coarse 0.15 `
  --lambda-edge 0.40 `
  --lambda-laplacian 1.0 `
  --lambda-high-frequency 1.0 `
  --lambda-perceptual 0.03 `
  --lambda-adv 0.005 `
  --lambda-feature-matching 0.05 `
  --lambda-skin 2.0 `
  --lambda-chroma-spill 4.0 `
  --lambda-detail-outside 0.75 `
  --lip-support-dilate 5 `
  --use-target-lip-mask `
  --gan-warmup-epochs 0 `
  --laplacian-levels 3 `
  --laplacian-high-weight 2.0 `
  --mouth-weight 3.0 `
  --teeth-weight 3.0 `
  --no-freeze-coarse `
  --best-metric visual_score `
  --best-mode max `
  --amp `
  --amp-dtype fp16 `
  --channels-last `
  --matmul-precision high `
  --save-every 1
