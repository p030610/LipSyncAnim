param(
    [string]$OutDir = "0325\runs\pose_aware_roi_generator_v4_semantic_raw",
    [int]$Epochs = 24,
    [int]$BatchSize = 8
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PWD\0325\src"

python -m pose_aware_roi_generator.train_v4 `
  --roi-root "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\Image" `
  --geometry-root "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\frontalized_facial81_with_only_trainsets" `
  --pose-root "C:\LipSyncAnim_EC2_Restore\data\lipsync\processed\pose" `
  --split-path "0325\runs\roi_train_a3_arch_plus_independent_teeth_scalar\roi_av_clip_split_v1.json" `
  --out-dir $OutDir `
  --v3-init-checkpoint "0325\runs\pose_aware_roi_generator_v31_skin_preserving\checkpoint_best.pth" `
  --image-size 192 `
  --base-channels 64 `
  --detail-channels 64 `
  --detail-blocks 6 `
  --alpha-channels 48 `
  --alpha-blocks 4 `
  --batch-size $BatchSize `
  --num-workers 4 `
  --epochs $Epochs `
  --lr 0.00002 `
  --alpha-lr 0.0001 `
  --save-every 1 `
  --amp `
  --amp-dtype fp16 `
  --channels-last
