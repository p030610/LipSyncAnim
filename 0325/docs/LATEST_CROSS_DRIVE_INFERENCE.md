# Latest HDTF Cross-Driving Inference

This interface runs the current trained pipeline:

```text
driver wav2vec layer-6
  -> audio-to-frontalized geometry81
  -> articulatory anchor correction
  -> source pose-aware projection63
  -> V8 base80 ROI generator with five source references
  -> conditional GFPGAN V2
  -> geometry-anchored AlignNet
  -> dilated-square soft composite
```

The final smoothing support is **not** the previous union/difference mask with
the nose removed. It is a square enclosing the generated alpha extent in the
192x192 AlignNet crop, dilated by 8 pixels by default, with a 5-pixel Gaussian
boundary feather. The older learned anatomical mask remains available in the
Python entry point for ablation. Its square coordinates use an EMA of 0.85 by
default to suppress frame-to-frame mask breathing.

## One Pair

Run from the repository root:

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim

.\0325\scripts\run_latest_hdtf_cross_drive.ps1 `
  -SourceClip "DanKildee1_0" `
  -DriverClip "JohnThune_0" `
  -OutDir "0325\runs\my_cross_drive" `
  -Frames 250 `
  -SquareDilation 8 `
  -SquareFeather 5 `
  -SquareTemporalEma 0.85
```

When `SourceStart` and `DriverStart` are omitted, the pipeline automatically
selects a stable source window and a dynamically articulated driver window.
Specify exact windows when needed:

```powershell
.\0325\scripts\run_latest_hdtf_cross_drive.ps1 `
  -SourceClip "DanKildee1_0" `
  -DriverClip "JohnThune_0" `
  -OutDir "0325\runs\my_cross_drive_fixed_window" `
  -Frames 500 `
  -SourceStart 1000 `
  -DriverStart 500
```

The requested comparison is written to:

```text
<OutDir>\outputs\cross_audio_gt_source_result_3view_h264.mp4
```

Its columns are:

```text
driver GT / audio | untouched source | generated result
```

The video is H.264/YUV420p with AAC driver audio.

## Five-Pair Batch

```powershell
.\0325\scripts\run_latest_hdtf_cross_drive_5samples.ps1 `
  -Frames 250 `
  -OutRoot "0325\runs\hdtf_latest_square_crossdrive_5samples" `
  -SquareDilation 8 `
  -SquareFeather 5
```

## Direct Python Interface

Use this when overriding checkpoints or lower-level options:

```powershell
$env:PYTHONPATH = "$PWD\0325\src"

python 0325\scripts\run_hdtf_cross_audio_full_pipeline.py `
  --source-clip DanKildee1_0 `
  --driver-clip JohnThune_0 `
  --out-dir 0325\runs\my_cross_drive `
  --duration-frames 250 `
  --roi-checkpoint 0325\runs\pose_aware_roi_generator_v8_base80_scratch\checkpoint_best.pth `
  --audio-geometry-checkpoint 0325\runs\hdtf_audio_geometry_frontal2d_v2\checkpoint_best.pth `
  --conditional-gfpgan-checkpoint 0325\runs\conditional_gfpgan_v2_fast_stage_b_sync\checkpoint_best.pth `
  --alignnet-checkpoint 0325\runs\perioral_alignnet_v1\checkpoint_best.pth `
  --articulatory-anchor-checkpoint 0325\runs\articulatory_anchor_v1\checkpoint_best.pth `
  --alignnet-composite-mask dilated-square `
  --square-mask-dilation 8 `
  --square-mask-feather 5 `
  --square-mask-temporal-ema 0.85
```

Use `--alignnet-composite-mask learned` only to reproduce the previous
AlignNet learned-alpha behavior.
