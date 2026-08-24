# LipSyncAnim Inference Script Inventory

기준 경로:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim
```

이 문서는 현재 repository 안에 흩어져 있는 inference/전처리/후처리 실행 스크립트 위치를 정리한다. 삭제나 이동 전 기준표로 쓰기 위한 문서다.

## 1. 현재 full pipeline 필수 진입점

현재 문서화한 full pipeline은 `0325` subtree 안의 다음 파일들로 구성된다.

### 1.1 Audio feature extraction

```text
0325/scripts/wav2npy_layer6.py
```

역할:

```text
16 kHz mono wav
  -> facebook/wav2vec2-base hidden_state layer 6
  -> *_c.npy
```

현재 full pipeline에서 사용한다. root의 `scripts/wav2npy.py`, `scripts/wav2npy_large.py`, `scripts/wav2npy_layer12.py`와 역할이 겹치지만, 현재 기준은 layer6이다.

### 1.2 Static portrait / tight ROI preprocessing

```text
0325/scripts/prepare_static_liprect_face_root.py
```

역할:

```text
source face crop
  -> MediaPipe lip landmark detection
  -> lip min/max bbox + margin
  -> tight rectangular mouth hole
  -> masked_landmark_out/{video_id}/original, masked
  -> reference ROI crop
```

정지 portrait inference와 Tracer demo에서 사용한다.

### 1.3 Canonical mouth landmark prediction

```text
0325/src/stage1_0319/infer.py
```

실행 형태:

```powershell
$env:PYTHONPATH = $PWD\0325\src
python -m stage1_0319.infer ...
```

역할:

```text
wav2vec layer6 feature
  -> canonical aligned 40x2 mouth coords
  -> pred_coords.npy
```

주의:

```text
GT landmark를 주입하는 스크립트가 아니라 audio에서 canonical mouth geometry를 예측한다.
```

### 1.4 Independent teeth scalar prediction

```text
0325/src/stage1_0319/infer_teeth_scalar.py
```

실행 형태:

```powershell
$env:PYTHONPATH = $PWD\0325\src
python -m stage1_0319.infer_teeth_scalar ...
```

역할:

```text
wav2vec layer6 feature
  -> independent teeth scalar sequence
  -> pred_teeth_scalar.npy
```

### 1.5 Geometry81 assembly

```text
0325/src/stage1_0319/combine_geometry_teeth_scalar.py
```

역할:

```text
pred_coords.npy [T, 40, 2] or [T, 80]
+ pred_teeth_scalar.npy [T]
  -> geometry81.npy [T_video, 81]
```

`--wav-path + --fps` 또는 `--target-frames`로 video frame count에 맞춘다.

### 1.6 Pose-aware ROI renderer

현재 사용:

```text
0325/src/pose_aware_roi_generator/infer_v3.py
```

실행 형태:

```powershell
$env:PYTHONPATH = $PWD\0325\src
python -m pose_aware_roi_generator.infer_v3 ...
```

역할:

```text
reference ROI
+ geometry81
+ pose6
  -> pred_roi_rgb.npy
  -> pred_roi_silent.mp4
```

같은 폴더의 이전 버전:

```text
0325/src/pose_aware_roi_generator/infer.py
0325/src/pose_aware_roi_generator/infer_v2.py
```

`infer_v3.py`가 현재 full pipeline 기준이다. `infer.py`, `infer_v2.py`는 legacy/ablation 후보로 봐도 된다.

### 1.7 Face-level residual blender

```text
0325/src/face_ai_blender/infer.py
```

실행 형태:

```powershell
$env:PYTHONPATH = $PWD\0325\src
python -m face_ai_blender.infer ...
```

역할:

```text
original face crop
+ masked face crop
+ generated ROI npy
  -> face_ai_blend_silent.mp4
```

### 1.8 GFPGAN ROI postprocess

CLI wrapper:

```text
0325/scripts/apply_gfpgan_roi_restoration.py
```

실제 구현:

```text
0325/src/lipsync_postprocess/apply_roi_restoration.py
0325/src/lipsync_postprocess/blending.py
0325/src/lipsync_postprocess/masks.py
0325/src/lipsync_postprocess/restoration.py
0325/src/lipsync_postprocess/torchvision_compat.py
```

역할:

```text
raw face_ai_blender video
+ original/background face video
+ tight rectangular ROI mask from masked_landmark_out
+ GFPGAN restored frame
  -> restored-on-original-background output
```

## 2. 현재 full pipeline에는 필요 없지만 아직 보존 가치가 있는 진입점

### 2.1 Legacy ROI generator wrapper

```text
0325/scripts/ec2/run_roi_generator_from_geometry.py
```

역할:

```text
geometry81.npy
  -> legacy multimodal_embedding ROI generator
```

현재 `pose_aware_roi_generator/infer_v3.py`가 기준이므로, 이 파일은 legacy 호환/비교용이다.

### 2.2 Exact face blending / diagnostics

```text
0325/scripts/blend_roi_to_exact_face.py
0325/scripts/diagnose_roi_sharpness.py
0325/scripts/compare_source_crop_vs_processed_roi_sharpness.py
```

역할:

```text
ROI paste/blending 실험, sharpness 진단, source crop 비교
```

논문 실험 재현에는 유용할 수 있지만, end-to-end inference CLI에서는 분리하는 편이 좋다.

### 2.3 Stage1 debug/render/eval scripts

```text
0325/src/stage1_0319/evaluate_a3_arch_plus_teeth_scalar.py
0325/src/stage1_0319/evaluate_ablation_teeth.py
0325/src/stage1_0319/export_a3_arch_plus_teeth_geometry_root.py
0325/src/stage1_0319/render_*.py
0325/src/stage1_0319/inspect_batch.py
```

역할:

```text
evaluation, visualization, train/debug 보조
```

현재 inference 실행 진입점은 아니다.

### 2.4 ROI renderer comparison/debug scripts

```text
0325/src/pose_aware_roi_generator/compare_gt.py
0325/src/pose_aware_roi_generator/enhance_high_frequency.py
```

역할:

```text
GT 비교, high-frequency enhancement 실험
```

현재 full pipeline의 표준 inference는 `infer_v3.py`다.

## 3. Legacy 또는 중복 inference 스크립트

아래는 현재 full pipeline과 기능이 겹치거나, 과거 구조용이다. 삭제 전 archive 대상으로 보는 것이 안전하다.

### 3.1 Root-level old pipeline

```text
scripts/wav2npy.py
scripts/wav2npy_large.py
scripts/wav2npy_layer12.py
scripts/Image2npy.py
scripts/Image_roi.py
scripts/mediapipe_csv.py
scripts/mediapipe_face.py
scripts/check_audiobase.py
scripts/check_Imagebase.py
scripts/make_roi_vs_gt_montage.py

src/engine/inference_image.py
src/engine/inference_image_all.py
src/engine/inference_image_all_collab.py
src/engine/inference_image_all_new.py
src/engine/PSNRSSIM.py

src/utils/GEN_mp4.py
src/utils/GEN_mp4_save_image.py
src/utils/GT_mp4.py
```

판단:

```text
old root-level image/ROI pipeline로 보인다.
현재 0325 full pipeline과 직접 연결되지 않는다.
```

### 3.2 multimodal_embedding legacy pipeline

```text
multimodal_embedding/infer_audio_to_rgb_roi.py
multimodal_embedding/infer_audio_landmark_ref_to_rgb_roi.py
multimodal_embedding/infer_fullface_compositor.py
multimodal_embedding/infer_maskedface_condition_to_fullface.py
```

판단:

```text
old audio-to-ROI/fullface pipeline.
0325/scripts/ec2/run_roi_generator_from_geometry.py가 일부 legacy 함수를 참조한다.
run_roi_generator_from_geometry.py를 버리면 함께 archive/delete 가능성이 커진다.
```

### 3.3 Dated experiment folders

```text
0404_landmark_teacherembed/
0404_teeth/
0406_roionly/
0408_image_editing/
0409_roionly_quality_plus/
0506_image_editing/
```

대표 inference/실험 파일:

```text
0404_landmark_teacherembed/src/stage1_0319/infer.py
0404_landmark_teacherembed/scripts/wav2npy_layer6.py
0406_roionly/run_audio_infer.py
0406_roionly/infer_roionly_gt.py
0409_roionly_quality_plus/run_audio_infer.py
0409_roionly_quality_plus/infer_roionly_gt.py
0506_image_editing/render_latest_method.py
0506_image_editing/**/run_fixed10_experiment.py
```

판단:

```text
날짜별 연구 snapshot/실험 폴더다.
현재 full pipeline과 중복되므로 push target에서는 archive/delete 후보가 강하다.
```

### 3.4 p030610 folder

```text
p030610/*.py
```

대표:

```text
p030610/calculate_teeth_score.py
p030610/cluster_landmark_moco*.py
p030610/data_pro.py
p030610/save_params.py
```

판단:

```text
branch 이름과 같은 folder가 repo 내부에 존재하는 상태라 혼란을 만든다.
현재 inference entrypoint는 아니며, archive/delete 후보로 보는 것이 좋다.
```

## 4. 정리 후 권장 구조

`0325/` 안에 모든 코드가 들어있는 구조를 없애려면 다음처럼 root 기준으로 재배치하는 것을 추천한다.

```text
LipSyncAnim/
  configs/
    stage1/
    roi_renderer/
    teeth/

  docs/
    FULL_INFERENCE_PIPELINE_KR.md
    GFPGAN_POSTPROCESS_REFACTOR_KR.md
    IMPROVED_BLENDING_PIPELINE_README_KR.md
    ARCHITECTURE_QUALITY_COMPARISON_KR.md
    assets/

  scripts/
    infer_full_pipeline.py
    extract_wav2vec_layer6.py
    prepare_static_liprect_face_root.py
    apply_gfpgan_roi_restoration.py

  src/lipsyncanim/
    audio/
    preprocess/
    stage1/
    teeth/
    roi_renderer/
    face_blender/
    postprocess/

  vendor/
    gfpgan/

  checkpoints/
    README.md
```

## 5. 삭제/이동 제안

바로 삭제하지 말고, 먼저 새 branch에서 다음 순서로 처리한다.

1. Current full pipeline 필수 파일을 root 구조로 이동한다.
2. import path를 `lipsyncanim.*` 형태로 고친다.
3. `infer_full_pipeline.py` 하나로 전체 실행을 묶는다.
4. old scripts는 `archive/legacy_YYYYMMDD/`로 이동하거나 branch history에만 남기고 삭제한다.
5. smoke test를 통과한 뒤 삭제 commit을 따로 만든다.

삭제 우선순위:

```text
1순위: dated experiment folders 0404/0406/0408/0409/0506
2순위: root old src/engine, root old scripts/wav2npy*, Image2npy, mediapipe*
3순위: multimodal_embedding legacy inference
4순위: 0325 legacy v1/v2 infer/eval/render/debug scripts
```

유지 우선순위:

```text
1순위: current full pipeline 필수 진입점
2순위: model source modules used by those entrypoints
3순위: configs/checkpoint metadata/docs
4순위: comparison/metric scripts needed for paper figures
```

