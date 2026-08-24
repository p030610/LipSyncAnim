# Geometry + Teeth Regression 모듈 사용 문서

이 문서는 다른 사람이 학습한 `A3_arch_control geometry + independent teeth scalar` 모듈을 현재 repo에서 어떻게 사용하는지 정리한 문서입니다.

핵심은 하나입니다. 이 모듈은 하나의 통합 checkpoint가 아니라, `mouth geometry 80D`를 예측하는 모델과 `teeth scalar 1D`를 예측하는 모델을 독립적으로 실행한 뒤 inference/export 단계에서 `geometry81`로 합치는 구조입니다.

```text
audio feature [T, 768]
  -> A3_arch_control geometry checkpoint
  -> coords80 = 40 mouth vertices x/y

audio feature [T, 768]
  -> independent teeth scalar checkpoint
  -> teeth scalar = [0, 1]

concat(coords80, teeth scalar)
  -> geometry81 = [T, 81]
```

따라서 teeth scalar regressor는 geometry 모델의 parameter나 gradient에 직접 영향을 주지 않습니다. 논문/실험 해석에서도 `geometry 성능`과 `teeth scalar 표현력`을 분리해서 보는 것이 맞습니다.

## 가중치 위치

최종 조합은 다음 두 checkpoint입니다.

```bash
# Geometry 80D checkpoint
LipSyncAnim/0325/runs/a3_learned_fusion_compare/a3_arch_control__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_g3_t2_bs64_lr2e-4/best.pt

# Independent teeth scalar checkpoint
LipSyncAnim/0325/runs/teeth_scalar_a3_arch__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_bs64_lr2e-4/best.pt
```

필요한 config는 다음 두 파일입니다.

```bash
LipSyncAnim/0325/configs/ablations/a3_arch_control.yaml
LipSyncAnim/0325/configs/teeth_scalar_a3_arch.yaml
```

## 입력 데이터

모델 입력은 raw waveform이 아니라 Wav2Vec2-base layer6 feature입니다.

```text
shape: [T_audio, 768]
dtype: float32
file: *_c.npy
예시: /home/ubuntu/data/lipsync/processed/features_layer6/P5_16khz/P5_56_c.npy
```

기존 데이터셋에서는 보통 다음 구조를 사용합니다.

```bash
$HOME/data/lipsync/processed/features_layer6/P{speaker}_16khz/{video_id}_c.npy
$HOME/data/lipsync/processed/frontalized_facial81_with_only_trainsets/{video_id}/crop_f*_p*_mask.npy
$HOME/data/lipsync/raw/audio/P{speaker}_16khz/{video_id}.wav
```

`frontalized_facial81_with_only_trainsets`는 export 시 frame index를 맞추는 데 사용됩니다. 이때 GT landmark 값을 학습하거나 수정하는 것이 아니라, `crop_f{frame}_...npy` 파일명을 기준으로 어떤 video frame에 geometry81을 저장할지 결정합니다.

## 환경 설정

기본 실행 위치는 `0325`입니다.

```bash
cd /home/ubuntu/LipSyncAnim/0325
export PYTHONPATH=$PWD/src
export DATA_ROOT=$HOME/data/lipsync/processed

export GEOM_CKPT=$PWD/runs/a3_learned_fusion_compare/a3_arch_control__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_g3_t2_bs64_lr2e-4/best.pt
export TEETH_CKPT=$PWD/runs/teeth_scalar_a3_arch__ctx2_win5_multi_window_mw1-2-3_fusionlearned_gate_idxctx6_h512_lat256_bs64_lr2e-4/best.pt
```

Python은 repo의 venv를 사용합니다.

```bash
$PWD/.venv/bin/python --version
```

## 기존 데이터셋 전체 또는 일부 export

ROI generator 학습용처럼 frame별 `geometry81` root를 만들려면 `export_a3_arch_plus_teeth_geometry_root.py`를 사용합니다.

```bash
$PWD/.venv/bin/python -m stage1_0319.export_a3_arch_plus_teeth_geometry_root \
  --geometry-checkpoint "$GEOM_CKPT" \
  --geometry-config configs/ablations/a3_arch_control.yaml \
  --teeth-checkpoint "$TEETH_CKPT" \
  --teeth-config configs/teeth_scalar_a3_arch.yaml \
  --audio-root "$DATA_ROOT/features_layer6" \
  --source-landmark-root "$DATA_ROOT/frontalized_facial81_with_only_trainsets" \
  --output-root runs/predicted_geometry_roots/a3_arch_plus_independent_teeth_scalar_trainsets \
  --batch-size 512 \
  --device cuda \
  --overwrite
```

특정 video만 export하려면 `--video-ids`를 붙입니다.

```bash
$PWD/.venv/bin/python -m stage1_0319.export_a3_arch_plus_teeth_geometry_root \
  --geometry-checkpoint "$GEOM_CKPT" \
  --geometry-config configs/ablations/a3_arch_control.yaml \
  --teeth-checkpoint "$TEETH_CKPT" \
  --teeth-config configs/teeth_scalar_a3_arch.yaml \
  --audio-root "$DATA_ROOT/features_layer6" \
  --source-landmark-root "$DATA_ROOT/frontalized_facial81_with_only_trainsets" \
  --output-root runs/predicted_geometry_roots/a3_arch_plus_independent_teeth_scalar_trainsets \
  --video-ids P5_56 \
  --batch-size 512 \
  --device cuda \
  --overwrite
```

출력은 source landmark root와 같은 상대 경로 구조를 유지합니다.

```text
runs/predicted_geometry_roots/a3_arch_plus_independent_teeth_scalar_trainsets/
  P5_56/
    crop_f0_p*_mask.npy
    crop_f1_p*_mask.npy
    ...
```

각 `.npy`는 shape `[81]`입니다.

```text
0:80   -> 40개 mouth landmark의 x/y 좌표
80     -> teeth scalar, [0, 1]
```

## 단일 audio feature를 geometry81 sequence로 변환

시각화나 ROI inference용으로 하나의 sequence `.npy`가 필요하면 세 단계로 실행합니다.

1. Geometry 80D 예측

```bash
$PWD/.venv/bin/python -m stage1_0319.infer \
  --checkpoint "$GEOM_CKPT" \
  --config configs/ablations/a3_arch_control.yaml \
  --audio "$DATA_ROOT/features_layer6/P5_16khz/P5_56_c.npy" \
  --output-dir runs/manual_infer/P5_56_geometry
```

출력 예시:

```bash
runs/manual_infer/P5_56_geometry/P5_56_c/pred_coords.npy
```

2. Teeth scalar 1D 예측

```bash
$PWD/.venv/bin/python -m stage1_0319.infer_teeth_scalar \
  --checkpoint "$TEETH_CKPT" \
  --config configs/teeth_scalar_a3_arch.yaml \
  --audio "$DATA_ROOT/features_layer6/P5_16khz/P5_56_c.npy" \
  --output-dir runs/manual_infer/P5_56_teeth
```

출력 예시:

```bash
runs/manual_infer/P5_56_teeth/P5_56_c/pred_teeth_scalar.npy
```

3. Geometry와 teeth scalar 합치기

비디오 frame 수에 맞추려면 원본 wav와 fps를 넣습니다.

```bash
$PWD/.venv/bin/python -m stage1_0319.combine_geometry_teeth_scalar \
  --coords runs/manual_infer/P5_56_geometry/P5_56_c/pred_coords.npy \
  --teeth runs/manual_infer/P5_56_teeth/P5_56_c/pred_teeth_scalar.npy \
  --output runs/manual_infer/P5_56_a3_arch_plus_independent_teeth_scalar_geometry81.npy \
  --wav-path "$HOME/data/lipsync/raw/audio/P5_16khz/P5_56.wav" \
  --fps 29.97
```

원본 wav가 없고 원하는 frame 수를 알고 있으면 `--target-frames`를 사용합니다.

```bash
$PWD/.venv/bin/python -m stage1_0319.combine_geometry_teeth_scalar \
  --coords runs/manual_infer/P5_56_geometry/P5_56_c/pred_coords.npy \
  --teeth runs/manual_infer/P5_56_teeth/P5_56_c/pred_teeth_scalar.npy \
  --output runs/manual_infer/P5_56_geometry81.npy \
  --target-frames 167
```

## m4a/wav 커스텀 오디오 사용

커스텀 오디오는 먼저 16k mono wav로 변환한 뒤 Wav2Vec2 layer6 feature를 뽑아야 합니다.

Noise reduction을 포함한 변환 예시:

```bash
mkdir -p runs/custom_inference/my_audio/audio

ffmpeg -y \
  -i /home/ubuntu/LipSyncAnim/inference.m4a \
  -ac 1 \
  -ar 16000 \
  -af "highpass=f=80,lowpass=f=7800,afftdn=nf=-25,dynaudnorm=f=75:g=7" \
  runs/custom_inference/my_audio/audio/inference_denoised_16k.wav
```

Wav2Vec2 layer6 feature 추출:

```bash
$PWD/.venv/bin/python scripts/wav2npy_layer6.py \
  --input-wav runs/custom_inference/my_audio/audio/inference_denoised_16k.wav \
  --output-npy runs/custom_inference/my_audio/audio/inference_denoised_16k_c.npy \
  --local-files-only
```

그 다음 위의 단일 audio feature 절차와 동일하게 `infer`, `infer_teeth_scalar`, `combine_geometry_teeth_scalar`를 실행합니다.

## Vertices + teeth scalar 시각화

`geometry81` sequence가 있으면 입 vertices와 teeth scalar timeline을 영상으로 볼 수 있습니다.

```bash
$PWD/.venv/bin/python -m stage1_0319.render_geometry81_scalar_visualization \
  --geometry runs/manual_infer/P5_56_a3_arch_plus_independent_teeth_scalar_geometry81.npy \
  --output-dir runs/manual_infer/P5_56_visualization \
  --prefix P5_56_a3_arch_plus_independent_teeth_scalar \
  --title "P5_56 A3_arch + independent teeth scalar" \
  --wav-path "$HOME/data/lipsync/raw/audio/P5_16khz/P5_56.wav" \
  --fps 29.97
```

주요 출력:

```text
*_silent.mp4       -> 오디오 없는 visualization
*_with_audio.mp4   -> wav를 mux한 visualization
*_grid.png         -> 샘플 frame grid
```

## GT와 비교 영상 생성

GT landmark가 있는 데이터라면 `geometry81`과 GT를 비교할 수 있습니다.

```bash
$PWD/.venv/bin/python -m stage1_0319.render_geometry81_gt_pred_comparison \
  --pred-geometry runs/manual_infer/P5_56_a3_arch_plus_independent_teeth_scalar_geometry81.npy \
  --gt-dir "$DATA_ROOT/frontalized_facial81_with_only_trainsets/P5_56" \
  --output-dir runs/manual_infer/P5_56_gt_compare \
  --prefix P5_56_a3_arch_plus_independent_teeth_scalar_vs_gt \
  --title "P5_56 A3_arch + independent teeth scalar vs GT" \
  --wav-path "$HOME/data/lipsync/raw/audio/P5_16khz/P5_56.wav" \
  --fps 29.97 \
  --no-flip-y
```

`--no-flip-y`는 현재 normalized/frontalized landmark visualization에서 위아래가 뒤집혀 보이지 않도록 쓰는 옵션입니다. 만약 다른 데이터에서 y축이 뒤집혀 보이면 이 옵션을 빼고 다시 렌더링합니다.

출력 summary에는 다음 metric이 저장됩니다.

```text
coord_mse      -> 40 mouth vertices 좌표 MSE
coord_mae      -> 40 mouth vertices 좌표 MAE
teeth_mae      -> teeth scalar 절대 오차
teeth_mse      -> teeth scalar MSE
teeth_corr     -> teeth scalar Pearson correlation
frames_with_gt -> GT가 존재하는 frame 수
```

## 이미 생성된 대표 결과

P5_56에서 생성된 예시 sequence:

```bash
LipSyncAnim/0325/runs/a3_arch_plus_teeth_scalar_p5_56/P5_56_c/P5_56_a3_arch_plus_independent_teeth_scalar_geometry81.npy
```

P5_56 GT comparison:

```bash
LipSyncAnim/0325/runs/a3_arch_plus_teeth_scalar_p5_56/P5_56_gt_compare/
```

Test 10개 비교 결과:

```bash
LipSyncAnim/0325/runs/test10_a3_arch_plus_teeth_gt_compare/
LipSyncAnim/0325/runs/test10_longest_a3_arch_plus_teeth_gt_compare/
```

ROI generator 학습에 사용된 predicted geometry root:

```bash
LipSyncAnim/0325/runs/predicted_geometry_roots/a3_arch_plus_independent_teeth_scalar_trainsets/
```

## 해석상 주의점

- `A3_arch_plus_independent_teeth_scalar`의 geometry metric은 `A3_arch_control`과 같아야 정상입니다. Teeth scalar 모델이 geometry graph 밖에 있기 때문입니다.
- Teeth scalar는 `[0, 1]`로 clip됩니다. 값이 높을수록 치아 노출 가능성이 크다는 scalar representation으로 해석합니다.
- `teeth scalar`는 RGB 치아 텍스처 자체가 아니라 downstream ROI renderer가 참고할 수 있는 구조적 조건입니다.
- 기존 데이터셋 export에서 `source-landmark-root`는 frame alignment용입니다. GT landmark를 모델 입력으로 넣는 것이 아닙니다.
- Custom audio는 matched GT가 없으므로 GT comparison metric을 만들 수 없습니다. 이 경우 reference-vs-pred preview 또는 ROI rendering demo로 봐야 합니다.
- Wav2Vec2 feature 추출 시 `--local-files-only`를 쓰려면 `facebook/wav2vec2-base`가 HuggingFace cache에 이미 있어야 합니다. 없으면 해당 옵션을 빼고 네트워크로 다운로드합니다.

## 문제 해결

`Unexpected audio feature shape`가 나오면 feature가 `[T, 768]`인지 확인합니다.

```bash
python - <<'PY'
import numpy as np
p = "/path/to/audio_feature_c.npy"
a = np.load(p)
print(a.shape, a.dtype)
PY
```

`missing_audio`가 많으면 audio feature 경로 구조를 확인합니다. export script는 기본적으로 다음 후보를 찾습니다.

```text
features_layer6/{speaker}_16khz/{video_id}_c.npy
features_layer6/{speaker}/{video_id}_c.npy
features_layer6/{video_id}_c.npy
```

영상 길이와 geometry frame 수가 안 맞으면 `combine_geometry_teeth_scalar`에서 `--wav-path --fps` 또는 `--target-frames`를 명시합니다.

VS Code/Notion에서 영상이 안 보이면 H.264 + yuv420p + AAC로 재인코딩합니다.

```bash
ffmpeg -y \
  -i input.mp4 \
  -c:v libx264 \
  -pix_fmt yuv420p \
  -c:a aac \
  -movflags +faststart \
  output_notion.mp4
```
