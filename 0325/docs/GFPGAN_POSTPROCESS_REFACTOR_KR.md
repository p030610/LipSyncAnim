# GFPGAN ROI Postprocess Refactor

이 문서는 VideoRetalking 폴더에서 실험하던 GFPGAN 후처리/blending 코드를 LipSyncAnim `0325` subtree로 옮긴 결과를 정리한다.

## 결론

VideoRetalking repo 전체를 섞지 않고, LipSyncAnim에서 실제로 필요한 부분만 가져왔다.

```text
0325/
  scripts/
    prepare_static_liprect_face_root.py
    apply_gfpgan_roi_restoration.py
  src/
    lipsync_postprocess/
      apply_roi_restoration.py
      blending.py
      color.py
      inpainting.py
      masks.py
      parsing.py
      restoration.py
      torchvision_compat.py
  tests/
    test_lipsync_postprocess.py
  vendor/
    videoretalking/
      GFPGAN/
  docs/
    FULL_INFERENCE_PIPELINE_KR.md
    IMPROVED_BLENDING_PIPELINE_README_KR.md
    ARCHITECTURE_QUALITY_COMPARISON_KR.md
    assets/
```

## 왜 이렇게 나눴나

- `stage1_0319`, `pose_aware_roi_generator`, `face_ai_blender`는 LipSyncAnim core pipeline이다.
- `lipsync_postprocess`는 core model 뒤에 붙는 quality-ceiling postprocess다.
- `vendor/videoretalking/GFPGAN`은 GFPGAN Python 코드만 보관한다.
- checkpoint weight는 repo에 넣지 않는다.

## 실행 예시

현재 로컬에서는 VideoRetalking 쪽 checkpoint를 그대로 참조할 수 있다.

주의: 현재 `C:\LipSyncAnim\venv`에는 `basicsr/facexlib`가 없어 GFPGAN 실행이 안 된다. 로컬 smoke test는 시스템 Python에서 통과했다. 전용 venv를 쓸 경우 다음 의존성을 설치한다.

```powershell
pip install -r 0325\requirements-postprocess.txt
```

```powershell
cd C:\LipSyncAnim_EC2_Restore\LipSyncAnim
$env:PYTHONPATH = $PWD\0325\src

python 0325\scripts\apply_gfpgan_roi_restoration.py `
  --input <raw_face_ai_blender_silent.mp4> `
  --background <original_face_background_silent.mp4> `
  --output <restored_output.mp4> `
  --checkpoint-root C:\VideoRetalking\checkpoints `
  --face-root <run>\data\masked_landmark_out `
  --video-id <video_id> `
  --mask-base hole `
  --roi-bbox-expand 1.0 `
  --restore-mask lip `
  --lip-clip-expand 1.25 `
  --final-composite cleanplate `
  --inpaint-method telea `
  --inpaint-radius 7 `
  --erase-mask-dilate 5 `
  --insert-mask-dilate 2 `
  --insert-mask-blur 2 `
  --blend-method laplacian `
  --laplacian-levels 5
```

정리 후 권장 checkpoint 위치:

```text
C:\LipSyncAnim_EC2_Restore\LipSyncAnim\checkpoints\postprocess\GFPGANv1.3.pth
```

이 위치에 weight를 넣으면 `--checkpoint-root` 없이도 실행 가능하다.

## 기존 VideoRetalking 의존성에서 제거한 것

새 기본 경로는 raw ROI의 입 주변 피부를 최종 합성에서 제거한다. tight rectangular ROI는 ParseNet 범위를 제한하고 fallback support를 제공하는 용도로만 사용한다.

```text
masked face crop
  -> dark rectangle/hole ROI constraint
raw/original face
  -> ROI-clipped generated/original lip parsing
  -> GFPGAN detail selected by generated lip mask
original face + dilated original lip mask
  -> original-mouth inpainted clean plate
GFPGAN generated lip + clean plate
  -> lip-only insertion with a small feather
```

기본 모드는 GPEN이나 VideoRetalking 전체 pipeline을 요구하지 않는다. `facexlib`의 ParseNet만 사용하며, parser 결과를 기존 mouth ROI 주변으로 제한한다.

남긴 것:

- GFPGAN prior
- tight ROI mask extraction
- generated/original lip parsing
- original-mouth clean-plate inpainting
- generated lip/teeth-only insertion
- Laplacian/Poisson/alpha blend
- optional rectangular Lab-matching comparison mode

제거/분리한 것:

- VideoRetalking DNet/LNet/ENet
- GPEN semantic face parser 의존성
- VideoRetalking `utils.inference_utils` 전체 import
- 대용량 checkpoint commit

## Push 전 주의

`0325/vendor/videoretalking/GFPGAN`은 코드만 작게 들어갔고, `GFPGANv1.3.pth` 같은 weight는 넣지 않았다.

push 전에 반드시 확인한다.

```powershell
git status --short
git diff --check
git diff --cached --name-only
```

대용량 파일이 stage되지 않았는지 확인한다.
