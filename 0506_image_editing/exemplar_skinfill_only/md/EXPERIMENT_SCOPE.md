# Experiment Scope

This experiment line is intentionally narrow.

## Goal

Only test whether exemplar-based image inpainting can fill the mouth hole into a reasonable skin-colored base.

## Input

- `masked_rgb`
- `hole_mask`

## Output

- `filled_base`

## Excluded

- mouth content generation
- ROI paste
- poisson blending
- comparison against final talking-face outputs

## Clean separation rule

Anything created for this experiment should stay under:

- `0506_image_editing/exemplar_skinfill_only/`

Do not mix files into:

- `0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched`
- `0506_image_editing/md/SECOND_COLUMN_PDE_PREFILL_METHOD.md`
