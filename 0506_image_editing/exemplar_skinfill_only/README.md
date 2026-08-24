# Exemplar Skin Fill Only

This directory is reserved for a clean experiment line:

- goal: fill `hole_mask` into a reasonable skin-colored base
- method family: exemplar-based image inpainting
- scope: hole repair only

Not included here:

- ROI paste
- poisson blending
- 5-panel full pipeline output
- PDE mainline comparison code

Directory rule:

- `code/` for implementation
- `outputs/` for generated results
- `md/` for notes and conclusions

Current status:

- folder created for clean isolated experiments
- no mixed use with `render_latest_method.py`
