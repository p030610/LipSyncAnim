# Code

Put exemplar-based hole-only repair code here.

Expected direction:

- `ExemplarInpainter`
- input: `masked_rgb`, `hole_mask`
- output: `filled_base`

Keep this code independent from:

- `render_latest_method.py`
- ROI placement
- poisson blending
