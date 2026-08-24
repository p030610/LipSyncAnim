# Face AI Blender

Residual neural compositor for the final face-level blending stage.

Pipeline:

```text
original face crop
masked face crop
generated or GT ROI paste draft
mouth mask maps
-> ResidualFaceBlender
-> final face crop
```

The model predicts only a local residual and applies it through a soft mouth
mask. This keeps the controllable geometry/teeth pipeline intact while making
the final paste boundary, color, and contrast less brittle than deterministic
Laplacian blending alone.

## Blend policies

- `legacy` (default): applies the learned alpha/residual over the original
  rectangular training mask. Existing commands and outputs are unchanged.
- `semantic_alpha`: diagnostic mode that gates the learned alpha with the
  generated-lip mask.
- `rectangle_union_guard`: keeps the rectangle as the network input and
  spatial support, but anchors skin outside the soft union of the original and
  generated lip masks to the original face. The learned RGB residual can alter
  only that mouth union, which suppresses lip-colored corner spill without
  changing the Blender checkpoint.

`rectangle_union_guard` requires both `--alpha-gate-mask-dir` (generated lips)
and `--original-lip-mask-dir` (original lips). No retraining is required.
`rectangle_chroma_guard` remains as a compatibility alias for early experiment
commands.
