# Fast Image Inpainting Based on Coherence Transport

独立实验目录，只做 `hole -> skin-colored filled_base`。

范围约束：
- 不和 `cam01_12_*` 混用
- 不接 Poisson
- 不接 ROI paste
- 只评估 `filled_base` 是否更自然、更连续、更贴近周围皮肤

目录约定：
- `code/`：后续实现
- `outputs/`：后续只放最终 panel
- `md/`：方案、记录、结论
