# v3 ROI Edge Poisson

独立目录，只处理：
- `v3 filled_base`
- `edited_base = original outside + filled_base inside`
- paste predicted ROI
- 只对 pasted ROI 自己的 edge ring 做 Poisson

不再用 `hole + outer band` 的大区域定义。
