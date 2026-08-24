# v3 Locked-Range ROI Poisson

独立目录，只处理：
- `v3 filled_base`
- `edited_base = original outside + filled_base inside`
- `1.2 locked-range paste`
- 对这个 `locked-range ROI` 做 `outer=4 / inner=2` 的 Poisson

当前默认：
- `source = edited_base`
- `target = lockedrange_paste`
- `mask = edge band around placed locked-range`
