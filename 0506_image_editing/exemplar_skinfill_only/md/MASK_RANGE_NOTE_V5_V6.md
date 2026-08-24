# Mask Range Note: v5 vs v6

## 背景

在 `exemplar_skinfill_only` 这条实验线里，`filled_base` 的质量不只取决于填充算法本身，也强烈依赖 `hole_mask` 的范围。

最近两版的核心差异不是：

- PDE / exemplar 主逻辑变了

而是：

- `hole_mask` 的提取和扩张策略变了

---

## v5 的问题

对应结果目录：

- [fixed10_exemplar_skinfill_only_v5_residual_gradient](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only_v5_residual_gradient:1)

### v5 的 mask 逻辑

`extract_precise_hole_mask()` 里主要做的是：

1. 在 ROI 附近 crop
2. 只把 `RGB <= 8` 的纯黑区域视为 hole
3. 取最大连通域
4. resize 到 `192x192`
5. 直接拿这个 mask 去填

### 这会带来什么问题

这种做法会漏掉两类边界像素：

1. JPEG 压缩或插值后，不再是纯黑，但仍然很暗的边缘像素
2. resize 之后，hole 边界产生的锯齿和软边

结果就是：

- 填充范围偏小
- hole 外圈残留一圈没被覆盖的暗边
- 最终看起来像“黑框”

### 实际观察

在 `frame154`、`frame277` 上，`filled_base` 边界上都还能观察到明显黑边残留。

---

## v6 的修法

对应结果目录：

- [fixed10_exemplar_skinfill_only_v6_maskfix](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only_v6_maskfix:1)

### v6 的 mask 逻辑

为了消除黑框，做了两层修正：

1. `extract_precise_hole_mask()` 不再只认纯黑核心
2. 在纯黑 core 外，再并入一圈“很暗”的 fringe
3. resize 到 `192x192` 之后，再做一次 `2 px dilation`

更具体地说：

- `core_dark = np.all(crop <= 8, axis=2)`
- `soft_dark = gray <= 28`
- 先用 `core_dark` 找主连通域
- 再向外长到 `soft_dark` 范围内
- 最后 resize 后再膨胀

### 这样解决了什么

优点很直接：

- 原来漏掉的黑边被纳入 hole
- 填充不再停在黑边内侧
- `frame154` 和 `frame277` 的边框黑像素从之前的残留降到了 0

---

## v6 的副作用

v6 同时也带来一个新问题：

- mask 变胖了

原因不是单一步骤过大，而是两步叠加：

1. dark fringe 并入
2. `2 px dilation`

组合起来后，hole 区域比视觉上真正需要修复的范围更宽。

所以 v6 的表现是：

- 黑框没了
- 但填充区域偏大
- 会让最终的 `filled_base` 看起来更像“一整块被大面积修平”

---

## 当前判断

现在的状态可以概括为：

- `v5`：范围偏小，容易漏黑边
- `v6`：范围偏大，容易修过头

所以后续更合理的方向不是回退到 v5，也不是保持 v6 原样，而是做一个中间版。

---

## 下一步建议

建议做一个 `v6-lite`：

1. 保留 dark fringe 并入
2. 把 resize 后的 dilation 从 `2 px` 降到 `1 px`
3. 如果仍然偏大，再把 `soft_dark` 阈值从 `gray <= 28` 降到 `22~24`

这样目标会更明确：

- 保住“无黑框”
- 同时把填充范围收回到更接近真实 hole

---

## 对应代码位置

- [exemplar_inpainter.py](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/code/exemplar_inpainter.py:1)
- [run_fixed10_experiment.py](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/code/run_fixed10_experiment.py:1)

## 一句话结论

你现在看到的“范围是不是抓太大了”，判断是对的。

这不是填充方法本身突然失真，而是 `v6` 为了消灭黑框，把 hole mask 扩得有点过头了。
