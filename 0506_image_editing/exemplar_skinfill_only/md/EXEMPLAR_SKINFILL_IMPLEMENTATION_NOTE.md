# Exemplar Skin Fill Implementation Note

这份文档说明 `0506_image_editing/exemplar_skinfill_only` 这条实验线目前是怎么实现的、做过哪些版本、以及为什么结果会变成现在这样。

---

## 1. 这个实验线的目标

这条线的目标被故意限制得很窄：

- 输入：
  - `masked_rgb`
  - `hole_mask`
- 输出：
  - `filled_base`

只做：

- 把黑洞修成合理的 skin-colored base

不做：

- mouth content generation
- ROI paste
- poisson blending

所以判断标准不是：

- 有没有恢复嘴

而是：

- 有没有把 hole 修成一个自然的皮肤底板

---

## 2. 当前代码在哪

核心实现：

- [code/exemplar_inpainter.py](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/code/exemplar_inpainter.py:1)

批量运行脚本：

- [code/run_fixed10_experiment.py](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/code/run_fixed10_experiment.py:1)

---

## 3. 这个 ExemplarInpainter 的基本逻辑

当前实现是一个简化版 exemplar-based inpainting。

### Step 1. 输入与初始化

`fill(image, mask)` 入口做的事情是：

1. 规范化输入图像为 `uint8 RGB`
2. 把 `mask` 转成 bool
3. 初始化：
   - `work = image.copy()`
   - `confidence[known] = 1`
   - `confidence[hole] = 0`
4. 对 hole 内部先做一个初始化填充

当前 hole 初始化不是完全空着，而是：

- 老版本：用外围 ring 的平均颜色填进去
- 新版本：默认用一个低频平面拟合做 gradient-like 初始化

代码位置：

- `fill(...)`
- `_initialize_hole(...)`
- `_initialize_with_plane(...)`

---

## 4. exemplar 的主循环怎么做

主循环逻辑是：

1. 找到当前 fill front
2. 在 fill front 上选一个 target patch center
3. 在 source region 里找最佳 source patch
4. 把 source patch 中对应像素拷贝到 hole 内
5. 更新 confidence
6. 更新 hole

对应函数：

- `_fill_front(...)`
- `_pick_target(...)`
- `_find_best_source_patch(...)`
- `_copy_patch(...)`

这和 Criminisi 论文的基本精神是一致的。

---

## 5. source region 是怎么定义的

这是这条实验线最关键的地方之一。

当前不是全图搜索，而是：

1. 先从 hole outward 扩一个大 band
2. 再去掉 hole 本身
3. 再叠加 `skin_like_constraint`

也就是：

- `src = ring & (~hole) & skin_like`

这里 `skin_like_constraint` 的逻辑是：

1. 把图像转到 `Lab`
2. 取 hole 周围一圈 ring
3. 算这圈的平均 Lab 颜色
4. 只保留和这个平均色足够接近的区域

目的很明确：

- 允许 exemplar 借 skin patch
- 不允许它随便借背景、头发、强反差区域

对应函数：

- `_build_source_region(...)`
- `_skin_like_constraint(...)`

---

## 6. target patch 是怎么选的

target patch 的选择逻辑是：

1. 在 fill front 上枚举候选中心点
2. 计算 confidence term
3. 计算 isophote / normal 对应的数据项
4. priority 使用：
   - `P = C * (D ** gamma)`

其中当前：

- `priority_gamma = 1.5`

这么做的意图是：

- 比单纯 `C * D` 更重视数据项
- 但又不想一下子激进到完全强制结构传播

对应函数：

- `_pick_target(...)`

---

## 7. source patch 是怎么匹配的

source patch 匹配时，当前考虑了三类因素：

### 7.1 已知区域 SSD

最基本的是：

- 只在 `known_mask` 上计算 `Lab` 空间 SSD

这避免了 hole 内尚未填充区域直接污染匹配。

### 7.2 颜色差约束

当前有：

- `color_tolerance`

如果 source patch 的平均颜色离当前边界色太远，就直接跳过。

这保证了它不会借到太离谱的 patch。

### 7.3 梯度与低频项

在最新版本里，又额外加了：

- `grad_cost`
  - source patch 与 target patch 在已知区域上的梯度差
- `low_freq_mean_gap`
  - source patch 的整体均值和 target 边界均值的差

所以当前距离大致变成：

- `dist = SSD + 0.35 * grad_cost + 0.5 * low_freq_mean_gap - 0.05 * texture_var`

这个设计想表达的是：

- 不只比颜色
- 还比局部明暗梯度趋势
- 同时稍微奖励一点纹理方差

对应函数：

- `_find_best_source_patch(...)`

---

## 8. 为什么第一版会失败

第一版失败得很直接。

你看到的结果是：

- hole 里面直接拷进了局部嘴内容或强结构

原因主要有：

1. exemplar 的本性就是借 patch
2. 当 source patch 约束不够稳时，它会借到局部“看起来最像”的内容块
3. 对这个 mouth hole 任务来说，“最像”的 patch 可能恰好就是带嘴边结构的 patch

这就让结果变成：

- 不是 skin base fill
- 而是内容借用

对应结果目录：

- [outputs/fixed10_exemplar_skinfill_only](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only:1)

---

## 9. 第二版为什么变成“安全但太平”

第二版我按“受控放宽”的思路收紧了 source 和匹配。

结果变成：

- 不再明显借到嘴内容
- 但 hole 更像一块安全的平整肤色块

这说明：

- 约束更严格后，内容借用被抑制住了
- 但 exemplar 的 patch copy 优势也被一起削弱了

结果目录：

- [outputs/fixed10_exemplar_skinfill_only_v2](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only_v2:1)

---

## 10. 第三版为什么没明显变好

第三版我尝试把方向改成：

- `gradient-first exemplar`

做法是：

1. 用 hole 周围 ring 拟合一个低频平面初始化 hole
2. 匹配时不只看颜色
3. 还增加了梯度连续性和低频均值项

目标是：

- 让它更像自然皮肤渐变
- 不只是平色块

但结果仍然没有明显超过 v2。

原因很可能是：

1. exemplar 本质还是 patch copy
2. 我们又不允许它自由借结构内容
3. 在这个强约束下，它很难真正形成理想的低频脸部渐变

结果目录：

- [outputs/fixed10_exemplar_skinfill_only_v3_gradient](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only_v3_gradient:1)

---

## 11. 当前结论

到目前为止，这条 exemplar 实验线给出的结论是：

### 它能做到什么

- 可以修掉纯黑洞
- 可以在较强约束下输出一个 skin-colored base
- 可以避免最明显的嘴内容借用

### 它做不好的是什么

- 很难同时满足：
  - 不借内容
  - 又有自然低频渐变
  - 又有真实细微纹理

换句话说：

- exemplar 在这里要么太激进
- 要么太保守

中间那个“既自然渐变、又不借内容”的平衡点，目前没有被明显找到。

---

## 12. 为什么会这样

根本原因是：

- exemplar 的方法假设是“借已有 patch 来补洞”

而我们当前任务真正想要的是：

- 一个低频、连续、受控的皮肤底板

这两个目标并不是天然一致的。

exemplar 更适合：

- object removal
- texture continuation
- patch synthesis

而我们现在更像是在做：

- illumination / low-frequency skin base completion

---

## 13. 当前推荐判断

如果继续只坚持：

- “hole 修成合理皮肤颜色”

那么当前更值得继续的方向，不是继续死调 exemplar，而是：

1. PDE 主线继续优化
2. 或者单独做一个：
   - gradient skin fill
   - plane / quadratic shading fill
   - edge-aware low-frequency completion

也就是说，exemplar 这条线现在更像：

- 一个已经验证过、但不占主线优势的对照实验

---

## 14. 对应结果目录一览

### 第一轮

- [fixed10_exemplar_skinfill_only](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only:1)

特点：

- 借到了明显内容块

### 第二轮

- [fixed10_exemplar_skinfill_only_v2](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only_v2:1)

特点：

- 更安全
- 更像平整 skin base

### 第三轮

- [fixed10_exemplar_skinfill_only_v3_gradient](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only_v3_gradient:1)

特点：

- 试图强化低频渐变
- 但没有明显超过 v2

---

## 15. 一句话总结

这条 exemplar 线当前的真实情况是：

- 实现上已经从“内容借用”收敛到了“skin-only fill”
- 但它并没有自然长出我们想要的完美皮肤渐变
- 因此目前更像是一个完成了诊断使命的实验分支，而不是主线方法

---

## 16. 2026-05-08 新提示后的 v5 调整

新 `提示.txt` 的核心判断是对的：

- 真正缺的不是“更多绝对颜色匹配”
- 而是“低频明暗渐变底色”

这轮针对性调整是：

1. 用 hole 周围 ring 做二次曲面拟合，先得到 `base_fill`
2. source 搜索不再局限于很窄的 ring，而是放宽到更大的 skin-like 区域
3. patch 匹配继续只在 `known_mask` 上做，并使用 mean-shifted SSD
4. 关键修改：
   不再把 source patch 的原始 RGB 直接贴进 hole
   而是只转移 `source_patch - gaussian_blur(source_patch)` 的局部残差
5. 最后再做一次 hole 内部的低频 harmonize，压掉 patch 网格

这样做的目的很明确：

- 渐变由 `base_fill` 决定
- exemplar 只负责给一点轻量局部变化
- 不让 exemplar 把底色重新抹平成单色块
- 也不让它留下太重的 patch 网格

### 当前 v5 结果目录

- [fixed10_exemplar_skinfill_only_v5_residual_gradient](/home/ser/Wav2vec2.0/0506_image_editing/exemplar_skinfill_only/outputs/fixed10_exemplar_skinfill_only_v5_residual_gradient:1)

### 当前判断

v5 比 v2 / v3 / v4 更接近这次提示想要的方向：

- 已经不是“纯色块”
- 能看到较弱但连续的面部明暗过渡
- 也比之前少了明显的嘴内容借用

但这条线仍然不是完美方法：

- 它的渐变主要还是来自曲面拟合底色
- exemplar 在这里更像辅助修饰，而不是主导生成器
