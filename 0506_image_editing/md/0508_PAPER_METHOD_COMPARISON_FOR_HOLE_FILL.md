# 0508 Paper Method Comparison for Hole Skin Fill

这份文档只比较两条 paper 路线在当前任务里的区别：

- Bertalmio PDE inpainting
- Criminisi exemplar-based inpainting

比较目标严格限定为：

- “只把 hole 修复成合理皮肤色”

不是：

- object removal 的最终视觉结果
- mouth content generation

## 1. 两条路线的本质差异

### Bertalmio PDE

核心是：

- 在洞内传播连续性
- 从边界往内演化
- 结果偏连续、平滑、低频

更像是在做：

- skin-colored base healing

### Criminisi exemplar

核心是：

- 在 source 区里找最合适的 patch
- 按 priority 顺序把 patch 拷进 hole

更像是在做：

- patch-based region synthesis

## 2. 对当前任务的直接影响

### PDE 对当前任务的好处

- 不太会凭空拷进明显结构
- 更容易得到“中性、连续、可当底板”的结果
- 对 “黑洞 -> 合理肤色 base” 这个子任务更贴合

### exemplar 对当前任务的风险

- 容易拷进嘴边局部内容
- 容易带入不想要的结构痕迹
- 如果 source 选不好，会更像内容借用，不像单纯肤色修复

## 3. 如果只看“肤色底板”，哪条更自然

在这个特定目标下，我的判断是：

- PDE 更稳
- exemplar 更激进

原因不是 exemplar 弱，而是它的目标本来就更偏：

- 纹理/结构共同补全

而我们当前故意不要：

- 结构内容
- 嘴部细节

我们只要：

- 合理皮肤色

这就让 PDE 更对口。

## 4. exemplar 什么时候反而可能有价值

如果后面发现 PDE 的结果总是：

- 太平
- 太糊
- 太像均匀色块

那么 exemplar-based 可能有价值，因为它可以借到：

- 更真实的 skin texture
- 更真实的局部亮度变化

但前提是：

- source region 必须被严格限制成 skin-only

否则它就很容易越界，借来不该出现的内容。

## 5. 当前建议

当前阶段建议是：

1. 主线继续用 Bertalmio PDE 方法。
2. exemplar-based 作为替代实验线。
3. 如果开始试 exemplar，不要直接和完整 mouth generation 混在一起。
4. 先单独验证：
   - 它能不能只修出 skin-colored base
   - 而不引入嘴部内容痕迹

## 6. 当前一句话结论

如果任务严格限定为：

- “只集中于 hole 修复成皮肤颜色”

那么：

- Bertalmio PDE 更像“正确的默认主线”
- Criminisi exemplar 更像“可能更真实，但更容易越界的替代方案”
