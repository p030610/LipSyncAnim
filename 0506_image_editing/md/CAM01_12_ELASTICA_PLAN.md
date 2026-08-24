# CAM01-12 Elastica Plan

## 目标

基于 `cam01-12.pdf` 对应的 **Euler's elastica and curvature based inpaintings** 思路，提出一条新的、独立的实验方案。

这条方案的目标不是：

- 生成嘴部内容
- 复制皮肤纹理

而是：

- 只把 mouth hole 修成一个合理、平滑、连续的皮肤底板

也就是：

- `masked_rgb + hole_mask -> filled_base`

---

## 为什么要考虑这篇方法

我们当前已经试过两大方向：

1. Bertalmio / PDE 传播类
2. exemplar patch 借样类

当前观察到的问题是：

- PDE 类能提供连续性，但效果更像“底板修复”
- exemplar 类能带来一点局部变化，但很容易：
  - 借错远处颜色
  - 卷入阴影
  - 引入不平滑的块状感

而 `cam01-12` 这类 elastica / curvature based 方法，更偏向：

- 维护几何连续性
- 维护曲线/等值线的自然延展
- 更适合 non-texture inpainting

这和我们当前的目标高度一致：

- 我们更想要 smooth skin base
- 而不是 texture synthesis

---

## 对当前任务的适配判断

### 适合的点

1. hole 区域本质上是一个小范围缺失区
2. 周围是面部皮肤这种低频、连续、非纹理主导区域
3. 我们的评价重点是：
   - 渐变自然
   - 颜色连续
   - 不出现错误结构

这些都更接近：

- 曲率正则
- 平滑延拓
- elastica prior

### 不适合期待的点

这类方法不该被期待去：

- 恢复毛孔细节
- 补出真实嘴部结构
- 自动产生高频纹理

所以它更像：

- 高质量 `filled_base` 生成器

而不是：

- 最终视觉内容生成器

---

## 建议的实验定位

不要直接替换现有 `exemplar_skinfill_only` 或 PDE 主线。

建议新开一条干净实验线：

- `0506_image_editing/elastica_skinfill_only/`

只做：

- 输入：`masked_rgb`, `hole_mask`
- 输出：`filled_base`, `panel`

不做：

- ROI paste
- poisson
- talking-face 整体链路接入

---

## 最小实现思路

第一版不要直接追论文里最复杂的数值求解。

建议做一个“工程化、可快速验证”的近似版本，按三层逻辑实现：

### Step 1. 低频底色初始化

先对 hole 周围 ring 做二次曲面拟合，得到一个平滑初始底色：

- 作用：提供正确的大尺度亮度渐变
- 这一点和当前 `v10 smoother` 的 base fill 类似

输出：

- `base_fill`

### Step 2. 曲率约束平滑更新

在 hole 内做迭代更新，目标不是拷贝 patch，而是最小化一种“平滑 + 曲率连续”的能量。

可以先从更容易实现的近似开始：

- 一阶项：保持与边界色调一致
- 二阶项：限制 Laplacian 变化
- 曲率项：鼓励等值线平滑延拓

工程上可先用：

- biharmonic / curvature-guided smoothing
- 或 PDE 迭代近似 elastica regularization

第一版不需要追求严格论文复现，先抓住核心行为：

- hole 内颜色场平滑
- 中心不出现平块突变
- 边缘与外部皮肤连续

### Step 3. 中心区额外柔化

hole 中心由于离边界最远，最容易出现数值不稳定或台阶感。

所以最终输出前，可以加一个：

- only-inside-hole 的中心加权平滑

目的不是磨平所有渐变，而是：

- 去掉局部块感
- 保留低频渐变

---

## 与当前 exemplar v10 的关键区别

### exemplar v10

核心逻辑：

- 先做平滑底色
- 再从周围 patch 借残差
- 最后做平滑融合

优点：

- 有一定局部变化

缺点：

- 仍可能带来局部块感
- 仍依赖 source selection 的对错

### elastica 方案

核心逻辑：

- 从头把 hole 看成一个连续曲面补全问题
- 不依赖 patch 借样
- 更少受“借错颜色/借错位置”影响

优点：

- 更干净
- 更平滑
- 更贴近“只补皮肤底板”的目标

缺点：

- 纹理更少
- 数值求解更难调

---

## 第一版建议输出

为了保持目录简洁，第一版建议只保留：

- `frame000_panel.png`
- `frame031_panel.png`
- ...

和当前清理后的 `exemplar_skinfill_only` 规则一致：

- 不保存 `masked_input`
- 不保存 `hole_mask`
- 不保存 `filled_base`

除非调试确有必要。

---

## 评估标准

第一版不看“像不像真人嘴部”，只看：

1. 是否还有黑框
2. hole 内是否仍然像纯色块
3. 渐变是否平滑
4. 是否卷入不该有的深色区域
5. 是否比 `v10 smoother` 更自然

---

## 推荐推进顺序

1. 新建 `elastica_skinfill_only` 干净目录
2. 实现最小版 `ElasticaInpainter`
3. 跑固定 10 帧 panel
4. 和 `fixed10_exemplar_skinfill_only_v10_smoother` 对比
5. 如果明显更顺，再继续细调

---

## 当前结论

对于我们现在这个任务：

- `cam01-12` 这篇方法 **有潜力**
- 而且潜力点比 exemplar 更贴目标

但正确的推进方式不是“直接替换主线”，而是：

- 单开一条干净实验线
- 先做最小 curvature/elastica 版本
- 用固定 10 帧 panel 做直接比较
