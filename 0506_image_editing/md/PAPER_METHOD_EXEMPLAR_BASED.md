# Paper Method Backup: Exemplar-Based Inpainting

参考 paper：

- [Microsoft Research entry](https://www.microsoft.com/en-us/research/publication/region-filling-and-object-removal-by-exemplar-based-image-inpainting/)
- 本地文件：
  - `/home/ser/Wav2vec2.0/0506_image_editing/paper/Region_filling_and_object_removal_by_exemplar-based_image_inpainting.pdf`

作者：

- Criminisi
- Perez
- Toyama

## 1. 方法类别

这是：

- exemplar-based image inpainting
- patch-based region filling
- best-first fill order

不是：

- 纯 PDE 传播
- 纯 diffusion fill

## 2. 核心机制

这篇方法的关键不是“逐像素 PDE 更新”，而是：

1. 在 hole 边界上定义待填 patch
2. 给每个边界 patch 计算 priority
   - `P(p) = C(p) D(p)`
3. 先填 priority 最高的 patch
4. 在 source region 里找最匹配的 exemplar patch
5. 把最佳 patch 的像素直接拷贝到 hole 中
6. 更新 confidence
7. 继续直到 hole 填满

其中：

- `C(p)` 是 confidence term
- `D(p)` 是 data term
- `D(p)` 用 isophote hitting the front 来提高结构延续方向的优先级

所以这个方法虽然也用了 isophote 概念，但它本质上是：

- “先决定填哪里”
- “再从 source 里拷 patch 过来”

而不是 PDE 那种：

- “直接在洞内连续传播数值”

## 3. 它擅长什么

这类方法更擅长：

- 较大区域 object removal
- 纹理和结构同时填充
- 重复纹理
- 从图像中已有区域直接复制合理局部内容

它的优势通常体现在：

- 有足够 source patch 可借
- 图像里有可复制的纹理/结构
- 目标是视觉上 plausible 的区域修补

## 4. 如果只用于 hole 修复成皮肤色，会怎样

如果目标不是内容生成，只是：

- 把嘴部黑洞修成一个合理肤色底板

那 exemplar-based 方法和 PDE 方法的目标不完全一样。

它不会天然只生成“低频皮肤底色”，而更倾向于：

- 从 surrounding source 中拷贝某些实际 patch

这意味着它可能会：

- 拷到带嘴边结构的 patch
- 拷到 chin shadow / philtrum / lip-edge 纹理
- 产生 patch-like block transfer

换句话说，它更容易“带入内容痕迹”。

## 5. 如果要把它用在当前任务里，需要额外约束

如果后续真要试这篇方法，但仍然坚持：

- 只做 skin-color hole repair

那必须额外加限制，例如：

1. source region 不能是整张图随便搜
2. 应尽量限制为：
   - hole 周围的 skin-only 区域
   - 避开 lips / teeth / nostril / strong shadow
3. patch size 不能太大
4. 填完后可能还需要：
   - 平滑
   - 颜色统一
   - 或后续再接 ROI

否则它很容易从“修肤色底板”变成“拷局部内容”

## 6. 当前在本项目中的预判

如果严格限定目标是：

- hole 修复成合理皮肤色

那么 exemplar-based 方法在当前任务里：

- 不是天然最顺手的方法
- 但可以作为一个值得测试的替代线

它更像是：

- 通过 patch copy 获得 plausible skin texture

而不是：

- 通过 PDE 得到平顺连续的 skin base

## 7. 当前结论

这篇方法和当前主线最大的区别是：

- 当前主线更偏“连续性传播”
- 这篇 exemplar 方法更偏“patch 借样本”

所以如果只盯着“hole 修成皮肤底色”，它可能：

- 纹理更真实
- 但更容易引入不该出现的局部内容痕迹
