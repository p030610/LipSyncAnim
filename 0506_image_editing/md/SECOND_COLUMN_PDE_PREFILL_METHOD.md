# Second-Column PDE Prefill Method

这份文档记录当前在 `0506_image_editing` 里表现最稳定、最符合“只修复 hole 的合理皮肤底色”目标的方法。

这里说的“Second-Column”指的是：

- [pde_prefill_try_frame154/frame154_prefill_gt_outer_edge.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_try_frame154/frame154_prefill_gt_outer_edge.png:1)

中的第 2 栏：

- `pde_filled_hole`

它不是最终结果，不是 mouth content generation。
它只是：

- 把 `masked` 图中的黑洞先变成一个自然得多的 skin-colored base

---

## 1. 这个方法到底是什么

它本质上是：

- 用一个 PDE-based inpainting 过程
- 在 `hole_mask` 内传播周围皮肤的低频颜色和连续性
- 目标不是恢复嘴
- 目标是消灭纯黑洞，并得到一个可用于后续 paste 的底板

所以它最准确的定位是：

- `hole repair / skin base prefill`

不是：

- face generation
- mouth synthesis
- texture reconstruction

---

## 2. 为什么它看起来“神奇”

它看起来有效，不是因为它凭空生成了内容，而是因为它同时做对了几件事：

1. 输入是 `masked` 图，不是 `original`
   - 它直接面对真实的黑洞问题
2. 先轻微平滑
   - 降低了黑洞边界附近梯度噪声
3. 用 hole 周围 ring 的皮肤颜色初始化洞内
   - 所以起点已经是接近肤色的，不是纯黑
4. 再做 PDE 传播
   - 让洞内的颜色变化更连续
5. 每隔一段时间插 diffusion
   - 避免结果过于碎或数值不稳

因此它的实际效果不是“重建结构”，而是：

- 从一个极端异常值的黑洞
- 变成一个连续、合理、不会强烈污染后续融合的肤色区域

---

## 3. 当前实现在哪

当前主实现代码在：

- [render_latest_method.py](/home/ser/Wav2vec2.0/0506_image_editing/render_latest_method.py:242)

关键函数是：

- `pre_smooth_for_pde(...)`
- `initialize_hole_for_pde(...)`
- `pde_inpaint_step(...)`
- `diffuse_step(...)`
- `prefill_hole_with_pde_inpaint(...)`

其中真正对外起作用、且当前必须认定为主线的，是：

- `prefill_hole_with_pde_inpaint(masked_rgb, hole_mask)`

位置：

- [render_latest_method.py](/home/ser/Wav2vec2.0/0506_image_editing/render_latest_method.py:324)

---

## 4. 当前方法流程

### Step 1. 输入

输入只有两个核心量：

- `masked_rgb`
- `hole_mask`

这里的 `hole_mask` 是嘴部黑洞区域。

### Step 2. 全局轻微平滑

先对 `masked_rgb` 做一次很轻的 Gaussian blur：

- `sigma = 0.8`

作用：

- 降低边界噪声
- 让后面梯度和拉普拉斯更稳定

函数：

- `pre_smooth_for_pde(...)`

### Step 3. 初始化洞内颜色

对 `hole_mask` 外围做一个 `outer=10` 的 ring：

- `ring = Dilate(mask, 10) AND NOT mask`

从这个 ring 里取平均颜色：

- `fill_color = image[ring].mean(axis=0)`

然后把洞内先全部填成这个颜色：

- `out[mask] = fill_color`

这一步非常关键。

因为它意味着：

- PDE 不是从“纯黑洞”开始
- 而是从“已经接近周围皮肤均值”的底色开始

函数：

- `initialize_hole_for_pde(...)`

### Step 4. PDE 传播

每次迭代对每个通道做：

1. 计算拉普拉斯 `L`
2. 计算图像梯度 `(Ix, Iy)`
3. 构造等照度线方向 `(-Iy, Ix)`
4. 计算 `grad(L)` 在这个方向上的传播项
5. 只在 `hole_mask` 内更新

更新形式当前是：

- `I = I + dt * beta`

其中代码里 `beta` 还乘了梯度模值：

- `beta = (lx * nx + ly * ny) * grad_norm`

函数：

- `pde_inpaint_step(...)`

### Step 5. 周期性 diffusion

每隔 `15` 步，执行 `2` 次 diffusion。

当前 diffusion 不是严格论文版各向异性扩散，而是一个简化版：

- 只在 `mask` 和它附近窄 band 内做轻微 Gaussian diffusion

作用：

- 稳定数值
- 避免洞内出现过碎的局部变化
- 保持颜色更平顺

函数：

- `diffuse_step(...)`

### Step 6. 输出

最后输出的是：

- `healed`

也就是一个 `uint8` 的 `filled_base`。

它应被理解为：

- healed skin canvas

不是：

- final face

---

## 5. 当前固定参数

这条“第 2 栏方法”当前实际参数是：

- `iterations = 3000`
- `dt = 0.1`
- `inpaint_steps = 15`
- `diffuse_steps = 2`
- `diffuse_every = 15`
- `pre_smooth sigma = 0.8`
- `ring outer = 10`

这些参数来自当前主线实现：

- `prefill_hole_with_pde_inpaint(...)`

注意：

- 这里记录的是当前已经验证通过的参数
- 后续不要再把 `pde_inpainter.py` 里的其他 preset 或 demo 参数混进这个流程
- 只要目标还是“second-column PDE prefill”，就必须认这套参数

---

## 6. 为什么它比后面一些尝试更好

后面我做过一些更“soft”的版本，反而没有这版稳定。

目前看这版更好的原因是：

1. 它没有过度追求“纯平滑”
   - 所以不会太快塌成一块过于死板的均匀色块
2. 它的初始化很简单，但方向对
   - 直接从周围皮肤平均色起步
3. 它 diffusion 不算太重
   - 所以保留了足够的低频面部明暗趋势
4. 它 PDE 传播时间够长
   - 能把黑洞从异常值慢慢拉回到连续区域里

换句话说，这版的平衡点比较好：

- 既没有真的去生成嘴内容
- 也没有把 skin fill 做得过于“塑料平”

---

## 7. 这个方法最适合的用途

它最适合做：

- Method B 的 prefill base
- ROI paste 前的 hole healing
- 防止黑洞污染后续融合

它不适合单独做：

- 最终显示结果
- 嘴唇内容恢复
- 牙齿、口腔结构生成

所以正确用法是：

1. `masked` + `hole_mask`
2. 得到 `pde_filled_hole`
3. 再把 predicted ROI paste 上去
4. 再做局部 Poisson / blending

---

## 8. 当前验证结果

单帧代表图：

- [pde_prefill_try_frame154/frame154_prefill_gt_outer_edge.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_try_frame154/frame154_prefill_gt_outer_edge.png:1)

只看第 2 栏的批量验证：

- [pde_prefill_secondcol_fixed10](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10:1)

代表帧：

- [frame000_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame000_secondcol_prefill.png:1)
- [frame092_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame092_secondcol_prefill.png:1)
- [frame154_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame154_secondcol_prefill.png:1)
- [frame215_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame215_secondcol_prefill.png:1)
- [frame246_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame246_secondcol_prefill.png:1)
- [frame277_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame277_secondcol_prefill.png:1)

当前观察结论是：

- 它在多帧上是稳定的
- 对“合理皮肤底色修复”这个目标是成立的
- 它明显优于简单中值硬填洞
- 也优于我后面做的一些过度平滑版本

## 9. 现在唯一允许的 5 栏主流程

当前已经锁定的 5 栏主流程是：

1. `gt`
2. `pde_filled_hole`
3. `paste`
4. `masked range`
5. `poisson`

并且第 2 栏必须和：

- [pde_prefill_secondcol_fixed10](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10:1)

中的同帧结果属于同一种 PDE prefill 方法。

当前正确的 5 栏批量结果目录是：

- [fixed10_pde_prefill_poisson_5panel_matched](/home/ser/Wav2vec2.0/0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched:1)

代表帧：

- [frame000_prefill_gt_outer_edge.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched/frame000_prefill_gt_outer_edge.png:1)
- [frame154_prefill_gt_outer_edge.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched/frame154_prefill_gt_outer_edge.png:1)
- [frame277_prefill_gt_outer_edge.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched/frame277_prefill_gt_outer_edge.png:1)

## 10. 标准运行方式

如果只是生成 5 栏固定 10 帧结果，当前唯一标准命令是：

```bash
cd /home/ser/Wav2vec2.0
python 0506_image_editing/render_latest_method.py \
  --prefill-mode gt_outer_edge \
  --out-dir 0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched \
  --frame-idx 0 31 62 92 123 154 185 215 246 277
```

如果只是单独检查第 2 栏 PDE prefill，本项目当前认定的结果目录是：

- [pde_prefill_secondcol_fixed10](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10:1)

## 11. 禁止混用规则

后续工作时，必须遵守下面规则：

1. 不要把 `pde_inpainter.py` 的其他 preset 输出当作 second-column 主线。
2. 不要把 `bertalmio_pde_inpaint_demo.py` 的结果混进主流程判断。
3. 不要再用“这个 PDE 看起来差不多”来替代 second-column 版本。
4. 只要是 5 栏主流程，第 2 栏必须和 `pde_prefill_secondcol_fixed10` 同源。
5. 如果将来修改 `prefill_hole_with_pde_inpaint(...)`，必须重新验证：
   - 单独 second-column 固定 10 帧
   - 5 栏 matched 固定 10 帧

## 12. 一句话结论

当前 `0506_image_editing` 里，真正锁定的方法不是“任意 PDE prefill”，而是：

- `prefill_hole_with_pde_inpaint(...)` 这套 second-column PDE 版本
- 再接 `paste + poisson`

---

## 9. 一句话结论

这个“神奇方法”其实不是在生成内容。

它真正有效的点是：

- `周围皮肤均值初始化 + PDE 连续性传播 + 轻量 diffusion 稳定`

最终得到一个：

- 自然得多的 skin-colored hole prefill

它最适合当：

- mouth ROI paste 之前的 healed base。
