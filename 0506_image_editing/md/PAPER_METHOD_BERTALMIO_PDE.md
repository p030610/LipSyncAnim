# Paper Method Backup: Bertalmio PDE Inpainting

当前 `0506_image_editing` 已选定的方法，来自：

- `Image Inapinting.pdf`
- Bertalmio, Sapiro, Caselles, Ballester 的 PDE / isophote-based inpainting 思路

## 1. 方法类别

这是：

- PDE-based inpainting
- isophote propagation
- diffusion-interleaved filling

不是：

- patch matching
- exemplar copy-paste
- texture synthesis first

## 2. 当前项目里的角色

在当前项目里，这个方法只负责：

- `hole_mask` 内的 skin-colored base repair

不负责：

- 生成嘴内容
- 生成 teeth / inner mouth
- 输出最终 face

所以它的定位是：

- `prefill base`
- `healed skin canvas`

## 3. 当前实际使用逻辑

当前锁定使用的逻辑是：

1. 输入：
   - `masked_rgb`
   - `hole_mask`
2. 对 `masked_rgb` 做轻微平滑
3. 用 `hole_mask` 外围 ring 的平均颜色初始化洞内
4. 在 `hole_mask` 内做 PDE 传播
5. 每隔固定步数穿插 diffusion
6. 输出 `pde_filled_hole`
7. 再用于：
   - ROI paste
   - masked range
   - poisson

## 4. 当前为什么选它

选它不是因为它能生成内容，而是因为它对我们的目标更贴合：

- 把黑洞从极端异常值拉回到合理皮肤底色
- 让后续 paste 不被纯黑污染
- 给 Poisson 一个更正常的底板

## 5. 当前认可的结果目录

只看 second-column prefill：

- [pde_prefill_secondcol_fixed10](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10:1)

看完整 5 栏主流程：

- [fixed10_pde_prefill_poisson_5panel_matched](/home/ser/Wav2vec2.0/0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched:1)

## 6. 当前结论

对于“只把 hole 修复成合理皮肤底色”这个目标，Bertalmio 这条 PDE 方法当前是主线。
