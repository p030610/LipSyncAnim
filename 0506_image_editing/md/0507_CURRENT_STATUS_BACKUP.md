# 0507 Current Status Backup

这份文档用于备份 `0506_image_editing` 到 2026-05-07 当前已经确认的工作结论。

## 1. 当前已经确定的主结论

当前 `0506_image_editing` 里，hole 修复阶段已经选定方法：

- 使用 `SECOND_COLUMN_PDE_PREFILL_METHOD`
- 5 栏主流程必须使用与 `SECOND_COLUMN_PDE_PREFILL_METHOD` 同源的 prefill

也就是：

- 从 `masked` 图和 `hole_mask` 出发
- 先做 PDE-based hole prefill
- 目标仅限于得到合理的 skin-colored base
- 不把这一步当作 mouth content generation

当前不再以这些方向为主：

- 简单中值硬填洞
- 过于强调“平滑均匀”的 soft skin fill 版本
- 把 hole fill 单独当成最终可见结果

## 2. 当前选定的方法定位

这条方法的系统角色是：

- `masked` 图中的黑洞修复预处理

不是：

- 最终嘴部生成器
- 最终可直接交付的人脸结果

正确理解应当是：

1. 输入 `masked` + `hole_mask`
2. 输出 `pde_filled_hole`
3. 再把 ROI paste 上去
4. 再做 Poisson / blending

## 3. 当前主要参考文档

当前最重要的几个文档已经整理到本目录：

- [SECOND_COLUMN_PDE_PREFILL_METHOD.md](/home/ser/Wav2vec2.0/0506_image_editing/md/SECOND_COLUMN_PDE_PREFILL_METHOD.md:1)
- [IMAGE_INPAINTING_PAPER_EVALUATION.md](/home/ser/Wav2vec2.0/0506_image_editing/md/IMAGE_INPAINTING_PAPER_EVALUATION.md:1)
- [METHOD_FLOW_COMPARISON.md](/home/ser/Wav2vec2.0/0506_image_editing/md/METHOD_FLOW_COMPARISON.md:1)

它们分别记录：

- 当前最终选定的方法是什么
- 论文方法在本任务中的可行性评价
- Method A / Method B 的流程对比

## 4. 当前主要代码入口

当前相关代码入口如下：

- [render_latest_method.py](/home/ser/Wav2vec2.0/0506_image_editing/render_latest_method.py:1)
- [pde_inpainter.py](/home/ser/Wav2vec2.0/0506_image_editing/pde_inpainter.py:1)
- [bertalmio_pde_inpaint_demo.py](/home/ser/Wav2vec2.0/0506_image_editing/bertalmio_pde_inpaint_demo.py:1)

其中：

- `render_latest_method.py`
  - 当前唯一认可的 paste / poisson 主流程入口
  - 里面 `prefill_hole_with_pde_inpaint(...)` 必须和 second-column 版本保持一致
- `pde_inpainter.py`
  - 当前保留为独立 PDE 类实现参考
  - 不能默认替代 second-column 主线 prefill
- `bertalmio_pde_inpaint_demo.py`
  - 保留为独立实验脚本
  - 不是当前主线入口

## 5. 当前最有效的观察结果

目前最有效的结果不是单独看 `filled_base`，而是最初在整条链里观察到的第 2 栏：

- [pde_prefill_try_frame154/frame154_prefill_gt_outer_edge.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_try_frame154/frame154_prefill_gt_outer_edge.png:1)

这里第 2 栏：

- `pde_filled_hole`

表现出当前最符合目标的 hole 修复效果。

## 6. 当前批量验证结果

已经对固定 10 帧做了 “只看第 2 栏 PDE prefill” 的批量验证：

- [pde_prefill_secondcol_fixed10](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10:1)

代表帧包括：

- [frame000_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame000_secondcol_prefill.png:1)
- [frame092_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame092_secondcol_prefill.png:1)
- [frame154_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame154_secondcol_prefill.png:1)
- [frame215_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame215_secondcol_prefill.png:1)
- [frame246_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame246_secondcol_prefill.png:1)
- [frame277_secondcol_prefill.png](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10/frame277_secondcol_prefill.png:1)

当前观察结论：

- 这条方法在多帧上是稳定的
- 它确实能把黑洞修复成连续、合理的皮肤底色
- 它明显比后续更 soft 的尝试版本更有效

同时，已经完成与这套第 2 栏方法严格一致的 5 栏主流程批量结果：

- [fixed10_pde_prefill_poisson_5panel_matched](/home/ser/Wav2vec2.0/0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched:1)

这才是当前认可的完整流程结果目录。

## 7. 当前保留的理解

当前必须记住的一点：

- 这个方法之所以有效，不是因为它生成了嘴部内容
- 而是因为它把黑洞从极端异常值变成了一个更合理的 skin-colored base

它的价值在于：

- 抗黑洞污染
- 改善后续 paste 的底板
- 降低后续边界融合压力

## 8. 当前不建议混淆的内容

后续如果重新接手，注意不要混淆下面几件事：

1. `SECOND_COLUMN_PDE_PREFILL_METHOD`
   - 当前主线
2. `skin_fill_preset`
   - 做过，但不是当前优先版本
3. `bertalmio_pde_inpaint_demo.py`
   - 独立实验，不是主流程
4. `pde_inpainter.py` 的其他参数版本
   - 可参考，但不能默认拿来替代 second-column 主线
5. 旧的 `gt_outer_edge` 命名
   - 现在这个名字已经不准确
   - 当前那条分支里实际做的是 PDE prefill，不是旧版 median prefill

必须额外记住：

- 以前曾经出现过 “5 栏流程用的是另一套 PDE，实现上和 second-column 不同” 的问题
- 以后不要再混
- 现在只认 `fixed10_pde_prefill_poisson_5panel_matched`

## 9. 标准运行逻辑

### 9.1 只看 second-column PDE prefill

当前认定的验证目录：

- [pde_prefill_secondcol_fixed10](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10:1)

### 9.2 看完整 5 栏主流程

当前认定的验证目录：

- [fixed10_pde_prefill_poisson_5panel_matched](/home/ser/Wav2vec2.0/0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched:1)

标准运行命令：

```bash
cd /home/ser/Wav2vec2.0
python 0506_image_editing/render_latest_method.py \
  --prefill-mode gt_outer_edge \
  --out-dir 0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched \
  --frame-idx 0 31 62 92 123 154 185 215 246 277
```

## 10. 建议的下次接手顺序

如果下次重新接手 `0506_image_editing`，建议按这个顺序恢复：

1. [0507_CURRENT_STATUS_BACKUP.md](/home/ser/Wav2vec2.0/0506_image_editing/md/0507_CURRENT_STATUS_BACKUP.md:1)
2. [SECOND_COLUMN_PDE_PREFILL_METHOD.md](/home/ser/Wav2vec2.0/0506_image_editing/md/SECOND_COLUMN_PDE_PREFILL_METHOD.md:1)
3. [IMAGE_INPAINTING_PAPER_EVALUATION.md](/home/ser/Wav2vec2.0/0506_image_editing/md/IMAGE_INPAINTING_PAPER_EVALUATION.md:1)
4. [pde_prefill_secondcol_fixed10](/home/ser/Wav2vec2.0/0506_image_editing/outputs/pde_prefill_secondcol_fixed10:1)
5. [fixed10_pde_prefill_poisson_5panel_matched](/home/ser/Wav2vec2.0/0506_image_editing/outputs/fixed10_pde_prefill_poisson_5panel_matched:1)
6. 再看代码：
   - [render_latest_method.py](/home/ser/Wav2vec2.0/0506_image_editing/render_latest_method.py:1)
   - [pde_inpainter.py](/home/ser/Wav2vec2.0/0506_image_editing/pde_inpainter.py:1)

## 11. 一句话压缩记忆

当前 `0506_image_editing` 已经决定：

- hole 修复阶段就用第 2 栏 PDE prefill 方法
- 目标是修复合理皮肤底色
- 不把这一步当作内容生成
- 固定 10 帧 second-column 和 matched 5 栏两套结果都已落盘
- 后续严禁再混用其他 PDE 版本
