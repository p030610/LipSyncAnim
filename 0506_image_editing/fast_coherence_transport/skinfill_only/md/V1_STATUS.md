# V1 Status

## 1. 当前版本定义
`v1` 指当前这版更贴论文流程的 coherence transport skin fill：

- 输入：
  - `masked_rgb`
  - `hole_mask`
- 输出：
  - `filled_base`
- 范围：
  - 只做 skin fill
  - 不接 Poisson
  - 不接 paste

## 2. V1 对应结果目录
- 固定 10 张输出：
  [fixed10_fast_image_inpainting_based_on_coherence_transport_paperlike](/home/ser/Wav2vec2.0/0506_image_editing/fast_image_inpainting_based_on_coherence_transport_skinfill_only/outputs/fixed10_fast_image_inpainting_based_on_coherence_transport_paperlike:1)

代表帧：
- [frame000_panel.png](/home/ser/Wav2vec2.0/0506_image_editing/fast_image_inpainting_based_on_coherence_transport_skinfill_only/outputs/fixed10_fast_image_inpainting_based_on_coherence_transport_paperlike/frame000_panel.png:1)
- [frame154_panel.png](/home/ser/Wav2vec2.0/0506_image_editing/fast_image_inpainting_based_on_coherence_transport_skinfill_only/outputs/fixed10_fast_image_inpainting_based_on_coherence_transport_paperlike/frame154_panel.png:1)
- [frame277_panel.png](/home/ser/Wav2vec2.0/0506_image_editing/fast_image_inpainting_based_on_coherence_transport_skinfill_only/outputs/fixed10_fast_image_inpainting_based_on_coherence_transport_paperlike/frame277_panel.png:1)

## 3. V1 实现逻辑
这版尽量贴近用户确认过的论文流程：

1. 输入 `original image I` 与 `hole mask D`
2. 用 `distance transform` 得到从边界向内的填充顺序
3. hole 内不再用“安全底色主导最终结果”
4. 用平滑后的 guide image 估计 `structure tensor`
5. 得到 `coherence direction / isophote-like direction`
6. 对每个待填点：
   - 只看当前已知/已填邻域
   - 距离近的权重大
   - 更沿 coherence direction 的样本权重大
   - 偏离方向的样本指数衰减
7. 加权平均得到当前像素颜色
8. 最后只做很轻的边界收尾

## 4. 当前代码位置
- 主实现：
  [coherence_transport_inpainter.py](/home/ser/Wav2vec2.0/0506_image_editing/fast_image_inpainting_based_on_coherence_transport_skinfill_only/code/coherence_transport_inpainter.py:1)
- 固定 10 张运行脚本：
  [run_fixed10_experiment.py](/home/ser/Wav2vec2.0/0506_image_editing/fast_image_inpainting_based_on_coherence_transport_skinfill_only/code/run_fixed10_experiment.py:1)

## 5. 当前判断
`v1` 是这条论文线目前最值得保留的第一个有效版本。

优点：
- 比前一版更贴论文
- 边界向中心的传播感更明确
- 整体效果明显比 `cam01_12` 更有潜力
- 一些帧上轮廓与皮肤走势更自然

已知问题：
- 某些帧会明显受鼻子附近颜色影响
- 局部深色趋势会被 transport 带进 hole
- 说明 coherence direction 与候选样本约束还不够干净

## 6. 对 V2 的直接启发
`v2` 不应推翻 `v1`，而应在 `v1` 上做有针对性的约束加强。

最明确的问题方向：
- 抑制鼻翼/鼻下深色对 hole 的污染
- 限制过强的向上/向鼻方向颜色传播
- 保留当前已经出现的“更自然轮廓延展”优势

## 7. 约束
后续如果继续调这条论文线：
- `v1` 结果目录不覆盖
- 新尝试单独起 `v2` 结果目录
- 仍然只看 `filled_base`
- 不提前混入 Poisson
