# 0513 Locked-Range Coherence Transport Video Method

这份文档记录 2026-05-13 最后确认到的视频生成流程。

当前最终方法一句话：

- `P8_101` 原始脸部视频底图
- `P1_033` 音频驱动得到的 roionly `pred_roi.npy`
- 用 coherence transport 修补 masked mouth hole 成 skin-colored base
- 只把预测 ROI 的 locked lip range 贴回去
- 只在 locked range 边缘做窄带 Poisson
- 最后 mux 回 `P1_033.wav`

最终可交付产物：

- `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/outputs/v3_video_lockedrange_roi_poisson_s110_o6_i2/P8_101_lockedrange_roi_poisson_s110_o6_i2_with_audio.mp4`

视频元数据已经确认：

- resolution: `192x192`
- frames: `278`
- fps: `29.97`
- duration: `9.275943s`
- video codec: `h264`
- audio codec: `aac`

## 1. 关键输入

基础视频和音频：

- base video id: `P8_101`
- driving audio: `/home/ser/Wav2vec2.0/data/raw/audio/P1_16khz/P1_033.wav`
- masked/original frames root: `/home/ser/Wav2vec2.0/data/processed/masked_landmark/P8_101`
- mask coordinates root: `/home/ser/Wav2vec2.0/mask_coordinates`

上游 roionly 结果：

- pred ROI:
  `/home/ser/Wav2vec2.0/0409_roionly_quality_plus/compare_ref144_vs_ref192/P8_101_from_P1_33/ref144_out144/P8_101_roionly/pred_roi.npy`
- geometry81:
  `/home/ser/Wav2vec2.0/0409_roionly_quality_plus/fresh_compare_for_user/P8_101_from_P1_33/pred_geometry81_sequence.npy`

固定 10 帧验证集：

- `0 31 62 92 123 154 185 215 246 277`

说明：

- 固定 10 帧只用于快速肉眼比较 panel。
- 最终视频使用完整 `pred_roi.npy` 序列，共 `278` 帧。

## 2. 最终代码入口

最终视频脚本：

- `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/code/render_video_o6_i2.py`

coherence transport skin fill 实现：

- `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/skinfill_only/code/coherence_transport_inpainter.py`

最终输出目录：

- `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/outputs/v3_video_lockedrange_roi_poisson_s110_o6_i2`

最终 summary：

- `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/outputs/v3_video_lockedrange_roi_poisson_s110_o6_i2/summary.json`

## 3. 目录约定

2026-05-13 19:06 本机曾创建过一批旧长名字 symlink，指向新的短目录。

当前提交版代码已经改为直接使用短目录，例如：

- `fast_coherence_transport/skinfill_only`
- `fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2`

注意：

- 实际工作目录以 `fast_coherence_transport/*` 为准。

## 4. 完整处理流程

### 4.1 读取每帧底图

每一帧读取两张图：

- `masked_rgb_full`: 来自 `data/processed/masked_landmark/P8_101/masked`
- `original_rgb_full`: 来自 `data/processed/masked_landmark/P8_101/original`

帧号通过 `parse_masked_frame_idx()` 从文件名里解析，支持：

- `crop_fNNN`
- `frameNNN`

`mask_coordinates` 提供当前帧对应的 mouth ROI box。

### 4.2 提取 mouth hole mask

函数：

- `extract_precise_hole_mask(masked_rgb, roi_xywh)`

核心逻辑：

1. 在 mouth ROI 周围扩一个局部 crop。
2. 找黑洞区域：
   - `core_dark`: RGB 三通道都 `<= 8`
   - `soft_dark`: gray `<= 28`
3. 取最大连通域。
4. 对 core component 做小范围 dilation，并限制在 soft dark 区域。
5. 要求 component 与原始 mouth ROI 有交集。
6. 回写成整帧大小的 bool mask。

随后统一到视频分辨率：

1. resize image 到 `192x192`
2. resize hole mask 到 `192x192`
3. `expand_hole_mask_for_fill(iterations=2)`
4. `refine_hole_mask_contour()`
   - close
   - open
   - largest component

这个 mask 是后续 skin fill 和 ROI placement 的共同基准。

### 4.3 Coherence transport skin fill

目标：

- 不生成嘴部内容。
- 只把黑洞变成合理的 skin-colored base。
- 给后续 ROI paste 和 Poisson 一个不被黑洞污染的底板。

实现类：

- `CoherenceTransportInpainter`

默认关键参数：

- `sigma_image = 1.1`
- `sigma_tensor = 2.4`
- `search_radius = 7`
- `distance_sigma = 3.2`
- `direction_sigma = 1.25`
- `fallback_radius = 10`
- `boundary_blend_px = 3.0`
- `edge_ring_width = 10`
- `dark_sample_ratio = 0.91`
- `dark_sample_softness = 0.06`
- `filled_sample_decay = 0.42`
- `upper_sample_penalty = 0.36`

内部流程：

1. 用 nearest known pixel 临时填 hole，得到 guide image。
2. 对 guide image 做 Gaussian blur。
3. 用 Sobel 计算灰度梯度。
4. 由 structure tensor 得到局部 coherence field。
5. 使用 isophote-like direction 作为 transport 方向。
6. 用 distance transform 按 boundary -> center 的顺序填 hole。
7. 每个待填点只看已知或已填邻域。
8. 样本权重由这些因素共同决定：
   - 距离越近权重越高
   - 越沿 coherence direction 权重越高
   - coherence 越强权重越高
   - 太暗的样本被 `dark_sample_gate` 抑制
   - 原始已知点权重大于后续填出来的点
   - 上方样本额外惩罚，降低鼻下/鼻翼暗色污染
9. 如果局部没有可用样本，进入 fallback local average。
10. 最后做轻量边界 finalize：
    - 边界带向 nearest outer skin 拉回
    - deep inner 轻微平滑

输出：

- `filled_base`

### 4.4 构造 edited base

`filled_base` 只回写 hole 区域：

```python
edited_base = original_rgb.copy()
edited_base[hole_mask] = filled_base[hole_mask]
```

含义：

- hole 外保持原始 `P8_101`。
- hole 内使用 coherence transport 修补皮肤底色。
- 这一步得到后续 paste 的基础画布。

### 4.5 准备 pred ROI

每帧读取：

```python
pred_roi = pred_roi_seq[frame_idx]
roi_mask = pred_roi.max(axis=2) > 12
```

先对 ROI 做上下裁剪：

- `top = 3`
- `bottom = 3`

然后根据 hole bbox 对 ROI 做 fit-scale：

```python
scale = min(hole_h / roi_h, hole_w / roi_w)
```

resize 规则：

- ROI image: bicubic
- ROI mask: nearest

放置规则：

- ROI bbox center 对齐 hole bbox center。

这里得到的是一个完整的 `roi_paste`，但最终不会全贴。

### 4.6 生成 locked range

locked range 由 `geometry81` 的前 40 个点生成：

```python
points40 = geom81[frame_idx, :80].reshape(40, 2)
```

使用的 outer lip point 顺序：

```python
OUTER_LIP_ORDER = [0, 4, 5, 6, 20, 7, 17, 15, 19, 12, 3, 30, 37, 33, 35, 25, 38, 24, 23, 22]
```

关键处理：

1. 把 geometry points 归一映射到 ROI canvas。
2. 使用 outer lip contour 生成 polygon。
3. point `0` 用 line `4-22` 做镜像修正：
   - `reflect_point_across_line(canvas_pts[0], canvas_pts[4], canvas_pts[22])`
4. 以 polygon center 放大：
   - `SCALE = 1.10`
5. 填充 polygon 得到 `locked_mask_full`。
6. 按 ROI trim box 裁剪。
7. resize 到 scaled ROI 大小。
8. 按 hole bbox center 放到 `192x192` 画布上，得到 `placed_locked_mask`。

这个 locked range 是最终真正允许贴 ROI 的区域。

### 4.7 Locked-range paste

最终不是整块 ROI paste，而是只贴 locked range：

```python
lockedrange_paste = edited_base.copy()
lockedrange_paste[placed_locked_mask] = roi_paste[placed_locked_mask]
```

意义：

- 保留预测嘴部主体。
- 限制 ROI 皮肤区、边缘异常、外扩区域污染。
- 避免整块 pred ROI 把脸部周边带乱。

### 4.8 Edge-band Poisson

最后只对 placed locked range 的边缘带做 Poisson。

最终版参数：

- `inner_px = 2`
- `outer_px = 6`

也就是目录名里的 `o6_i2`。

mask 逻辑：

```python
inner_band = mask & (distance_inside <= 2)
outer_band = (~mask) & (distance_outside <= 6)
poisson_mask = inner_band | outer_band
```

Poisson 定义：

- `source = edited_base`
- `target = lockedrange_paste`
- `mask = edge band around placed locked-range`
- solver: scipy sparse `lsqr`
- per-channel solve

注意：

- 旧版 `outer=10 inner=2` 融合范围更大。
- 最后改成 `outer=6 inner=2` 是为了减小 Poisson 对周围脸皮的影响。

### 4.9 写视频和 mux 音频

每帧输出：

- final frame PNG:
  `outputs/v3_video_lockedrange_roi_poisson_s110_o6_i2/frames/%04d.png`
- silent mp4:
  `P8_101_lockedrange_roi_poisson_s110_o6_i2_silent.mp4`

视频写入：

- OpenCV `VideoWriter`
- codec: `mp4v`
- fps: `29.97`
- size: `192x192`

音频合成：

```bash
ffmpeg -y \
  -i silent.mp4 \
  -i /home/ser/Wav2vec2.0/data/raw/audio/P1_16khz/P1_033.wav \
  -c:v libx264 \
  -pix_fmt yuv420p \
  -c:a aac \
  -shortest \
  with_audio.mp4
```

最终带音频 mp4：

- `P8_101_lockedrange_roi_poisson_s110_o6_i2_with_audio.mp4`

## 5. 复现命令

推荐从 repo root 运行：

```bash
cd /home/ser/Wav2vec2.0
/home/ser/anaconda3/envs/wav2vec/bin/python \
  0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/code/render_video_o6_i2.py
```

如果使用 conda shell：

```bash
cd /home/ser/Wav2vec2.0
conda activate /home/ser/anaconda3/envs/wav2vec
python 0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/code/render_video_o6_i2.py
```

运行前检查：

- `ffmpeg` 可用
- `cv2`, `numpy`, `PIL`, `scipy`, `tqdm` 可 import
- `pred_roi.npy` 和 `pred_geometry81_sequence.npy` 存在
- `P1_033.wav` 存在

## 6. 分支时间线

### 6.1 早期 PDE 主线

2026-05-07 的备份认为当时主线是：

- `SECOND_COLUMN_PDE_PREFILL_METHOD`
- `render_latest_method.py`
- `outputs/fixed10_pde_prefill_poisson_5panel_matched`

那一阶段的结论是：

- hole fill 只是 skin-colored prefill
- 不负责生成嘴部内容
- 价值是降低黑洞污染和后续融合压力

### 6.2 Exemplar / CAM01-12 / Elastica 尝试

之后尝试过：

- `exemplar_skinfill_only`
- `cam01_12_elastica/skinfill_only`
- `cam01_12_elastica/edge_poisson`

它们主要是在找更自然的 hole skin fill，但最后没有成为最终视频主线。

### 6.3 Coherence transport skinfill

2026-05-13 中午开始新建：

- `fast_coherence_transport/skinfill_only`

重要输出：

- `fixed10_fast_image_inpainting_based_on_coherence_transport_paperlike`
- `fixed10_fast_image_inpainting_based_on_coherence_transport_v2_edge_luma`
- `v3_fixed10_edge_luma_strict`

这一阶段确定：

- coherence transport 比之前的填洞方法更有潜力。
- 需要压制鼻下/鼻翼暗色污染。
- v3 的 edge luma strict 方向进入后续 paste/Poisson 主线。

### 6.4 ROI edge Poisson

目录：

- `fast_coherence_transport/edge_poisson`
- `fast_coherence_transport/roi_edge_poisson`

结论：

- 不再用 `hole + outer band` 的大区域定义。
- 只围绕 pasted ROI 自己的 edge ring 做 Poisson。

### 6.5 Mirror zero line 4-22 locked range preview

目录：

- `mirror_zero_line422_range_preview`

作用：

- 只做范围可视化。
- 不改主线方法。
- 不接 Poisson。

关键实验：

- `fixed10_roi_only_s110`
- `fixed10_roi_only_s120`
- `fixed10_roi_edge_s120`
- `fixed10_roi_outerlip_skin_split_s120`

这里确认了用 geometry outer lip + line 4-22 mirror 修正生成 locked range 的方向。

### 6.6 Locked-range ROI Poisson fixed 10

目录：

- `fast_coherence_transport/lockedrange_roi_poisson`

输出：

- `outputs/v3_fixed10_lockedrange_roi_poisson_s120`
- `outputs/v3_fixed10_lockedrange_roi_poisson_s110`

最终选择：

- `SCALE = 1.10`

### 6.7 完整视频分支

三个完整视频版本：

1. `lockedrange_roi_poisson_video`
   - 每帧动态底图
   - `outer=10`
   - `inner=2`
   - 2026-05-13 18:19 输出

2. `lockedrange_roi_poisson_video_fixedbase062`
   - 固定使用 frame 62 的 base
   - `outer=10`
   - `inner=2`
   - 2026-05-13 18:33 输出

3. `lockedrange_roi_poisson_video_o6_i2`
   - 每帧动态底图
   - `outer=6`
   - `inner=2`
   - 2026-05-13 19:01 输出
   - 当前最终版

## 7. 不要混淆的点

1. `filled_base` 不是最终嘴部。
   - 它只是修黑洞的皮肤底板。

2. `roi_paste` 不是最终贴回区域。
   - 最终只贴 `placed_locked_mask` 内部。

3. 最终 Poisson mask 不是整个 hole。
   - 只对 locked range 周围的 edge band 做 Poisson。

4. `outer=10 inner=2` 不是最后版。
   - 最后版是 `outer=6 inner=2`。

5. `fixedbase062` 只是对照实验。
   - 当前最终版使用每帧自己的 original/masked base。

6. 旧长目录名只是本机历史 symlink。
   - 当前提交版代码直接使用 `fast_coherence_transport/*`。

7. `0506_image_editing/` 当前在 git 中是 untracked。
   - 下次恢复上下文优先看这份文档和 `summary.json`。

## 8. 下次接手顺序

如果再次断上下文，按这个顺序恢复：

1. 看本文档。
2. 看最终 summary:
   `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/outputs/v3_video_lockedrange_roi_poisson_s110_o6_i2/summary.json`
3. 看最终脚本:
   `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/code/render_video_o6_i2.py`
4. 看 skin fill:
   `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/skinfill_only/code/coherence_transport_inpainter.py`
5. 看最后 mp4:
   `/home/ser/Wav2vec2.0/0506_image_editing/fast_coherence_transport/lockedrange_roi_poisson_video_o6_i2/outputs/v3_video_lockedrange_roi_poisson_s110_o6_i2/P8_101_lockedrange_roi_poisson_s110_o6_i2_with_audio.mp4`
