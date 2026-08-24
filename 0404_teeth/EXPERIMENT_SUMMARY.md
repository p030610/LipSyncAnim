# 0404 Teeth Prediction Summary

## Task

目标任务：

- 输入音频特征，预测第 `81` 维 `teeth score`
- 标签规则固定为：
  - `teeth > 0 => 1`
  - `teeth == 0 => 0`

和 `0325` 的关系：

- `0325` 的原任务是预测前 `80` 维 mouth landmarks（`40 x 2`）
- `0404_teeth` 的任务是只预测 `teeth`
- 约束：`0404_teeth` 的音频输入方式、窗口方式必须和 `0325` 保持一致

## Input / Output

### Audio input

音频输入与 `0325` 对齐：

- 输入特征根目录：`data/processed/features_layer6`
- 单帧音频特征维度：`768`
- `context_frames = 2`
- 每个样本输入窗口大小：`5` 帧
- 输入形式：中心帧对应的 `[-2, -1, 0, +1, +2]` 音频窗口

### Label source

标签来自：

- `0319/frontalized_facial81_with_only_trainsets`

每个标签文件中：

- 前 `80` 维是 mouth geometry
- 第 `81` 维是 `teeth`

### Current best model input

当前最好结果对应的输入不是纯 audio，而是：

- `audio_window_seq`: `[5, 768]`
- `geometry80`: 当前中心帧的真值前 `80` 维

即：

- `audio + ground-truth 80D geometry -> teeth(0/1)`

### Output

输出：

- 一个二分类 logit
- 经过 sigmoid 得到概率
- 再通过阈值得到 `0/1`

## Dataset / Split

### Sample construction

逐帧建样本：

- 每个目标帧需要能组成完整 5 帧音频窗口
- 不做边界复制
- 首尾不足窗口的帧会丢掉

### Validation split

当前验证方式：

- 按 `video_id` 切分 train / val
- 不是按帧随机切分

原因：

- 按帧随机切分会导致同一视频的相邻帧同时进入 train 和 val
- 验证结果会明显偏乐观

## Methods Tried

### 1. Audio-only baseline

方法：

- 只使用 audio window
- 轻量 audio encoder
- 二分类 head
- BCE loss

结果：

- 真实按视频切分后，验证准确率大致在 `0.78 ~ 0.82`

结论：

- 纯 audio 能学到信息
- 但明显不够达到目标

### 2. Threshold search + temporal smoothing

方法：

- 在验证集上搜索最佳二值阈值
- 额外尝试 3 帧概率平滑后再评估

结果：

- 阈值搜索有帮助
- 最优阈值通常不是 `0.5`
- 常见落在 `0.1 ~ 0.25`
- 平滑有时略提升，有时提升很有限

结论：

- 这是有价值的评估增强
- 但不能从根本上解决上限问题

### 3. Deeper classifier head + focal loss

方法：

- 分类头更深
- 损失改成 focal loss

结果：

- 整体没有稳定超过上一版
- 提升不明显，甚至一些版本更差

结论：

- 不是主要突破方向

### 4. Stronger audio encoder + weighted sampler

方法：

- audio encoder 升级为更强时序模型
- 使用更激进的结构
- 训练使用 `WeightedRandomSampler`

结果：

- 比旧版本只有边缘提升
- 仍然没有突破明显上限

结论：

- 单靠继续强化 audio 支路，收益有限

### 5. Audio + ground-truth 80D geometry

方法：

- 保持音频窗口与 `0325` 完全一致
- 将中心帧真值前 `80` 维 geometry 直接与 audio 特征一起输入
- 用融合后的表示预测 `teeth`

结果：

- 这是目前最好的一版

结论：

- `teeth` 和前 `80` 维 geometry 强相关
- 只靠 audio 不够
- 引入 geometry 后有明显提升

## Current Best Result

当前最好结果来自：

- `audio + ground-truth 80D geometry`

最佳原始验证指标：

- `epoch = 25`
- `val_acc = 0.8667`
- `val_f1 = 0.9191`
- `val_precision = 0.8856`
- `val_recall = 0.9552`
- `val_threshold = 0.75`

最佳平滑后验证指标：

- `epoch = 57`
- `val_smooth_acc = 0.8643`
- `val_smooth_f1 = 0.9191`

## Comparison

大致对比：

- 纯 audio：`val_acc ~ 0.81`，`val_smooth_acc ~ 0.82`
- `audio + geometry80`：`val_acc ~ 0.867`

结论：

- 引入真值前 `80` 维后，性能有实质提升
- 但距离目标 `90% ~ 95%+ acc` 仍有差距

## Observations

### 1. Video-level split is necessary

按视频切分后，结果会比按帧切分低，但更真实。

### 2. The task is not purely audio-driven

目前实验表明：

- `teeth` 并不是一个仅靠音频就容易稳定预测的变量
- 它和当前 mouth geometry strongly correlated

### 3. Overfitting still exists

很多版本中：

- train metric 很快接近 1
- val metric 提升有限

说明：

- 过拟合仍然存在
- 数据分布、标签质量、视频间差异可能是限制因素

## Current Code Status

当前 `0404_teeth` 的主线已经是：

- `audio_window + geometry80 -> teeth`

相关代码位置：

- dataset: `src/teeth_0404/dataset.py`
- model: `src/teeth_0404/models/teeth_classifier.py`
- train: `src/teeth_0404/train_teeth_cls.py`
- config: `configs/teeth_cls.yaml`

## Questions for Further Advice

希望外部模型重点给建议的方向：

1. 在不改变 `0325` 音频窗口定义的前提下，如何继续提升 `audio + geometry80 -> teeth` 的准确率？
2. 是否应该将当前任务建模为序列决策而不是逐帧二分类？
3. 是否需要针对 `teeth` 标签做时序一致性建模或后处理？
4. 当前 `val_acc ≈ 0.867` 的瓶颈更像是模型问题、数据问题、还是标签问题？
5. 如果目标是 `90% ~ 95%+ acc`，最值得优先尝试的 2-3 个改动是什么？
