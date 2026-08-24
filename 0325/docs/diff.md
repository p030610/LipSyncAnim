# 0319 Stage1 vs `multimodal_embedding` Stage1

这份文档专门比较：

- 当前 `0319` 里的 Stage1 方法
- 仓库里 `multimodal_embedding` 中原有的 Stage1 方法

目标不是泛泛地说“新旧版本不一样”，而是明确回答：

- 哪些东西是沿用的
- 哪些东西是改造的
- 哪些东西是新增的
- 哪些东西是主动删掉或关闭的

对比基线文件主要是：

- 旧版 Stage1 训练：[train_audio_to_landmark_teeth.py](/home/ser/Wav2vec2.0/multimodal_embedding/train_audio_to_landmark_teeth.py)
- 旧版 Stage1 模型：[geometry_roi_models.py](/home/ser/Wav2vec2.0/multimodal_embedding/geometry_roi_models.py)
- 当前 `0319` 训练：[train.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/train.py)
- 当前 `0319` 模型：[stage1_model.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/models/stage1_model.py)
- 当前 `0319` loss：[losses.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/losses.py)
- 当前 `0319` 拓扑：[topology.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/topology.py)

---

## 1. 一句话总结

如果只用一句话概括：

- `multimodal_embedding` 的 Stage1 是一个 **sequence-level audio -> 81D geometry** 回归器，强调 teacher / viseme / 时序监督 / 几何统计量约束。
- `0319` 的 Stage1 是一个 **single-frame landmark supervision with local multi-frame audio context** 的结构化 landmark 回归器，强调 **嘴部拓扑先验 + 几何结构约束**。

换句话说：

- 旧版更像“序列回归 + 辅助语义约束”
- `0319` 更像“结构化单帧几何回归”

---

## 2. 沿用的部分

这一部分是 `0319` 明确继承或继续沿用 `multimodal_embedding` Stage1 的内容。

### 2.1 输入音频特征来源沿用

两者都使用：

- `data/processed/features_layer6`

也就是：

- 预先提取好的 `wav2vec2 layer6` 特征
- 输入不是 raw wav

这是明确沿用的基础设定。

### 2.2 基本任务形式沿用

两者的 Stage1 都仍然在做：

- `audio -> mouth geometry`

只是 geometry 的组织方式不同。

旧版直接预测：

- `81D geometry = 80 landmark coords + 1 teeth`

当前 `0319` 实际预测的是：

- `40 x 2 landmark`

但为了接口兼容，仍然保留：

- `geometry = flatten(coords) + teeth_placeholder`

所以从外层任务定义上看，核心问题没有变：

- 都是在做音频到嘴部几何的映射

### 2.3 局部音频上下文的思想沿用

旧版不是只看单帧 audio feature，而是：

- 对每个目标位置取一个局部 `context window`

具体在旧版 dataset 里：

- 每个时刻先取 `2 * context_frames + 1` 帧音频
- 再把这些帧拼成单时刻输入

当前 `0319` 也保留了这个思想：

- 仍然用 `context_frames`
- 仍然基于局部多帧音频上下文预测嘴型

区别只是在于：

- 旧版把这个局部 window 继续放进更长的 sequence 里
- `0319` 直接把这个 window 当作一个 many-to-one 样本

### 2.4 一些几何统计量的关注点沿用

旧版就已经重视这些几何量：

- 开口量 `aperture`
- 宽度 `width`
- 圆度 `roundness`
- 速度 `velocity`
- 加速度 `accel`

`0319` 虽然公式和实现不完全一样，但仍然延续了“不能只做裸坐标回归，还要加几何约束”的思路。

也就是说，以下理念是延续的：

- 不能只看 pointwise regression
- 必须让嘴型在几何上更合理

### 2.5 训练数据来源和对齐逻辑大方向沿用

两者都在做：

- landmark 帧和音频特征的配对
- 通过 `video_to_audio_scale` 完成视频帧到音频特征索引的映射

也都以 clip 为基本组织单位。

虽然对齐实现细节变了，但“基于视频帧索引映射到音频 feature 时间轴”的基本机制是延续的。

---

## 3. `0319` 的主要创新和新增

这一部分才是你现在这版和旧版最本质的差异。

### 3.1 从“81D 几何向量回归”改成“结构化 landmark 解码”

旧版 Stage1 的输出头本质上是：

- 直接回归一个 `geometry_dim` 向量

在 [geometry_roi_models.py](/home/ser/Wav2vec2.0/multimodal_embedding/geometry_roi_models.py) 里，旧版核心是：

- `geometry_head = nn.Linear(latent_dim, geometry_dim)`

这意味着：

- 40 个点之间没有显式结构
- 输出空间本质上被当成一个扁平向量

而 `0319` 改成了：

- 先为每个 landmark 建一个 node query
- 再用音频 latent 条件化这些节点
- 再输出 `[40, 2]` 的结构化坐标

见：

- [structured_decoder.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/models/structured_decoder.py)

这是当前方法最大的结构性创新。

更准确地说，`0319` 的创新不是“用了更深的网络”，而是：

- **把输出对象从 flat vector 重新建模成了有节点结构的 mouth landmark graph**

### 3.2 新增了显式嘴部拓扑定义

旧版 Stage1 里并没有一份专门的嘴部拓扑文件去定义：

- 哪些点相邻
- 哪些点属于 inner / outer
- 哪些点属于 upper / lower
- 哪些点是左右对称

当前 `0319` 新增了：

- [topology.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/topology.py)

里面明确规定了：

- `outer_adj`
- `inner_adj`
- `cross_adj`
- `symmetry_pairs`
- `inner_upper_nodes / inner_lower_nodes`
- `outer_upper_nodes / outer_lower_nodes`

这意味着当前方法第一次把：

- “嘴是怎样一个结构”

显式写进了训练系统，而不是只靠数据分布让模型自己学。

### 3.3 新增了拓扑驱动的结构 loss

旧版的几何约束更多是统计量级别：

- aperture
- width
- roundness
- velocity
- accel

这些约束虽然有用，但它们不是严格的图结构约束。

当前 `0319` 新增并强化了：

- `edge_length_loss`
- `laplacian_loss`
- `inner_lip_containment_loss`
- `coord_loss_for_nodes(inner/outer)`

这些 loss 的共同特点是：

- 直接依赖 landmark 拓扑
- 直接操作点、边、邻域关系
- 直接约束嘴部轮廓结构

这是相对旧版非常明确的创新点。

### 3.4 从“sequence 预测”改成“中心帧结构回归”

旧版 Stage1 的样本是：

- 一个长度为 `sequence_length` 的序列
- 模型输出整段序列的 geometry

在旧版里：

- `audio_window_seq` 是 `[T, feature_dim * window]`
- 输出 `pred_target` 是 `[B, T, geometry_dim]`

而 `0319` 改成：

- 一个局部音频窗口
- 只预测窗口中心帧的 landmark

也就是：

- `audio[t-k:t+k] -> landmark[t]`

这不是简单“少预测了几帧”，而是训练范式整体变了：

- 从 sequence-supervised regression
- 变成 many-to-one structured regression

这也是 `0319` 方法论上的核心创新之一。

### 3.5 从序列 GRU 改成局部 temporal conv + node decoder

旧版模型主干是：

- frame encoder MLP
- bidirectional GRU
- sequence latent projection
- linear geometry head

当前 `0319` 则是：

- `AudioContextEncoder`: 两层 temporal conv 处理局部音频窗口
- `latent_proj`
- `StructuredLandmarkDecoder`

也就是说，`0319` 不再依赖：

- 一个显式的长序列 recurrent backbone

而是依赖：

- 局部音频上下文建模
- 后端结构化 landmark 解码

这是一次明显的架构重心迁移。

### 3.6 从“teacher/viseme 辅助监督”转向“纯 geometry 结构监督”

旧版 Stage1 除了几何回归，还显式接入了：

- teacher embedding 对齐
- viseme pseudo-label 分类

旧版总 loss 里包含：

- `lambda_teacher * loss_teacher`
- `lambda_viseme * loss_viseme`

这说明旧版强依赖：

- multimodal embedding teacher space
- viseme 分类辅助任务

而当前 `0319` 完全去掉了这条支路。

当前 `0319` 的训练目标不再依赖：

- visual teacher embedding
- pseudo-viseme label
- cross-modal latent alignment

这意味着当前方法更“纯”：

- 只做 audio-to-landmark 本身
- 不再把跨模态表征学习绑在 Stage1 里

这是一个很大的设计收敛，也是很实质的创新取舍。

### 3.7 工程上新增了独立、可控、可复现实验框架

`0319` 不是直接在旧脚本上堆 patch，而是重新做了一套 clean reimplementation：

- 配置系统独立
- dataset 独立
- model 独立
- loss 独立
- infer/render 独立
- docs 独立

这个改动不属于算法创新，但属于：

- **工程范式创新**

它解决的是旧版一个很实际的问题：

- 模型逻辑、teacher 逻辑、推理逻辑、ROI 逻辑耦合太深

`0319` 把 Stage1 单独抽出来，变成一个可以单独实验、单独比较 `ctx`、单独渲染验证的系统。

这是当前方法能做系统实验的基础。

---

## 4. `0319` 主动删掉或关闭的东西

这些不是“忘了做”，而是当前版本刻意收缩掉的部分。

### 4.1 teacher embedding 对齐被移除

旧版有：

- `loss_teacher = masked_cosine_distance(latent, teacher_embed, teacher_mask)`

当前 `0319` 没有 teacher 支路。

这意味着当前不再优化：

- 音频 latent 去贴合视觉 teacher latent

### 4.2 viseme 分类监督被移除

旧版有：

- `viseme_logits`
- `loss_viseme = masked_cross_entropy(...)`

当前 `0319` 没有 viseme 分类头，也没有 pseudo-label 监督。

### 4.3 PCA / target normalization 回归模式被移除

旧版 Stage1 支持：

- 对 geometry 做 PCA 降维
- 在 target space 里预测
- 再 decode 回 raw geometry

当前 `0319` 没有这层 target encoding/decoding。

当前是直接回归：

- 以中心化后的 landmark 坐标为主的几何量

这使得当前训练目标更直接，也更容易解释。

### 4.4 旧版的 width / roundness 统计项没有直接沿用

旧版显式用了：

- `loss_width`
- `loss_roundness`

当前 `0319` 没有直接保留这两个统计量 loss。

取而代之的是：

- `edge_length_loss`
- `laplacian_loss`
- `containment_loss`

也就是说，当前方法的思路是：

- 不再靠少数手工统计量去概括嘴型
- 而是直接约束拓扑结构本身

### 4.5 teeth 预测现在被关闭

旧版 Stage1 的 geometry 目标里，teeth 是真实监督项：

- `loss_teeth`
- geometry 第 `81` 维

当前 `0319` 虽然还保留兼容接口：

- `outputs["teeth"]`
- `geometry = flatten(coords) + teeth`

但 teeth 现在功能上已经关闭：

- 不参与主训练目标
- 不参与推理结果解释
- 不再是当前 Stage1 的核心任务

### 4.6 真正的序列 velocity / accel 监督被弱化或失效

旧版是 sequence 模型，所以：

- `velocity`
- `accel`

这些项在数学上是有真实时间维可算的。

而当前 `0319` 因为进入 loss 的时间维是 `1`，所以：

- `velocity_loss` 当前实际返回 `0`
- `accel` 当前也没有真正接入主路径

所以从训练目标角度看：

- 旧版强调显式时序动态监督
- 当前 `0319` 更强调局部音频上下文 + 单帧结构监督

---

## 5. 哪些不是创新，而是取舍

这里要说清楚，不是所有“和旧版不同”的地方都应该叫创新。

有些变化本质上是：

- 为了更稳定、更可控、更容易分析而做的取舍

### 5.1 从 sequence 到 single-frame，不完全是升级

它的好处是：

- 训练目标更干净
- 结构约束更容易写清楚
- 不容易把 teacher / viseme / 序列损失混在一起

但代价是：

- 当前不是真正的序列动力学模型
- velocity / accel 没有真正发挥作用

所以这不是单向“更先进”，而是：

- 用时序建模能力换取结构可解释性和训练清晰度

### 5.2 去掉 teacher / viseme，不完全是功能增强

它的好处是：

- Stage1 更独立
- 训练目标更纯
- 不依赖外部 teacher 产物

但代价是：

- 少了语义级别的辅助监督
- 少了跨模态对齐信号

所以这也是设计收敛，不是简单“多了新模块”。

---

## 6. 最终可归纳成什么

如果把差异压缩成“沿用 vs 创新”两列，可以写成：

### 6.1 沿用

- 沿用 `wav2vec2 layer6` 作为输入音频特征
- 沿用 `audio -> mouth geometry` 这个 Stage1 任务定义
- 沿用局部音频上下文 `context_frames` 的思想
- 沿用几何先验比纯坐标回归更有效的整体思路
- 沿用视频帧到音频索引的时间对齐机制

### 6.2 创新 / 改造

- 从 flat `81D geometry` 回归改成结构化 `40x2 landmark` 解码
- 新增显式嘴部拓扑 `topology.py`
- 新增拓扑驱动的结构 loss：`edge / laplacian / containment / inner-outer node supervision`
- 从 sequence GRU 回归改成 local temporal conv + structured decoder
- 从 many-to-many sequence supervision 改成 many-to-one 中心帧监督
- 去掉 teacher / viseme 辅助任务，收敛成纯 Stage1 geometry 学习
- 把 Stage1 独立成干净可复现的实验系统

### 6.3 主动关闭 / 不再使用

- teeth 主监督
- teacher embedding alignment
- viseme classification
- PCA target regression
- width / roundness 统计 loss
- 真正有效的 sequence velocity / accel 主监督

---

## 7. 最准确的结论

最准确地说，`0319` 不是在 `multimodal_embedding` Stage1 上做了小修小补，而是：

- **沿用了输入形式、任务方向和局部上下文思想**
- **但把输出建模、结构先验、loss 设计和训练范式都重做了一遍**

所以如果要给当前 `0319` 一个定位，它不是旧版 Stage1 的“轻量改版”，而是：

- **一个面向结构约束和可解释实验的 Stage1 重构版本**
