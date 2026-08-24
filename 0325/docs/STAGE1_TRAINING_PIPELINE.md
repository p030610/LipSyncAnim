# Stage1 Training Pipeline

## 文档目的

这份文档描述当前仓库中 `0319/src/stage1_0319/` 这套 Stage1 audio-to-landmark 实现的真实训练流程、推理流程、目录组织方式，以及它当前方法上的边界。

重点不是描述最初的设计设想，而是回答下面这些实际问题：

- 训练数据从哪里来
- 一个样本到底长什么样
- `context_frames` 在这套实现里具体是什么意思
- 模型结构当前到底有哪些模块
- loss 是怎么组成的
- 训练时保存了什么
- 推理和各种验证视频输出到哪里
- 为什么不同 `ctx` 会得到不同效果
- 现在这套方法的强项和限制分别是什么

---

## 1. 任务定义

当前 Stage1 的任务是：

- 输入：音频特征序列
- 输出：当前帧的嘴部 40 个 landmark 的二维坐标

输出格式保持与旧流程兼容：

- `40 x 2` landmark 坐标
- Stage1 当前只把前 `80` 维几何作为有效训练目标
- 历史上存在的 `teeth` 字段目前仅保留兼容占位，不再作为 Stage1 预测目标

这套方法本质上是一个：

- `audio -> mouth landmark` 回归模型
- 逐帧监督
- 带局部时间上下文
- 带结构化几何约束

注意，这不是严格意义上的 sequence-to-sequence 模型。它当前更准确的描述是：

- 使用局部多帧音频窗口
- 预测单个目标帧的几何

也就是说，时间信息是作为输入上下文使用的，不是作为完整时序输出序列进行联合建模的。

---

## 2. 代码入口

当前实现主要位于：

- `0319/src/stage1_0319/`

核心入口：

- 训练入口：`0319/src/stage1_0319/train.py`
- 数据集：`0319/src/stage1_0319/dataset.py`
- 推理：`0319/src/stage1_0319/infer.py`
- 渲染预测视频：`0319/src/stage1_0319/render_videos.py`
- 渲染验证视频：`0319/src/stage1_0319/render_val_videos.py`
- 渲染单视频对比：`0319/src/stage1_0319/render_compare_video.py`
- 批量渲染对比视频：`0319/src/stage1_0319/render_compare_videos.py`

对应脚本：

- `0319/scripts/train_stage1.sh`

---

## 3. 数据输入与标签定义

### 3.1 音频特征

当前音频输入固定使用：

- `data/processed/features_layer6`

单个特征文件是一个 `npy`：

- shape 约为 `(Ta, 768)`

其中：

- `Ta` 是音频特征时间长度
- `768` 是 wav2vec2 layer6 的特征维度

### 3.2 Landmark 标签

landmark 标签当前从配置指定目录读取，常见是：

- `0319/frontalized_facial81_with_only_trainsets`

标签最终会被解析成：

- `coords`: `[40, 2]`
- `teeth`: `[1]`，但在当前 Stage1 中不作为有效训练目标

`dataset.py` 支持多种历史格式：

- `121` 维：先取前 `120` 维 reshape 后截取前两个坐标，再取第 `120` 号位作为 teeth
- `81` 维：前 `80` 维为 `40 x 2`，最后一维为 teeth
- `(40, 3)`：取前两维作为坐标，teeth 置零
- `(40, 2)`：直接作为坐标，teeth 置零

这使当前数据读取对旧产物有一定兼容性。

要注意：

- 数据侧仍然允许读出 `teeth`
- 但当前 Stage1 主路径已经关闭 teeth 监督与 teeth 控制
- 因此 teeth 在这套流程里只是为了兼容旧标注格式和旧 checkpoint 接口而保留

### 3.3 坐标中心化

当前数据集会对每一帧 landmark 做中心化：

- 先求 40 个点的均值中心
- 再用 `coords - center`

这样训练学到的是相对嘴型几何，而不是绝对画面位置。

这会降低头部位移和裁切偏差对训练的影响，但也意味着模型当前不负责预测嘴部在整张脸上的绝对位置。

---

## 4. 一个训练样本是如何构造的

### 4.1 当前样本单位

当前数据集输出的是逐帧样本，而不是整段序列样本。

单个样本包含：

- `audio_window_seq`: `[W, 768]`
- `coords`: `[40, 2]`
- `teeth`: `[1]`
- `valid_mask`: `[1]`

也就是说：

- 模型看到的是一个音频窗口
- 监督目标是这个窗口中心位置对应的一帧嘴型

### 4.2 `context_frames` 的含义

这是当前实验最关键的超参数之一。

定义：

- `window_size = 2 * context_frames + 1`

例如：

- `ctx1` -> `win3`
- `ctx2` -> `win5`
- `ctx3` -> `win7`
- `ctx5` -> `win11`

解释为：

- `ctx1`：取中心帧前后各 1 帧
- `ctx2`：取中心帧前后各 2 帧
- `ctx5`：取中心帧前后各 5 帧

这里的“帧”不是视频 RGB 帧，而是按当前 `video_to_audio_scale` 对齐后，在音频特征序列上截取的局部窗口位置。

### 4.3 视频帧和音频特征的对齐

当前使用：

- `video_to_audio_scale = 1.6666667`

即：

- `audio_center = round(frame_idx * video_to_audio_scale)`

然后围绕这个 `audio_center` 截取音频窗口。

### 4.4 可训练样本筛选逻辑

数据集不是简单把所有帧都用上，而是会做以下筛选：

1. 只保留能够匹配到音频特征的 landmark 视频
2. 只保留连续帧组成的 run
3. run 长度必须至少达到窗口大小
4. 首尾不足完整窗口的帧直接丢弃
5. 音频侧如果中心位置不足以形成完整窗口，也丢弃

因此窗口越大：

- 被丢掉的边界帧越多
- 短片段越容易完全失效
- 可训练样本会减少

这也是大窗口不一定更好的一个直接原因。

---

## 5. 模型结构

当前模型由两部分组成：

1. `AudioContextEncoder`
2. `StructuredLandmarkDecoder`

整体入口在：

- `0319/src/stage1_0319/models/stage1_model.py`

### 5.1 AudioContextEncoder

输入：

- `[B, W, F]`

其中：

- `B`: batch size
- `W`: 窗口长度
- `F`: 音频特征维度，当前是 `768`

处理流程：

1. 对窗口中的每一帧做线性投影
2. 经过两层 `Conv1d(kernel_size=3)` 的 temporal stack
3. 最后只取中间位置的 token
4. 再做 `LayerNorm`

关键点：

- 这部分当前并没有显式 attention
- `temporal_layers` 虽然在 config 中存在，但当前 audio encoder 实现并没有根据它动态堆叠更多层
- 模型最终只返回中心位置的时序特征

这意味着：

- 窗口虽然可以加大
- 但模型实际有效利用的上下文范围，并不会无限增长

### 5.2 StructuredLandmarkDecoder

输入：

- `[B, D]`

输出：

- `coords: [B, 40, 2]`
- `teeth: [B, 1]`，当前仅作为兼容占位输出，恒为 0

处理流程：

1. 为每个 landmark 节点维护一个可学习 `node_queries`
2. 把音频 latent 通过线性层变成 node 条件向量
3. `node_queries + audio_condition` 形成节点初始表示
4. 节点表示经过若干层 `GraphBlock`
5. 用 `coord_head` 预测每个节点的二维坐标
6. 历史上这里曾额外预测 `teeth`，当前已经关闭为兼容占位

如果开启：

- `predict_delta_from_mean = true`

则坐标输出会被解释为相对 `mean_shape` 的偏移。

历史上 decoder 里有一套基于 teeth 的内唇控制逻辑，但当前 Stage1 已经关闭：

- 不再预测 teeth 分数
- 不再利用 teeth 去调内唇开合
- 兼容字段仍保留，但不参与有效前向决策

### 5.3 GraphBlock

当前 graph block 不是显式边消息传递 GNN，而是：

- 节点维度上的 FFN residual block

也就是说它是“node-wise residual refinement”，而不是按拓扑边逐边聚合的图卷积。

当前拓扑约束主要体现在：

- losses 对 contour、containment、aperture、edge 的约束
- 拓扑文件中显式定义的邻接关系

而不是体现在一个严格的拓扑图卷积层里。

---

## 6. 拓扑定义

嘴部拓扑定义在：

- `0319/src/stage1_0319/topology.py`

主要包括：

- outer lip adjacency
- inner lip adjacency
- cross edges
- symmetry pairs
- inner/outer upper nodes
- inner/outer lower nodes
- containment pairs

这些拓扑信息被多个部分共享：

- 渲染线框图
- edge loss
- laplacian loss
- aperture / gap 计算
- inner lip containment
- teeth control

因此拓扑文件是整套方法中的核心先验定义之一。

### 6.1 结构保持到底是怎么做的

你关心的“哪些点相邻，怎么把结构维持住”，当前实现里是明确写死并参与训练的，不是隐含假设。

核心机制分三层：

1. 明确规定哪些点相邻

- `outer_adj`：外唇轮廓邻接
- `inner_adj`：内唇轮廓邻接
- `cross_adj`：内外唇之间的桥接边

这部分决定了哪些点之间应该被视为“结构上相连”。

2. 从邻接关系导出边集合

代码里会根据这些 adjacency 生成：

- `outer_loop`
- `inner_loop`
- `cross_edges`
- `contour_edges`
- `all_edges`

也就是说，训练时不是对 40 个点做无结构自由回归，而是默认它们属于一个有边关系的嘴部轮廓图。

3. 在 loss 中显式维持结构

当前主要靠以下几类约束：

- `edge_length_loss`
  直接约束相邻点之间的边长接近 GT
- `laplacian_loss`
  约束每个点和其邻点均值之间的相对几何关系
- `inner_lip_containment_loss`
  约束内唇落在外唇包络内部
- `aperture_loss`
  约束上下唇开口关系
- `coord_loss_for_nodes`
  分别对 inner / outer lip 做节点监督

因此，当前“结构保持”主要依赖：

- `topology.py` 中明确写出的邻接关系
- `losses.py` 中显式实现的几何约束

而不是依赖一个黑盒网络自己去猜哪些点应该连在一起。

### 6.2 当前没有做到的部分

虽然有结构约束，但当前还不是“强图模型”。

更准确地说：

- 有明确拓扑先验
- 有基于拓扑的结构 loss
- 但 decoder 本体还不是标准 message passing GNN

所以当前这套方法更接近：

- `structured regression with topology-aware losses`

而不是：

- `full graph neural landmark dynamics model`

---

## 7. 损失函数组成

当前训练并不是只优化一个坐标 MSE，而是一个组合损失。

### 7.1 基础坐标项

- `coord`
- `inner_coord`
- `outer_coord`

作用：

- 直接监督预测嘴型和 GT 的坐标差异
- 同时给内唇和外唇不同权重

### 7.2 几何结构项

- `edge`
- `laplacian`
- `center`
- `aperture`

作用：

- 保持边长关系
- 保持局部平滑与几何一致性
- 抑制整体偏移
- 约束开口大小

### 7.3 与 teeth 相关的历史项

历史上训练代码里存在：

- `teeth`
- `inner_teeth`
- `outer_teeth`
- `ratio`
- `closure`

但当前 Stage1 已经将这些项关闭，不再作为有效训练目标。

目前真正仍在发挥作用的结构约束主要是：

- `containment`
- `edge`
- `laplacian`
- `aperture`
- `coord / inner_coord / outer_coord`

### 7.4 时序项

训练代码里有：

- `velocity_loss`

但当前实现有一个很关键的事实：

- 由于训练监督目标本质上只有单帧
- `pred_coords_seq = outputs["coords"].unsqueeze(1)`
- 序列长度被变成了 `1`

因此：

- `velocity_loss` 在当前训练中会直接返回 `0`

这意味着当前模型虽然输入有多帧上下文，但 loss 并没有真正对连续预测序列做时序约束。

这是理解当前实验现象时非常重要的一点。

---

## 8. 训练流程

### 8.1 启动方式

常用命令：

```bash
cd /home/ser/Wav2vec2.0
PYTHONPATH=0319/src python -m stage1_0319.train \
  --config /home/ser/Wav2vec2.0/0319/configs/stage1_base.yaml
```

脚本版本：

```bash
cd 0319
PYTHONPATH=src python -m stage1_0319.train \
  --config configs/stage1_base.yaml \
  --epochs 200
```

### 8.2 数据划分

当前 `split_dataset()` 采用：

- 对完整样本列表随机打乱
- 按 `val_ratio` 做 train/val 划分

这里不是按 speaker 或 video group 做严格隔离，而是按样本级随机划分。

这对快速实验很方便，但如果后面要做更严格泛化评估，这部分可以进一步升级。

### 8.3 优化过程

每个 epoch：

1. 跑一轮 train
2. 跑一轮 val
3. 记录指标
4. 更新学习率调度器
5. 写入 `history.csv`
6. 更新 loss 曲线
7. 导出 validation 可视化
8. 如果 `val_coord_mse` 变好，则更新 `best.pt`

### 8.4 Early Stopping

当前有：

- `early_stopping_patience`
- `early_stopping_min_delta`

也就是说，如果验证集长时间没有改善，训练会提前结束。

---

## 9. 运行目录与产物组织

这是最近已经整理过的一部分。

### 9.1 自动命名原则

训练结果会按 config 的关键属性自动生成 run 目录名，例如：

- `stage1_base__ctx2_win5_h512_lat256_g3_t2_bs64_lr2e-4`
- `stage1_base__ctx5_win11_h512_lat256_g3_t2_bs64_lr2e-4`

当前用于命名的关键项包括：

- `context_frames`
- `window_size`
- `hidden_dim`
- `latent_dim`
- `graph_layers`
- `temporal_layers`
- `batch_size`
- `lr`

### 9.2 一个 run 文件夹里会放什么

一个完整的 run 目录现在会统一容纳：

- `best.pt`
- `history.csv`
- `loss_curve.png`
- `loss_curve_from10.png`
- `visuals/`
- `inference/`
- `render_videos/`
- `val_videos/`
- `compare_videos/`
- `compare_videos_work/`
- `compare_single/`
- `compare_single_work/`

这意味着：

- 这套配置训练出的权重
- 验证图
- 对比视频
- 单文件推理结果

都会跟随这个配置 run 保存，不再散落到全局 `outputs/` 下混在一起。

### 9.3 为什么这样做

这样做的直接收益是：

- 不同实验不再互相覆盖
- 看到目录名就知道这次实验的关键配置
- 以后复盘时不需要猜这个 `best.pt` 到底是几帧模型

---

## 10. 推理与可视化流程

### 10.1 单文件推理

入口：

- `infer.py`

输出：

- `pred_coords.npy`
- `pred_teeth.npy`
- 序列网格图
- 时间叠加图

默认会写到当前 checkpoint 所属 run 目录下的：

- `inference/`

### 10.2 渲染纯预测 landmark 视频

入口：

- `render_videos.py`

作用：

- 从音频特征预测整段嘴型
- 渲染出独立 landmark 视频或相关可视化

默认会写到 run 目录下的：

- `render_videos/`

### 10.3 渲染验证视频

入口：

- `render_val_videos.py`

作用：

- 从 val 集抽样
- 导出 GT / prediction / overlay 的对比视频

默认会写到 run 目录下的：

- `val_videos/`

### 10.4 渲染单视频对比

入口：

- `render_compare_video.py`

作用：

- 输入原始 mp4
- 提取音频
- 找到或生成对应 layer6 特征
- 跑模型
- 左边放原视频，右边放预测 landmark
- 合成带音频的 mp4

默认会写到：

- `compare_single/`

中间过程放到：

- `compare_single_work/`

### 10.5 批量渲染对比

入口：

- `render_compare_videos.py`

作用：

- 从指定目录随机抽若干视频
- 批量生成原视频 vs 预测 landmark 的对比 mp4

默认会写到：

- `compare_videos/`

中间过程放到：

- `compare_videos_work/`

---

## 11. 当前实验现象的解释

这一部分是为了回答为什么不同 `ctx` 会出现不同效果。

### 11.1 为什么不是窗口越大越好

虽然输入窗口可以从 3 帧、5 帧、7 帧一路加大，但当前模型不是随着窗口一起同步扩容的。

尤其是 audio encoder 当前只有：

- 两层 `kernel_size=3` 的一维卷积
- 最后只取中间 token

所以：

- 5 帧往往已经覆盖了主要有效感受野
- 再继续增大窗口，并不会线性增加有效信息

### 11.2 为什么大窗口会更难优化

窗口变大后会带来几件事：

1. 边界帧被丢得更多
2. 可训练样本减少
3. 更远的上下文不一定和当前嘴型强相关
4. 噪声增加，但模型容量没同步增加

所以更大的 `ctx` 可能出现：

- 优化变慢
- 验证指标不升反降
- 嘴型更陡、更紧或者更不稳定

### 11.3 为什么当前时序约束不强

因为当前训练监督的是单帧输出，而不是连续帧输出序列。

所以模型虽然“看到了时间上下文”，但没有被真正要求：

- 在连续帧之间保持平滑
- 匹配速度
- 匹配加速度

这也是当前方法的一个重要局限。

---

## 12. 当前方法的优点

### 12.1 工程结构清晰

这套实现已经把：

- 数据读取
- 模型
- loss
- 训练
- 推理
- 视频导出

拆得比较清楚，适合继续迭代。

### 12.2 结构化约束明确

相比单纯回归 `81` 维向量，这套实现加入了：

- 拓扑结构
- 内外唇区分
- aperture / containment / edge / laplacian 等几何项

因此嘴型合理性通常会更好。

### 12.3 实验管理已经改善

当前 run 目录已经按 config 自动区分，实验不会再轻易互相覆盖。

---

## 13. 当前方法的限制

### 13.1 不是完整时序建模

这是当前最大的限制。

虽然输入窗口包含时间上下文，但训练目标仍然是单帧输出，因此：

- velocity loss 事实上不起作用
- accel loss 目前也没有真正进入有效训练
- 输出时序稳定性主要依赖输入上下文的间接帮助

### 13.2 audio encoder 容量有限

当前 encoder 比较轻量：

- 两层 temporal conv
- 无 attention
- 无长时依赖建模

当窗口继续增大时，这部分不一定能有效吃下更多上下文。

### 13.3 数据划分方式较粗

当前 train/val 是样本级随机划分，不是严格 speaker/video 级隔离。

如果后面要做更可信的泛化评估，建议升级拆分策略。

### 13.4 graph block 还不是强拓扑消息传递

当前 graph block 更接近节点残差 MLP，而不是真正基于边的消息传递图网络。

如果后续希望进一步利用拓扑结构，这里还有提升空间。

---

## 14. 现阶段最准确的总结

当前这套 Stage1 可以概括为：

- 以 `wav2vec2 layer6` 音频特征为输入
- 为每个目标帧构造局部音频窗口
- 用轻量 temporal audio encoder 提取中心帧上下文特征
- 用结构化 landmark decoder 回归 40 点嘴型
- 通过基于拓扑的几何约束维持嘴型结构
- 将权重、日志、验证图和推理视频统一保存在按配置命名的 run 目录里

它已经是一套可稳定实验、可持续扩展的 Stage1 基线系统。

如果后续要继续提升，最值得优先考虑的方向通常是：

1. 把单帧监督升级成短序列监督
2. 让 velocity / acceleration loss 真正生效
3. 提升 audio temporal encoder 的时序建模能力
4. 做更严格的实验划分与评估协议

---

## 15. 当前示例 run

目前已整理好的示例 run 包括：

- `0319/runs/stage1_base__ctx2_win5_h512_lat256_g3_t2_bs64_lr2e-4`
- `0319/runs/stage1_base__ctx5_win11_h512_lat256_g3_t2_bs64_lr2e-4`
- `0324/runs/stage1_base__ctx1_win3_h512_lat256_g3_t2_bs64_lr2e-4`

这些目录名可直接反映该实验的关键配置。

后续如继续训练新配置，建议保持同样规则，不再使用无区分度的统一输出目录。
