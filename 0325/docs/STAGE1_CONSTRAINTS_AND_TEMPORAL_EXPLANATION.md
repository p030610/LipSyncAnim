# Stage1 Constraints And Temporal Explanation

这份文档专门解释两个经常容易混淆的问题：

1. `STAGE1_TRAINING_PIPELINE.md` 第 6.1 节里提到的结构约束，代码里到底是怎么做的
2. 第 7.4 节里提到的“单帧 landmark 监督”到底是什么意思，为什么这不等于“没有使用多帧 audio”

---

## 1. 先说结论

当前 Stage1 的训练方式可以用一句话总结：

- **输入是多帧 audio 上下文**
- **监督目标是单帧 landmark**

所以它是：

- `many-audio-frames -> one-landmark-frame`

而不是：

- `many-audio-frames -> many-landmark-frames jointly supervised`

这两者差别非常大。

---

## 2. 6.1 的结构约束，详细是怎么做的

你问的核心其实是：

- 哪些点被认为是相邻的
- 相邻关系怎么写进代码
- 训练时怎么靠这些关系把嘴型结构维持住

当前实现里，这件事主要分成三层：

1. 先在 `topology.py` 里定义嘴部图结构
2. 再在 `losses.py` 里把这些图结构变成具体约束
3. 在 `train.py` 里把这些 loss 加权求和

---

## 3. 第一层：拓扑是怎么定义的

文件：

- `0319/src/stage1_0319/topology.py`

这里不是让模型自己猜“哪些点和哪些点连着”，而是直接人为规定好了。

### 3.1 外唇邻接 `outer_adj`

`outer_adj` 定义的是外唇轮廓的边。

意思是：

- 比如点 `0` 和点 `4`、`22` 相邻
- 点 `4` 和点 `0`、`5` 相邻
- 点 `5` 和点 `4`、`6` 相邻

这样一路围成外唇轮廓。

你可以把它理解成：

- 外唇的一圈折线图

### 3.2 内唇邻接 `inner_adj`

`inner_adj` 定义的是内唇轮廓的边。

它和外唇是另一圈独立的轮廓，只不过点集不同。

可以理解成：

- 嘴巴里面那一圈口缝边界

### 3.3 跨层连接 `cross_adj`

`cross_adj` 不是完整的内外唇全连接，而是少量桥接边。

当前主要有：

- `7 <-> 8`
- `25 <-> 26`

它们的作用更像：

- 在内外结构之间提供少量联结
- 方便渲染和几何关系定义

### 3.4 对称关系 `symmetry_pairs`

这里定义了左右对称点对，例如：

- `(0, 1)`
- `(4, 22)`
- `(5, 23)`
- `(6, 24)`

这表示：

- 左右两边哪些点应该在结构上互为镜像位置

当前实现里虽然 `symmetry_loss` 定义在 `losses.py`，但目前训练主路径没有把它真正加进总 loss。

### 3.5 上下唇分组

`topology.py` 里还把嘴部点分成了几组：

- `inner_upper_nodes`
- `inner_lower_nodes`
- `outer_upper_nodes`
- `outer_lower_nodes`

这些分组后面会被用来定义：

- 开口大小
- 内外唇包络关系
- 上下边界约束

也就是说，结构先验不只是“谁和谁连边”，还包括“谁属于上唇、谁属于下唇”。

---

## 4. 第二层：结构约束具体怎么计算

文件：

- `0319/src/stage1_0319/losses.py`

真正让结构“稳住”的关键，不是 decoder 本身，而是这些基于拓扑写出来的 loss。

下面逐个拆开说。

### 4.0 统一记号

下面公式里统一使用这些符号：

- `B` 表示 batch 大小
- `T` 表示时间维长度
- `N = 40` 表示 landmark 点数
- `P ∈ R^{B×T×N×2}` 表示预测坐标
- `G ∈ R^{B×T×N×2}` 表示 GT 坐标
- `P[b,t,i] = (x^P_{bti}, y^P_{bti})`
- `G[b,t,i] = (x^G_{bti}, y^G_{bti})`
- `m_{bt} ∈ {0,1}` 表示 `valid_mask`
- `E` 表示 `topology.contour_edges`
- `N(i)` 表示点 `i` 的邻居集合，也就是 `topology.contour_adjacency[i]`

当前很多 loss 都是先算局部误差，再对有效帧做 masked mean，所以抽象上可以理解成：

```text
L = sum(m_{bt} * local_error) / sum(m_{bt} * 有效元素个数)
```

另外需要注意当前训练主路径里的实际 shape：

- `outputs["coords"]` 原始 shape 是 `[B, 40, 2]`
- 进入 loss 之前会做 `unsqueeze(1)`
- 所以绝大多数 loss 真正接收到的是：

```text
pred_coords_seq  ∈ R^{B×1×40×2}
target_coords_seq ∈ R^{B×1×40×2}
valid_seq ∈ R^{B×1}
```

这也是后面“为什么叫单帧监督”的根本原因。

### 4.1 `edge_length_loss`

作用：

- 保证相邻点之间的边长不要乱掉

代码入口：

- `0319/src/stage1_0319/losses.py`
- 函数名：`edge_length_loss(pred, target, topology, valid_mask)`
- 输入 shape：`pred, target = [B, T, 40, 2]`

公式：

对每条边 `(i,j) ∈ E`，先定义预测边长和 GT 边长：

```text
d^P_{bt,ij} = ||P[b,t,i] - P[b,t,j]||_2
d^G_{bt,ij} = ||G[b,t,i] - G[b,t,j]||_2
```

每条边的误差是：

```text
e^{edge}_{bt,ij} = |d^P_{bt,ij} - d^G_{bt,ij}|
```

于是：

```text
L_edge = mean_{b,t,(i,j)∈E} e^{edge}_{bt,ij}
```

带 mask 的写法就是：

```text
L_edge = sum_{b,t,(i,j)∈E} m_{bt} * e^{edge}_{bt,ij} / (sum_{b,t} m_{bt} * |E|)
```

计算方式：

1. 从 `topology.contour_edges` 里拿到所有 contour 边
2. 对每条边 `(i, j)`：
   - 算预测长度 `||pred[i] - pred[j]||`
   - 算 GT 长度 `||target[i] - target[j]||`
3. 取二者差的绝对值
4. 对所有边求平均

直观理解：

- 如果你把 landmark 线框看成一张铁丝网
- 这个 loss 会尽量让每条铁丝的长度接近 GT

它防止的问题是：

- 某些点虽然坐标回归看起来还行
- 但局部边被拉得太长或压得太短
- 结果嘴型轮廓会变形

所以这是一种非常直接的“邻接结构保持”约束。

它主要压制的错误类型：

- 局部边被拉长，嘴角外扩过头
- 局部边被压短，嘴唇轮廓缩成一团
- 相邻点相对距离失真，导致轮廓线段比例不对

### 4.2 `laplacian_loss`

作用：

- 保证一个点和它邻域之间的相对几何关系接近 GT

这个比 edge loss 更“局部形状化”。

代码入口：

- `0319/src/stage1_0319/losses.py`
- 函数名：`laplacian_coordinates(coords, topology)`、`laplacian_loss(pred, target, topology, valid_mask)`
- 输入 shape：`pred, target = [B, T, 40, 2]`

公式：

对每个点 `i`，先定义它的 Laplacian 坐标：

```text
Lap(P)_{bti} = P[b,t,i] - (1 / |N(i)|) * sum_{j in N(i)} P[b,t,j]
Lap(G)_{bti} = G[b,t,i] - (1 / |N(i)|) * sum_{j in N(i)} G[b,t,j]
```

然后比较两者差值。代码里用的是逐分量 `L1`：

```text
e^{lap}_{bti} = |Lap(P)_{bti,x} - Lap(G)_{bti,x}| + |Lap(P)_{bti,y} - Lap(G)_{bti,y}|
```

所以：

```text
L_lap = mean_{b,t,i,coord} |Lap(P) - Lap(G)|
```

有 `valid_mask` 时，按有效帧做 masked mean。

计算步骤：

1. 对每个点 `node_idx`
2. 找它在 `contour_adjacency` 里的所有邻点
3. 计算这些邻点坐标均值
4. 用：

```text
lap(node) = node_coord - mean(neighbor_coords)
```

得到这个点的 laplacian 坐标

然后：

- 对 pred 和 target 都算一遍 laplacian
- 再对两者差值求平均

它约束的不是绝对位置，而是：

- 一个点相对它邻域的位置偏移模式

直观理解：

- edge loss 关注边长
- laplacian loss 更关注“局部弯曲和局部形状”

它防止的问题是：

- 轮廓虽然边长没太离谱
- 但某个点相对局部邻域的弯曲方向跑偏了
- 导致嘴型出现奇怪拐点

它主要压制的错误类型：

- 某一小段嘴唇突然出现尖角
- 某个点相对邻居“塌进去”或“鼓出来”
- 轮廓整体看着没炸，但局部曲率不自然

### 4.3 `coord_loss_for_nodes`

作用：

- 分别监督 inner lip 和 outer lip

代码入口：

- `0319/src/stage1_0319/losses.py`
- 函数名：`coord_loss_for_nodes(pred, target, node_indices, valid_mask)`
- 输入 shape：`pred, target = [B, T, 40, 2]`

公式：

如果某个点子集记为 `S`，那么：

```text
L_coord(S) = mean_{b,t,i in S,coord} (P[b,t,i,coord] - G[b,t,i,coord])^2
```

有 mask 时：

```text
L_coord(S) = sum_{b,t,i in S,coord} m_{bt} * (P-G)^2 / (sum_{b,t} m_{bt} * |S| * 2)
```

它和全局 `coord_loss` 不同的地方在于：

- 它只取指定节点子集
- 比如只监督 `inner_nodes` 或 `outer_nodes`

这样做的意义是：

- 即使整体坐标误差看起来差不多
- 也能单独提高内唇或外唇的拟合优先级

因为内唇和外唇的重要性不一定相同。

它主要压制的错误类型：

- 外轮廓总体对了，但内唇开口位置明显偏
- 内唇较准，但外唇两侧轮廓发飘
- 全局 MSE 被平均掉，局部重要区域误差却很大

### 4.4 `inner_lip_gap` / `outer_lip_gap`

这两个不是最终 loss，而是很多结构 loss 的基础量。

代码入口：

- `0319/src/stage1_0319/losses.py`
- 函数名：`inner_lip_gap(coords, topology)`、`outer_lip_gap(coords, topology)`
- 输入 shape：`coords = [B, T, 40, 2]`

定义方式：

- 取上唇一组点的 `y` 均值
- 取下唇一组点的 `y` 均值
- 做差

例如：

```text
gap_inner(P)_{bt} =
mean_{i in inner_lower}(y^P_{bti}) - mean_{i in inner_upper}(y^P_{bti})

gap_outer(P)_{bt} =
mean_{i in outer_lower}(y^P_{bti}) - mean_{i in outer_upper}(y^P_{bti})
```

这就得到一个“嘴巴开口高度”的近似标量。

之所以用均值而不是单点，是为了：

- 降低单个点噪声
- 让开口定义更稳

这里它们本身不是监督项，但会被这些地方使用：

- `aperture_loss`
- `gap_l1_loss`
- 以前 teeth 相关约束也会用到

### 4.5 `aperture_loss`

作用：

- 约束嘴巴整体开合幅度

代码入口：

- `0319/src/stage1_0319/losses.py`
- 函数名：`mouth_aperture(coords, topology)`、`aperture_loss(pred, target, topology, valid_mask)`
- 输入 shape：`pred, target = [B, T, 40, 2]`

当前 `mouth_aperture()` 直接等于 `inner_lip_gap()`。

所以 `aperture_loss` 本质是在约束：

- 预测内唇上下开口高度
- 与 GT 内唇上下开口高度一致

公式：

```text
ap(P)_{bt} = gap_inner(P)_{bt}
ap(G)_{bt} = gap_inner(G)_{bt}
L_ap = mean_{b,t} |ap(P)_{bt} - ap(G)_{bt}|
```

有 mask 时：

```text
L_ap = sum_{b,t} m_{bt} * |ap(P)_{bt} - ap(G)_{bt}| / sum_{b,t} m_{bt}
```

它防止的问题是：

- 整体形状轮廓看起来还行
- 但嘴开得太大或太小

它主要压制的错误类型：

- 所有点都“大致在附近”，但嘴的开口量明显偏大
- 开口动作不够，讲话时嘴总是偏紧
- 开口过度，下唇被预测得离上唇太远

### 4.6 `inner_lip_containment_loss`

这是当前结构约束里最“几何逻辑化”的一个。

作用：

- 保证内唇在外唇包络内部

代码入口：

- `0319/src/stage1_0319/losses.py`
- 函数名：`inner_lip_containment_loss(pred, topology, valid_mask)`
- 输入 shape：`pred = [B, T, 40, 2]`

这个 loss 的关键点不是简单按索引一一对应，而是按 x 方向做“软匹配”。

公式上可以写成：

先算上内唇点和外上唇点之间的横向距离：

```text
d^x_{ij} = |x^{inner}_i - x^{outer}_j|
```

然后做 soft matching：

```text
w_{ij} = exp(-12 d^x_{ij}) / sum_k exp(-12 d^x_{ik})
```

再得到与该内唇点对齐的外唇参考边界：

```text
y^{match-upper}_i = sum_j w_{ij} y^{outer-upper}_j
y^{match-lower}_i = sum_j w_{ij} y^{outer-lower}_j
```

代码中的 margin 是 `0.01`，所以 penalty 是：

```text
p^{upper}_i = ReLU(y^{match-upper}_i + 0.01 - y^{inner-upper}_i)
p^{lower}_i = ReLU(y^{inner-lower}_i - (y^{match-lower}_i - 0.01))
```

最终：

```text
L_contain = mean(p^{upper}, p^{lower})
```

计算过程大致是：

1. 取 inner upper / outer upper 的点集
2. 取 inner lower / outer lower 的点集
3. 先算 x 方向距离矩阵
4. 用 softmax 对最近的 outer 点做软匹配
5. 得到每个 inner 点在外唇上的“对应 y 边界”
6. 对越界部分加 ReLU penalty

上唇约束：

- inner upper 不能高于 outer upper 太多

下唇约束：

- inner lower 不能低于 outer lower 太多

直观理解：

- 不是死板地拿第 `k` 个内唇点去对第 `k` 个外唇点
- 而是根据横向位置，给内唇找一个合理外边界

这样更鲁棒，也更符合几何直觉。

它主要压制的错误类型：

- 内唇上缘穿出外唇上缘
- 内唇下缘掉到外唇外面
- 嘴内部轮廓出现“翻面”或“穿模”感

### 4.7 `center_loss`

作用：

- 防止整体中心漂移

代码入口：

- `0319/src/stage1_0319/losses.py`
- 函数名：`center_loss(pred, valid_mask)`
- 输入 shape：`pred = [B, T, 40, 2]`

因为数据集已经做了每帧中心化，所以理想情况下：

- landmark 整体中心应该接近原点

这个 loss 就是在鼓励：

- 预测点集的中心不要偏离太多

它不是拓扑结构本身，但它帮助保持整体几何稳定。

公式：

```text
c_{bt} = (1 / N) * sum_i P[b,t,i]
L_center = mean_{b,t,coord} |c_{bt,coord}|
```

有 mask 时：

```text
L_center = sum_{b,t,coord} m_{bt} * |c_{bt,coord}| / (sum_{b,t} m_{bt} * 2)
```

它主要压制的错误类型：

- 整个嘴型整体往左、往右、往上、往下平移
- 单点相对结构看着还行，但整个口型不在正确中心

### 4.8 `masked_coord_loss`

这个是训练里的主坐标监督项，虽然你刚才主要问的是结构约束，但它是总目标的基底，必须一起写清楚。

代码入口：

- `0319/src/stage1_0319/train.py`
- 函数名：`masked_coord_loss(pred, target, valid_mask)`
- 输入 shape：`pred, target = [B, T, 40, 2]`

公式：

```text
L_coord(all) = mean_{b,t,i,coord} (P[b,t,i,coord] - G[b,t,i,coord])^2
```

带 mask 时：

```text
L_coord(all) =
sum_{b,t,i,coord} m_{bt} * (P[b,t,i,coord] - G[b,t,i,coord])^2
/ (sum_{b,t} m_{bt} * 40 * 2)
```

它主要压制的错误类型：

- 所有 landmark 的总体坐标误差
- 不区分几何结构，先把绝对位置尽量拉回 GT

### 4.9 `velocity_loss`

代码里有这个项，但当前主训练路径里它实际上不起作用。

代码入口：

- `0319/src/stage1_0319/train.py`
- 函数名：`velocity_loss(pred, target, valid_mask)`
- 设计输入 shape：`pred, target = [B, T, 40, 2]`

公式本来是：

```text
V(P)_{b,t} = P[b,t+1] - P[b,t]
V(G)_{b,t} = G[b,t+1] - G[b,t]
L_vel = mean_{b,t,i,coord} (V(P) - V(G))^2
```

但代码第一行就写了：

```python
if pred.shape[1] < 2:
    return pred.new_tensor(0.0)
```

而当前主路径进入它的张量 shape 是 `[B, 1, 40, 2]`，所以：

```text
pred.shape[1] = 1 < 2
```

因此：

```text
L_vel = 0
```

这意味着：

- 配置里虽然有 `loss.velocity`
- 训练日志里虽然会显示 `vel`
- 但当前单帧监督路径下，它对优化没有实际贡献

### 4.10 `gap_l1_loss`

这个更多是监控指标，不是当前总 loss 的主体。

代码入口：

- `0319/src/stage1_0319/losses.py`
- 函数名：`gap_l1_loss(pred_gap, target_gap, valid_mask)`

公式：

```text
L_gap = mean_{b,t} |gap^P_{bt} - gap^G_{bt}|
```

它目前主要用在：

- `inner_gap_l1`
- `outer_gap_l1`

这些值会记录到日志里，用来观察开口量是否对齐，但默认不直接进入当前主损失加权和。

---

## 5. 这些约束在训练里是怎么组合的

文件：

- `0319/src/stage1_0319/train.py`

训练里会先算：

- `coord`
- `inner_coord`
- `outer_coord`
- `center`
- `containment`
- `edge`
- `lap`
- `aperture`
- `vel`
- `inner_gap_l1`
- `outer_gap_l1`

然后再按 config 里的权重做加和。

如果把它写成统一目标函数，当前主路径可以近似记成：

```text
L_total =
λ_coord * L_coord(all)
+ λ_inner * L_coord(inner)
+ λ_outer * L_coord(outer)
+ λ_center * L_center
+ λ_contain * L_contain
+ λ_edge * L_edge
+ λ_lap * L_lap
+ λ_ap * L_ap
```

这里的 `λ_*` 都来自配置里的 loss 权重。

对当前默认配置 [stage1_base.yaml](/home/ser/Wav2vec2.0/0319/configs/stage1_base.yaml) 来说，实际权重大致是：

- `coord = 1.0`
- `inner_coord = 1.0`
- `outer_coord = 0.8`
- `center = 0.1`
- `containment = 0.2`
- `edge = 0.2`
- `laplacian = 0.1`
- `aperture = 0.1`
- `velocity = 0.1`

而这些项现在虽然还在配置里，但主路径等效关闭：

- `teeth = 0.0`
- `inner_teeth = 0.0`
- `outer_teeth = 0.0`
- `ratio = 0.0`
- `closure = 0.0`

还有两个要特别说明：

- `symmetry = 0.05` 配置里有，但当前训练主路径没有把 `symmetry_loss` 加进总 loss
- `accel = 0.02` 配置里有，但当前训练主路径没有实际计算 acceleration loss

这里要注意：

- `inner_gap_l1` 和 `outer_gap_l1` 目前主要是统计监控项
- 真正直接进入总 loss 的，是前面那几项加权和

所以“结构怎么维持”这件事，在训练层面就是：

- 用拓扑定义邻接和上下唇分组
- 再用 geometry-aware loss 反复拉回正确结构

可以把各项的角色粗分成三类：

- 位置拟合主项：`coord`、`inner_coord`、`outer_coord`
- 结构保持项：`edge`、`laplacian`、`containment`
- 几何稳定项：`aperture`、`center`

---

## 6. 它是不是图网络在保持结构

严格说，不是强意义上的图消息传递模型。

当前 decoder 的 `GraphBlock` 更像：

- 对每个节点表示做残差 FFN 变换

它没有在 block 内显式按 `edge(i, j)` 去聚合邻点消息。

所以当前结构保持的主力并不是：

- “GNN 自己懂结构”

而是：

- `topology.py` 里明确写死的结构先验
- `losses.py` 里显式计算的结构 loss

这是非常重要的区分。

当前方法更准确的叫法应该是：

- 带拓扑先验和几何结构损失的 landmark 回归

而不是：

- 完整的图时序动力学模型

---

## 7. 7.4 到底是什么意思

你问得很对：

> 监督的单帧 landmark，不是使用多帧 audio 去对应的么

答案是：

- **是的，输入确实用了多帧 audio**
- **但监督目标仍然只是一帧 landmark**

这两个并不冲突。

---

## 8. 当前样本到底长什么样

`dataset.py` 里每个样本返回的是：

- `audio_window_seq: [W, 768]`
- `coords: [40, 2]`
- `teeth: [1]`
- `valid_mask: [1]`

也就是说，一个样本只对应：

- 一个音频窗口
- 一个目标 landmark 帧

例如 `ctx2` 时：

- 输入是 5 帧 audio 特征窗口
- 输出目标仍然只是中心位置那一帧的嘴型

所以你可以把它理解成：

```text
audio[t-2:t+2] -> landmark[t]
```

更形式化地写，如果音频特征序列记为 `a_t`，landmark 记为 `l_t`，那么单个训练样本就是：

```text
X_t = [a_{t-2}, a_{t-1}, a_t, a_{t+1}, a_{t+2}]
Y_t = l_t
```

这里 `X_t` 的 shape 是：

```text
X_t ∈ R^{W×768}
```

其中：

- `W = 2 * context_frames + 1`
- 如果 `ctx2`，那么 `W = 5`
- 如果 `ctx5`，那么 `W = 11`

而 `Y_t` 的 shape 是：

```text
Y_t ∈ R^{40×2}
```

而不是：

```text
audio[t-2:t+2] -> landmark[t-2:t+2]
```

这就是“单帧监督 + 多帧音频上下文”的准确含义。

更直白地说：

- 输入时间长度是 `W`
- 监督时间长度是 `1`

所以“用了多帧 audio”这件事是真的；
“监督仍然是单帧”这件事也是真的。

---

## 9. 为什么这仍然叫单帧监督

因为训练时 loss 是怎么写的，决定了监督粒度。

在 `train.py` 里，模型输出先是：

- `outputs["coords"]`，shape 大致是 `[B, 40, 2]`

然后它会被写成：

```python
pred_coords_seq = outputs["coords"].unsqueeze(1)
target_coords_seq = batch.coords.unsqueeze(1)
```

这里加上 `unsqueeze(1)`` 之后，shape 变成了：

- `[B, 1, 40, 2]`

重点是这个中间维度长度是 `1`。

也就是进入 loss 的实际张量是：

```text
P ∈ R^{B×1×40×2}
G ∈ R^{B×1×40×2}
```

而不是：

```text
P ∈ R^{B×W×40×2}
G ∈ R^{B×W×40×2}
```

这表示：

- 从 loss 的角度看，每个样本只有 1 个时间步

所以不管输入窗口有多长，监督目标仍然只有中心那一帧。

这就是为什么它叫：

- 单帧 landmark 监督

如果它真的是多帧监督，应该更接近下面这种形态：

```text
pred_seq ∈ R^{B×W×40×2}
target_seq ∈ R^{B×W×40×2}
```

然后 loss 在整个 `W` 维度上一起算。

但当前并不是这样。

---

## 10. 那多帧 audio 起了什么作用

多帧 audio 当然不是白给的，它的作用是：

- 给中心目标帧提供局部上下文

比如当前一帧嘴型到底该张开还是闭合，有时只看当前音频片段不够，前后几帧的过渡信息会帮助判断。

所以多帧 audio 的作用是：

- 帮模型更好预测中心帧
- 提供局部发音过渡上下文
- 缓和单帧音频抖动带来的不确定性

但这不等于模型真的在学习：

- 一整段 landmark 序列的连续运动规律

这两者差别很大。

---

## 11. 为什么这不算真正的时序监督

如果要叫“真正的时序监督”，至少要满足下面一种：

1. 模型直接输出连续多帧 landmark
2. loss 对连续帧之间的关系显式监督
3. velocity / acceleration 等项在真实序列维度上生效

但当前实现里，这几点都没有完整成立。

### 11.1 模型输出不是多帧序列

模型当前输出的是：

- 一个中心时刻的 `coords`

不是一整段 `[B, T, 40, 2]` 的连续预测序列。

### 11.2 velocity loss 在当前主路径里实际上不起作用

`velocity_loss()` 的定义是：

```python
if pred.shape[1] < 2:
    return pred.new_tensor(0.0)
```

而当前训练中：

- `pred_coords_seq.shape[1] == 1`

所以：

- `velocity_loss` 直接返回 `0`

这说明虽然代码里有 velocity loss 这个名字，但当前主训练路径里它并没有真正约束到跨帧速度。

### 11.3 结果

当前模型学到的是：

- “给我一个局部音频窗口，我预测其中中心帧的合理嘴型”

而不是：

- “给我一段音频，我输出整段嘴型运动轨迹，并且训练中显式约束帧间动态连续性”

换句话说，当前优化问题不是：

```text
[a_1, ..., a_T] -> [l_1, ..., l_T]
```

而是反复求解很多个局部样本：

```text
[a_{t-k}, ..., a_t, ..., a_{t+k}] -> l_t
```

---

## 12. 这会带来什么实验现象

这也解释了为什么你会观察到：

- 增大 `ctx` 有时会变好
- 但超过某个范围又不一定继续提升

原因是：

- 大窗口确实提供了更多局部上下文
- 但模型并没有因此自动获得真正更强的时序建模能力

再加上：

- 样本减少
- 有效感受野有限
- 没有真正的时序监督

所以窗口变大不是无限增益。

---

## 13. 用一句最准确的话重新定义当前方法

当前 Stage1 更准确的定义是：

- **带拓扑几何约束的单帧 landmark 回归模型**
- **输入使用局部多帧 audio 上下文**
- **但训练监督仍是单帧目标**

英文直译可以写成：

- `single-frame landmark supervision with local multi-frame audio context`

而不是：

- `sequence-supervised audio-to-landmark model`

---

## 14. 如果以后想变成真正的时序模型，需要改什么

如果以后你希望它真的具备强时序建模能力，通常需要改这几件事：

1. 数据集输出短序列，而不是单帧

例如：

- 输入 `[B, T, W, 768]`
- 目标 `[B, T, 40, 2]`

2. 模型输出连续多帧 landmark

而不是只输出中心帧。

3. velocity / acceleration loss 在真实时间维上生效

也就是让：

- `pred.shape[1] >= 2`

成为常态，而不是目前的 `1`。

4. 可选地加入更强的 temporal module

例如：

- temporal conv stack
- transformer
- recurrent block
- sequence decoder

但这已经属于下一阶段的建模升级，不是当前这版 Stage1 的范围。

---

## 15. 这份补充文档对应的最关键理解

如果只记一条，请记这一句：

- **当前结构靠拓扑定义 + 几何 loss 维持**
- **当前时间信息靠局部 audio 窗口提供**
- **当前监督目标仍然只有单帧 landmark**

这三点一起，才是这套实现最准确的技术定义。

---

## 16. 补充：从数据到 loss 的完整张量流

这一节把当前 Stage1 主路径的张量流完整写一遍。

### 16.1 dataset 输出什么

`Stage1Dataset.__getitem__()` 最终返回：

- `audio_window_seq: [W, 768]`
- `coords: [40, 2]`
- `teeth: [1]`
- `valid_mask: [1]`

其中：

- `W = 2 * context_frames + 1`
- `coords` 在读出后已经做过每帧中心化
- `teeth` 现在只是兼容字段，Stage1 主训练已不再使用

### 16.2 dataloader 拼 batch 之后

进入模型前的 batch shape 可以理解为：

```text
audio_window_seq = [B, W, 768]
coords            = [B, 40, 2]
teeth             = [B, 1]
valid_mask        = [B, 1]
```

### 16.3 audio encoder 做了什么

文件：

- [audio_encoder.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/models/audio_encoder.py)

`AudioContextEncoder` 的结构是：

1. 先对每一帧 `768` 维音频特征做线性投影到 `hidden_dim`
2. 再在窗口维上做两层 `Conv1d(kernel_size=3, padding=1)`
3. 最后只取窗口中心位置的 hidden token

更形式化一点：

```text
X ∈ R^{B×W×768}
-> frame_proj
H0 ∈ R^{B×W×H}
-> temporal conv stack
H1 ∈ R^{B×W×H}
-> take center token
h_center ∈ R^{B×H}
```

所以虽然输入有 `W` 帧，encoder 最终输出的是一个中心聚合后的向量，而不是整段序列特征。

### 16.4 structured decoder 做了什么

文件：

- [structured_decoder.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/models/structured_decoder.py)

decoder 流程可以写成：

```text
h_center ∈ R^{B×D}
-> audio_to_node
node_cond ∈ R^{B×1×node_dim}
-> broadcast 到每个 landmark node
nodes ∈ R^{B×40×node_dim}
-> graph blocks
nodes' ∈ R^{B×40×node_dim}
-> coord_head
coords ∈ R^{B×40×2}
```

这里的 `GraphBlock` 并不是显式按邻接边做消息传递，而是逐节点残差 FFN：

```text
x -> x + FFN(x)
```

所以它更像“每个节点的条件变换”，不是标准 GNN message passing。

### 16.5 进入 loss 前发生了什么

在 `train.py` 里：

```python
pred_coords_seq = outputs["coords"].unsqueeze(1)
target_coords_seq = batch.coords.unsqueeze(1)
valid_seq = batch.valid_mask.unsqueeze(1)
```

所以：

```text
outputs["coords"]   = [B, 40, 2]
pred_coords_seq     = [B, 1, 40, 2]
target_coords_seq   = [B, 1, 40, 2]
valid_seq           = [B, 1]
```

这一步非常关键，因为它说明：

- 模型虽然吃了 `W` 帧 audio
- 但 loss 比较的是 `1` 帧 landmark

### 16.6 当前主损失到底怎么算

主路径中实际参与优化的量是：

```text
coord
inner_coord
outer_coord
center
containment
edge
lap
aperture
vel
```

但这里要再次强调：

- `vel` 当前恒等于 `0`
- `teeth / inner_teeth / outer_teeth / ratio / closure` 也都被置为 `0`

所以真正有效的优化目标，等价于：

```text
L_total =
1.0 * coord
+ 1.0 * inner_coord
+ 0.8 * outer_coord
+ 0.1 * center
+ 0.2 * containment
+ 0.2 * edge
+ 0.1 * lap
+ 0.1 * aperture
```

这里数值是以当前默认配置为准。

---

## 17. 补充：40 个点的拓扑和分组到底是什么

这一节把 `topology.py` 里真正影响 loss 的点集整理出来。

文件：

- [topology.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/topology.py)

### 17.1 外唇轮廓点集合

`outer_nodes` 由 `outer_adj` 自动导出，包含这些点：

```text
0, 3, 4, 5, 6, 7, 12, 15, 17, 19, 20, 22, 23, 24, 25, 30, 33, 35, 37, 38
```

这些点主要用于：

- 外唇坐标监督 `outer_coord`
- 外唇开口量 `outer_lip_gap`
- `edge_length_loss`
- `laplacian_loss`
- `inner_lip_containment_loss` 中的 outer 边界参考

### 17.2 内唇轮廓点集合

`inner_nodes` 由 `inner_adj` 自动导出，包含这些点：

```text
1, 2, 8, 9, 10, 11, 13, 14, 16, 18, 21, 26, 27, 28, 29, 31, 32, 34, 36, 39
```

这些点主要用于：

- 内唇坐标监督 `inner_coord`
- 内唇开口量 `inner_lip_gap`
- `edge_length_loss`
- `laplacian_loss`
- `inner_lip_containment_loss`

### 17.3 上唇 / 下唇分组

`inner_upper_nodes`：

```text
1, 11, 10, 9, 21, 8, 26, 39, 27, 28, 29
```

`inner_lower_nodes`：

```text
13, 18, 14, 16, 34, 32, 36, 31, 2
```

`outer_upper_nodes`：

```text
0, 4, 5, 6, 20, 7, 25, 38, 24, 23, 22
```

`outer_lower_nodes`：

```text
12, 19, 15, 17, 35, 33, 37, 30, 3
```

这些分组会直接参与：

- `inner_lip_gap`
- `outer_lip_gap`
- `aperture_loss`
- `inner_lip_containment_loss`

### 17.4 contour edge 到底是什么

`edge_length_loss` 和 `laplacian_loss` 用的不是所有边，而是：

```text
contour_edges = outer_loop + inner_loop
```

也就是说：

- 用到的是外唇轮廓边
- 加上内唇轮廓边
- 不包含 `cross_adj` 那两条桥接边

这点很重要，因为它意味着当前“结构保持”的重点是：

- 保持内唇轮廓自身
- 保持外唇轮廓自身

而不是强行把内外唇之间通过很多边焊死。

### 17.5 cross edge 的角色

`cross_adj` 里只有：

```text
7 <-> 8
25 <-> 26
```

但当前 `edge_length_loss` / `laplacian_loss` 用的是 `contour_edges` 和 `contour_adjacency`，不包含这些 cross 边。

所以 `cross_adj` 在当前主训练路径里不是结构约束主力，更多是拓扑定义里的补充信息。

### 17.6 symmetry_pairs 的角色

`symmetry_pairs` 包含左右镜像点对，比如：

```text
(0,1), (3,2), (4,22), (5,23), ...
```

代码里虽然定义了 `symmetry_loss`，但当前训练主路径没有把它加进总 loss。

所以现阶段：

- “左右对称”是代码里有潜在支持
- 但不是当前优化目标的显式部分

---

## 18. 补充：每个 loss 对应哪些几何现象

这一节不写公式，只写“看视频时你会观察到什么”。

### 18.1 只看 `coord` 容易出现什么

如果只有全局坐标 MSE，而没有结构约束，常见现象是：

- 点大致落在正确区域
- 但嘴唇局部轮廓松散
- 内唇可能会轻微穿出外唇
- 开口量可能不稳定

也就是“平均位置差不多，但嘴型不够像嘴型”。

### 18.2 `edge` 在修什么

它主要修：

- 嘴角过分外扩
- 某段嘴唇被压扁
- 外轮廓长度比例失衡

你可以把它理解成：

- 在约束“每条折线段不要乱伸缩”

### 18.3 `laplacian` 在修什么

它主要修：

- 局部突然冒出的尖角
- 某一点相对周围点不自然地突出
- 轮廓看上去发硬、发折

你可以把它理解成：

- 在约束“局部弯曲模式不要变形”

### 18.4 `containment` 在修什么

它主要修：

- 内唇跑到外唇外面
- 嘴内部轮廓翻出边界
- 某些大开口帧里内唇上下边越界

这是当前最直接的“防穿模”约束。

### 18.5 `aperture` 在修什么

它主要修：

- 嘴张得不够
- 嘴张得过头
- 明明轮廓位置差不多，但开口量不对

它更多是在控制“开口标量”而不是完整轮廓形状。

### 18.6 `center` 在修什么

它主要修：

- 整个嘴型整体漂移
- 口型中心偏离原点

这不是形状约束，但能让训练更稳。

### 18.7 `inner_coord` / `outer_coord` 为什么要拆开

因为全局 `coord` 容易平均掉局部误差。

拆开后可以让训练同时关注：

- 嘴外轮廓是否贴合
- 嘴内部开口是否贴合

这样通常比只用一个全局 `coord` 更稳。

---

## 19. 补充：当前配置项里哪些是真的，哪些只是挂着

为了避免以后再混淆，这里直接把当前状态写死。

### 19.1 真的在用的

当前 Stage1 主路径里，真正影响优化的主要项是：

- `coord`
- `inner_coord`
- `outer_coord`
- `center`
- `containment`
- `edge`
- `laplacian`
- `aperture`

### 19.2 名字还在，但当前等效关闭的

- `teeth`
- `inner_teeth`
- `outer_teeth`
- `ratio`
- `closure`

这些项在主路径里现在都被直接置零。

### 19.3 配置里有，但当前训练主路径没真正接入的

- `symmetry`
- `accel`

这两个目前不会实质影响总 loss。

### 19.4 写在 loss 里，但当前单帧路径无效的

- `velocity`

原因不是权重为 0，而是：

- 当前进入 `velocity_loss` 的时间维长度是 `1`
- 因此它直接返回 `0`

这和“配置关闭”不是一回事，而是“数学上算不出来序列速度”。

---

## 20. 补充：为什么这是 many-to-one，不是 many-to-many

把它写成最直接的对照：

### 20.1 当前这版

```text
[a_{t-k}, ..., a_t, ..., a_{t+k}] -> l_t
```

特点：

- 输入有局部时间窗口
- 输出只有中心帧
- loss 只监督中心帧

### 20.2 真正的序列监督

```text
[a_{t-k}, ..., a_t, ..., a_{t+k}] -> [l_{t-k}, ..., l_t, ..., l_{t+k}]
```

特点：

- 输入是一段
- 输出也是一段
- loss 在整段时间维上计算
- velocity / accel 等时序项会真的生效

### 20.3 当前方法的本质

所以当前方法最准确的定义不是：

- “序列到序列的音频到嘴型预测”

而是：

- “局部多帧音频条件下的中心帧 landmark 回归”

---

## 21. 补充：为什么 `ctx` 增大不一定持续变好

这部分也一起写清楚，避免以后又回头问。

### 21.1 `ctx` 增大意味着什么

如果：

- `ctx = 1`，那么 `W = 3`
- `ctx = 2`，那么 `W = 5`
- `ctx = 5`，那么 `W = 11`

也就是说，模型每次看到的音频上下文变宽了。

### 21.2 但输出目标没有变

不管 `ctx` 是多少，监督目标仍然是：

```text
l_t
```

不是：

```text
[l_{t-k}, ..., l_t, ..., l_{t+k}]
```

所以更大的窗口并不会自动把问题变成“序列建模”。

### 21.3 样本还会减少

因为要形成完整窗口，训练时首尾各丢掉 `context_frames` 帧。

所以窗口越大：

- 能保留的中心帧越少
- 短片段更容易被过滤

这会减少可用训练样本。

### 21.4 encoder 的有效利用能力也有限

当前 encoder 是两层 `kernel_size=3` 的 temporal conv，再取中心 token。

这说明：

- 输入窗口虽然可以继续增大
- 但模型不一定能同样高效地利用更远的上下文

所以实验上出现：

- `ctx2` 比 `ctx1` 好
- 再继续增大不一定更好

是完全合理的。

---

## 22. 最终总结

如果把当前 Stage1 压缩成一段最完整但仍准确的话，就是：

当前系统先从 `wav2vec2 layer6` 特征中取一个以目标帧为中心的局部音频窗口，经过两层时域卷积后只保留中心位置的音频表征，再把这个中心表征条件化到 40 个 landmark 节点上，输出单帧嘴部坐标。训练时真正参与优化的主体是全局坐标项、内外唇子集坐标项、边长约束、Laplacian 局部形状约束、内唇包络约束、开口量约束和中心稳定项；teeth 相关项当前关闭，velocity 项在单帧监督路径下也实际无效。因此，这不是一个真正的序列监督模型，而是一个带拓扑先验和几何结构约束的单帧 landmark 回归模型，只不过输入使用了局部多帧 audio 上下文。
