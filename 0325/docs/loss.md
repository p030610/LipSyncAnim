# Stage1 Key Loss Formulas

这份文档单独整理 Stage1 当前最关键的 5 个几何约束项，只写：

- 符号定义
- 实际 loss 公式
- 对应代码函数
- 输入张量 shape

对应代码文件：

- [losses.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/losses.py)
- [topology.py](/home/ser/Wav2vec2.0/0319/src/stage1_0319/topology.py)

---

## 1. 统一符号

设：

- `B` 是 batch size
- `T` 是时间维长度
- `N = 40` 是 landmark 点数
- `P ∈ R^{B×T×N×2}` 是预测坐标
- `G ∈ R^{B×T×N×2}` 是 GT 坐标
- `P[b,t,i] = (x^P_{bti}, y^P_{bti})`
- `G[b,t,i] = (x^G_{bti}, y^G_{bti})`
- `m_{bt} ∈ {0,1}` 是帧有效标记，对应 `valid_mask`
- `E` 是 `topology.contour_edges`
- `N(i)` 是点 `i` 的邻居集合，对应 `topology.contour_adjacency[i]`

当前训练主路径里，虽然这些函数都支持一般形式的 `[B, T, 40, 2]`，但实际传入的往往是：

```text
P, G ∈ R^{B×1×40×2}
```

因为训练时会先做：

```python
pred_coords_seq = outputs["coords"].unsqueeze(1)
target_coords_seq = batch.coords.unsqueeze(1)
```

---

## 2. `edge_length_loss`

代码函数：

- `edge_length_loss(pred, target, topology, valid_mask)`

输入 shape：

```text
pred, target ∈ R^{B×T×40×2}
```

### 2.1 定义

对每条轮廓边 `(i,j) ∈ E`，预测边长和 GT 边长分别定义为：

```text
d^P_{bt,ij} = ||P[b,t,i] - P[b,t,j]||_2
d^G_{bt,ij} = ||G[b,t,i] - G[b,t,j]||_2
```

单条边的误差为：

```text
e^{edge}_{bt,ij} = |d^P_{bt,ij} - d^G_{bt,ij}|
```

### 2.2 Loss 公式

无 mask 时：

```text
L_edge = mean_{b,t,(i,j)∈E} e^{edge}_{bt,ij}
```

有 `valid_mask` 时：

```text
L_edge =
sum_{b,t,(i,j)∈E} m_{bt} * | ||P[b,t,i]-P[b,t,j]||_2 - ||G[b,t,i]-G[b,t,j]||_2 |
/ (sum_{b,t} m_{bt} * |E|)
```

### 2.3 含义

这个 loss 直接约束：

- 相邻 landmark 点之间的边长接近 GT

它管的是：

- 嘴唇轮廓每一段线段不要被拉得过长
- 也不要被压得过短

---

## 3. `laplacian_loss`

代码函数：

- `laplacian_coordinates(coords, topology)`
- `laplacian_loss(pred, target, topology, valid_mask)`

输入 shape：

```text
pred, target ∈ R^{B×T×40×2}
```

### 3.1 Laplacian 坐标定义

对点 `i`，它的邻居集合记为 `N(i)`。

预测点的 Laplacian 坐标定义为：

```text
Lap(P)_{bti} = P[b,t,i] - (1 / |N(i)|) * sum_{j∈N(i)} P[b,t,j]
```

GT 的 Laplacian 坐标定义为：

```text
Lap(G)_{bti} = G[b,t,i] - (1 / |N(i)|) * sum_{j∈N(i)} G[b,t,j]
```

### 3.2 Loss 公式

代码里使用的是逐分量 `L1`：

```text
L_lap = mean_{b,t,i,coord} |Lap(P)_{bti,coord} - Lap(G)_{bti,coord}|
```

展开写就是：

```text
L_lap =
mean_{b,t,i} (
|Lap(P)_{bti,x} - Lap(G)_{bti,x}|
+ |Lap(P)_{bti,y} - Lap(G)_{bti,y}|
)
```

有 `valid_mask` 时：

```text
L_lap =
sum_{b,t,i,coord} m_{bt} * |Lap(P) - Lap(G)|
/ (sum_{b,t} m_{bt} * N * 2)
```

### 3.3 含义

这个 loss 约束的是：

- 每个点相对其邻域均值的位置关系

它不是约束绝对坐标，而是在约束：

- 局部弯曲
- 局部轮廓形状
- 某个点是否相对邻居“鼓出来”或“塌进去”

---

## 4. `inner_lip_containment_loss`

代码函数：

- `inner_lip_containment_loss(pred, topology, valid_mask)`

输入 shape：

```text
pred ∈ R^{B×T×40×2}
```

它会用到这些点集：

- `inner_upper_nodes`
- `inner_lower_nodes`
- `outer_upper_nodes`
- `outer_lower_nodes`

### 4.1 上下唇点集

设：

- 上内唇点为 `I_u`
- 下内唇点为 `I_l`
- 上外唇点为 `O_u`
- 下外唇点为 `O_l`

### 4.2 软匹配定义

对某个上内唇点 `i ∈ I_u` 和上外唇点 `j ∈ O_u`，先定义横向距离：

```text
d^x_{ij} = |x^{inner}_i - x^{outer}_j|
```

再做 softmax 匹配：

```text
w_{ij} = exp(-12 d^x_{ij}) / sum_{k∈O_u} exp(-12 d^x_{ik})
```

于是该内唇点对应的外唇参考上边界为：

```text
y^{match-upper}_i = sum_{j∈O_u} w_{ij} y^{outer-upper}_j
```

下唇同理：

```text
w'_{ij} = exp(-12 |x^{inner}_i - x^{outer}_j|) / sum_{k∈O_l} exp(-12 |x^{inner}_i - x^{outer}_k|)
y^{match-lower}_i = sum_{j∈O_l} w'_{ij} y^{outer-lower}_j
```

### 4.3 Penalty 定义

代码中 margin 固定为 `0.01`。

对上内唇点：

```text
p^{upper}_i = ReLU(y^{match-upper}_i + 0.01 - y^{inner-upper}_i)
```

对下内唇点：

```text
p^{lower}_i = ReLU(y^{inner-lower}_i - (y^{match-lower}_i - 0.01))
```

### 4.4 Loss 公式

最终 loss 就是把上、下唇 penalty 拼起来取 masked mean：

```text
L_contain = mean(p^{upper}, p^{lower})
```

更完整地写：

```text
L_contain =
mean_{b,t,i∈I_u} ReLU(y^{match-upper}_{bti} + 0.01 - y^{inner-upper}_{bti})
+
mean_{b,t,i∈I_l} ReLU(y^{inner-lower}_{bti} - (y^{match-lower}_{bti} - 0.01))
```

有 `valid_mask` 时，按有效帧做 masked mean。

### 4.5 含义

这个 loss 约束的是：

- 内唇要落在外唇包络内部

它不是简单按点序号硬配对，而是：

- 先按 `x` 方向找最匹配的外唇位置
- 再检查内唇是否越界

所以它本质上是在做：

- 软几何包络约束

---

## 5. `aperture_loss`

代码函数：

- `inner_lip_gap(coords, topology)`
- `mouth_aperture(coords, topology)`
- `aperture_loss(pred, target, topology, valid_mask)`

输入 shape：

```text
pred, target ∈ R^{B×T×40×2}
```

### 5.1 开口量定义

当前代码里：

```text
mouth_aperture(coords) = inner_lip_gap(coords)
```

而 `inner_lip_gap` 定义为：

```text
gap_inner(P)_{bt} =
mean_{i∈inner_lower}(y^P_{bti}) - mean_{i∈inner_upper}(y^P_{bti})
```

GT 同理：

```text
gap_inner(G)_{bt} =
mean_{i∈inner_lower}(y^G_{bti}) - mean_{i∈inner_upper}(y^G_{bti})
```

### 5.2 Loss 公式

```text
L_ap = mean_{b,t} |gap_inner(P)_{bt} - gap_inner(G)_{bt}|
```

有 `valid_mask` 时：

```text
L_ap =
sum_{b,t} m_{bt} * |gap_inner(P)_{bt} - gap_inner(G)_{bt}|
/ sum_{b,t} m_{bt}
```

### 5.3 含义

这个 loss 约束的是：

- 上下唇开口量

更准确地说，它约束的是：

- 预测的内唇上下平均间距，要接近 GT 的内唇上下平均间距

所以它控制的是：

- “嘴张开了多少”

而不是完整的轮廓形状本身。

---

## 6. `coord_loss_for_nodes`

代码函数：

- `coord_loss_for_nodes(pred, target, node_indices, valid_mask)`

输入 shape：

```text
pred, target ∈ R^{B×T×40×2}
```

其中 `node_indices` 在训练里通常传：

- `topology.inner_nodes`
- `topology.outer_nodes`

### 6.1 子集坐标误差定义

设某个监督节点子集为 `S`，则：

```text
P_S = P[..., S, :]
G_S = G[..., S, :]
```

代码中误差定义是逐坐标的平方误差：

```text
e^{coord}_{bti,coord} = (P[b,t,i,coord] - G[b,t,i,coord])^2
```

### 6.2 Loss 公式

无 mask 时：

```text
L_coord(S) = mean_{b,t,i∈S,coord} (P[b,t,i,coord] - G[b,t,i,coord])^2
```

有 `valid_mask` 时：

```text
L_coord(S) =
sum_{b,t,i∈S,coord} m_{bt} * (P[b,t,i,coord] - G[b,t,i,coord])^2
/ (sum_{b,t} m_{bt} * |S| * 2)
```

### 6.3 在训练里的两个具体版本

内唇版本：

```text
L_inner = L_coord(inner_nodes)
```

外唇版本：

```text
L_outer = L_coord(outer_nodes)
```

### 6.4 含义

这个 loss 约束的是：

- 指定点集本身的绝对坐标误差

它和 `edge_length_loss`、`laplacian_loss` 的区别是：

- `coord_loss_for_nodes` 直接看节点位置对不对
- `edge_length_loss` 看边长对不对
- `laplacian_loss` 看局部相对几何关系对不对

---

## 7. 这 5 个 loss 的角色区别

把它们放在一起看：

### 7.1 `coord_loss_for_nodes`

管的是：

- 节点本身坐标是否贴近 GT

### 7.2 `edge_length_loss`

管的是：

- 相邻点之间的长度是否合理

### 7.3 `laplacian_loss`

管的是：

- 一个点相对周围邻点的局部几何关系是否合理

### 7.4 `inner_lip_containment_loss`

管的是：

- 内唇是否被外唇包住

### 7.5 `aperture_loss`

管的是：

- 嘴的开口量是否合理

所以它们并不是重复的，而是在不同层面约束嘴型：

- 点位层面
- 边长层面
- 局部形状层面
- 包络层面
- 开口标量层面

---

## 8. 当前训练中它们怎么进入总 loss

结合当前默认配置，大致可写成：

```text
L_total =
1.0 * L_coord(all)
+ 1.0 * L_coord(inner_nodes)
+ 0.8 * L_coord(outer_nodes)
+ 0.2 * L_edge
+ 0.1 * L_lap
+ 0.2 * L_contain
+ 0.1 * L_ap
+ 0.1 * L_center
```

注意：

- 这里列的是当前真正有效的主体项
- `velocity` 在当前单帧训练路径下实际为 `0`
- teeth 相关项当前关闭
