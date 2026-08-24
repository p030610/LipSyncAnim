# Architecture

## Goal

重写 Stage1，使模型显式建模：

- landmark 的空间拓扑结构
- teeth 预测
- 多帧音频上下文

## Data Contract

- Audio feature root: `data/processed/features_layer6`
- Audio feature shape: `(Ta, 768)`
- Geometry target shape: `(Tv, 81)`
- Landmark layout:
  - `0:20`: outer lip
  - `20:40`: inner lip
  - `40 x 2`: xy coordinates
  - `80`: teeth score

## Proposed Stack

1. `AudioContextEncoder`
   - 输入 `[B, T, W, 768]`
   - 对局部窗口建模
   - 输出 `[B, T, D]`

2. `TemporalEncoder`
   - 对整段 token 建模
   - 输出 `[B, T, D]`

3. `StructuredLandmarkDecoder`
   - 维护 40 个 landmark nodes
   - 使用图结构或 query-based 节点解码
   - 输出 `[B, T, 40, 2]`

4. `TeethHead`
   - 从时序特征预测 `[B, T, 1]`

## Spatial Modeling

不再使用单层 `Linear -> 81` 作为核心几何头。

推荐结构：

- 以 `mean shape` 作为初始模板
- 预测每个节点的 `delta`
- 使用 contour edges + symmetry edges 建图
- 通过 2 到 4 层 message passing 更新节点状态

## Temporal Modeling

时间上下文分两层：

- local context: 单帧周围窗口
- sequence context: 连续帧序列

这样可以同时处理：

- 局部发音过渡
- 跨帧运动连续性

## Loss Plan

- `coord_loss`: 节点坐标监督
- `teeth_loss`: teeth 标量监督
- `edge_loss`: 邻接边长度约束
- `symmetry_loss`: 左右对称约束
- `velocity_loss`: 一阶时序约束
- `accel_loss`: 二阶时序约束
- `aperture_loss`: 嘴部开合监督

## Non-Goals For This Scaffold

当前骨架不包含：

- 完整训练实现
- 数据预处理迁移
- 旧模型兼容加载
