# 0404 Landmark TeacherEmbed

这个目录是按 `0325` 的方式单独拉出来的一套 Stage1 重训版本。

目标：

- 输入音频特征
- 预测 `80D landmark`
- 额外预测 `768D teacher embedding`
- 保持 `0325` 的窗口机制、数据组织方式和结构化 landmark 主任务不变

核心变化只有一个：

- 从 `0325` 的纯 landmark 版本
- 改成 `landmark + teacher_embed` 联合输出版本

当前输出：

- `pred_coords.npy`
- `pred_geometry_sequence.npy`
- `pred_teacher_embed_sequence.npy`

目录说明：

- `configs/`: 训练配置
- `scripts/`: 训练脚本
- `src/stage1_0319/`: 主实现代码
- `docs/`: 保留自 `0325` 的参考文档

推荐入口：

- `configs/stage1_base.yaml`
- `scripts/train_stage1.sh`
- `src/stage1_0319/train.py`
- `src/stage1_0319/infer.py`
