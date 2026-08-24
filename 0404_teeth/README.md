# 0404 Teeth Classifier

这个目录从 `0325` 独立拆出，只做一件事：

- 输入音频特征
- 预测第 `81` 维 `teeth score`
- 将标签规则固定为 `teeth > 0 => 1`，`teeth == 0 => 0`

目录说明：

- `configs/teeth_cls.yaml`: 二分类训练配置
- `scripts/train_teeth_cls.sh`: 训练入口
- `src/teeth_0404/`: 代码实现

当前实现：

- 复用音频编码器
- 使用独立的二分类头输出 `0/1`
- 训练指标包含 `loss / accuracy / precision / recall / f1`
