# 0404 Teeth Project Context

## 这是什么

`0404_teeth` 是从 `0325` 拆出来的独立目录，只做一个任务：

- 预测第 `81` 维 `teeth score`
- 训练目标是二分类：
  - `teeth > 0 => 1`
  - `teeth == 0 => 0`

## 任务边界

这个目录不再做 `80` 维 geometry 的主任务训练。

这里的核心目标是：

- 输入音频，或者音频 + geometry
- 输出单个 `teeth` 二分类结果

## 必须记住的设计约束

### 1. 音频输入必须和 0325 对齐

不要轻易改这个：

- `context_frames = 2`
- 输入窗口大小 = `5`
- 音频输入来自 `data/processed/features_layer6`
- 单帧音频特征维度 = `768`

这条约束在很多轮讨论里都被强调过。

### 2. 评估目标有两种

这个目录里尝试过两种切分逻辑：

- `video`：按视频切分，更严格，更适合跨视频泛化
- `random_frame`：按帧随机切分，更适合“全见过分布内预测”

后来用户明确说明：

- 当前目标不是 leave-one-video 式泛化
- 而是“全见过，再预测”

所以当前主线评估应以：

- `split_mode=random_frame`

为主。

## 当前主线版本

当前代码主线是：

- `geometry80 + audio_window -> teeth`

也就是：

- 输入中心帧的真值前 `80` 维 geometry
- 再额外输入与 `0325` 对齐的 5 帧 audio window
- 输出 `teeth` 二分类

日志里会打印：

- `model_input=geometry80 + audio_window`

## 为什么会变成这个版本

已经尝试过多轮方案：

### 1. 纯 audio

效果不够强。

在更严格设置下，只能到较低水平。

### 2. audio + geometry80

这是最有效的方向之一。

原因：

- `teeth` 和前 `80` 维 mouth geometry 强相关
- 单靠 audio 不够稳定

### 3. audio + geometry80 + 手工长度/比例特征

试过，但收益很小，甚至不稳定。

结论：

- 原始 `geometry80` 本身已经携带了足够多的形状信息
- 继续堆手工长度、gap、ratio 之类，帮助不大

### 4. audio + geometry80 + laplacian(geometry80)

也试过，整体不如 `audio + geometry80` 稳定。

结论：

- laplacian 特征没有带来决定性提升

## 当前最好结果

### 如果按 video split

最佳结果大概在：

- `val_acc ~ 0.86`
- `val_f1 ~ 0.92`

说明：

- geometry80 非常有帮助
- 但跨视频泛化仍有上限

### 如果按 random_frame split

当前最好的结果明显更高，也更符合当前目标：

- 最佳原始 `val_acc = 0.9395`
- 最佳原始 `val_f1 = 0.9617`

最佳点大致在：

- `epoch = 33`

这说明：

- 在“全见过数据域内预测”的设定下
- `geometry80 + audio_window -> teeth`
已经达到用户期望区间

## 当前目录里最重要的文件

- `configs/teeth_cls.yaml`
- `scripts/train_teeth_cls.sh`
- `src/teeth_0404/dataset.py`
- `src/teeth_0404/train_teeth_cls.py`
- `src/teeth_0404/models/audio_encoder.py`
- `src/teeth_0404/models/teeth_classifier.py`
- `EXPERIMENT_SUMMARY.md`

## 训练命令

默认正式训练：

```bash
cd /home/shikuawo/Wav2vec2.0/0404_teeth
bash scripts/train_teeth_cls.sh
```

显式指定随机帧切分：

```bash
cd /home/shikuawo/Wav2vec2.0/0404_teeth
PYTHONPATH=src python -m teeth_0404.train_teeth_cls --config configs/teeth_cls.yaml --split-mode random_frame
```

显式指定按视频切分：

```bash
cd /home/shikuawo/Wav2vec2.0/0404_teeth
PYTHONPATH=src python -m teeth_0404.train_teeth_cls --config configs/teeth_cls.yaml --split-mode video
```

## 重新进入这个项目时的最短记忆

如果下次完全忘了上下文，先记住这几句：

1. `0404_teeth` 只做 `teeth` 二分类。
2. 音频窗口必须和 `0325` 一致，`context_frames = 2`。
3. 纯 audio 不够，`geometry80 + audio_window` 才是主线。
4. 当前用户目标更偏向 `random_frame`，不是 leave-one-video。
5. 当前主线最好结果已经到大约 `93.95% val_acc`（随机帧切分）。

## 推荐重新阅读顺序

下次重新接手时，优先看：

1. `PROJECT_CONTEXT.md`
2. `EXPERIMENT_SUMMARY.md`
3. `src/teeth_0404/train_teeth_cls.py`
4. `src/teeth_0404/dataset.py`
5. `src/teeth_0404/models/teeth_classifier.py`

