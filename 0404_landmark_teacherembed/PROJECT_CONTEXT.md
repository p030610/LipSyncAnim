# 0404 Landmark TeacherEmbed Context

## 这是什么

`0404_landmark_teacherembed` 是基于 `0325` 重新起的一套 Stage1 目录。

它保持：

- `0325` 的 5 帧音频窗口
- `0325` 的结构化 landmark 解码方式
- `0325` 的 geometry 主任务训练框架

只额外增加一个输出：

- `teacher embedding`

也就是现在的目标变成：

- `audio -> 80D landmark + 768D teacher embedding`

而不是 `0325` 那种只做 landmark。

---

## 为什么单独起目录

原因很简单：

- 你希望这条线“干净、可解释”
- 不想在原 `0325` 上继续叠补丁
- 同时又想和 `multimodal_embedding` 的重 full-face 路线对接

而那条 full-face 路线除了 geometry，还要求：

- `pred_teacher_embed_sequence.npy`

所以这里的任务就是：

- 把 `0325` 扩成一个能输出 teacher embedding 的 clean Stage1

---

## 当前定义

输入：

- 音频特征：`data/processed/features_layer6`
- 单帧维度：`768`
- 上下文：`context_frames = 2`
- 实际窗口：`5` 帧

监督：

- landmark GT：来自 `0319/frontalized_facial81_with_only_trainsets`
- teacher embedding GT：来自 `final_all_embeds.npy`

输出：

- `coords`: `40 x 2`
- `geometry`: `80D + 1D teeth占位`
- `teacher_embed`: `768D`

注意：

- 当前这版仍然以 landmark 为主任务
- teeth 这里仍保持兼容占位，不在这个目录里单独作为主训练目标
- 真正的 teeth 主任务仍在 `0404_teeth`

---

## 和其他目录的关系

### 和 0325 的关系

可以理解成：

- `0325`：`audio -> landmark`
- `0404_landmark_teacherembed`：`audio -> landmark + teacher_embed`

### 和 0404_teeth 的关系

可以理解成：

- `0404_teeth`：专门预测 `teeth 0/1`
- `0404_landmark_teacherembed`：专门补齐 `teacher embedding`

如果要拼成一条更重的 full-face 上游，理论上会需要：

- `0325 / 0404_landmark_teacherembed` 提供 landmark + teacher embedding
- `0404_teeth` 提供 teeth

### 和 multimodal_embedding 的关系

这个目录的存在意义就是为了更干净地对接 `multimodal_embedding` 的重 full-face 路线。

那条路线需要：

- `geometry 81D`
- `pred_teacher_embed_sequence.npy`

这里主要解决的是后者。

---

## 关键文件

- `configs/stage1_base.yaml`
- `scripts/train_stage1.sh`
- `src/stage1_0319/dataset.py`
- `src/stage1_0319/train.py`
- `src/stage1_0319/infer.py`
- `src/stage1_0319/models/stage1_model.py`

---

## 当前实现要点

### 数据集

`dataset.py` 现在除了原来的：

- `audio_window_seq`
- `coords`
- `teeth`

还会读：

- `teacher_embed`
- `teacher_valid`

teacher 数据来自：

- `final_all_embeds.npy`

### 模型

`stage1_model.py` 在 `0325` 的基础上新增：

- `teacher_embed_head`

所以前向输出现在包含：

- `latent`
- `coords`
- `teeth`
- `geometry`
- `teacher_embed`

### 训练

`train.py` 里新增：

- `teacher cosine loss`

也就是：

- 原 landmark 几何损失继续保留
- 再加一个 teacher 对齐损失

### 推理

`infer.py` 现在会额外导出：

- `pred_teacher_embed_sequence.npy`

这样它就能作为后续重 full-face 路线的条件输入之一。

---

## 当前建议

如果下次重新进入这个目录，先看：

1. `configs/stage1_base.yaml`
2. `src/stage1_0319/dataset.py`
3. `src/stage1_0319/models/stage1_model.py`
4. `src/stage1_0319/train.py`
5. `src/stage1_0319/infer.py`
