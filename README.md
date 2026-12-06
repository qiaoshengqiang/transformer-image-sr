# 轻量 Transformer 图像超分辨率（32×32 → 64×64）

第二阶段实验：用一个小型 **Patch Transformer** 学习 32×32 RGB 到 64×64 RGB 的直接映射。
输入被切成 64 个 4×4 patch（48 维 token），模型一次性输出 64 个 8×8 patch
（192 维 token），再按原空间位置拼回 64×64 图像。没有卷积、没有自回归生成、
没有外部超分预训练权重。

- 参数：**4,817,344**（目标约 5M，偏差 −3.65%）
- 结构：6 层、4 头、hidden 256、FFN 1024、GELU、pre-LN、可学习 2D 位置编码、Sigmoid 输出
- 数据：**Tiny ImageNet** 原生 64×64 真实照片，90,000 训练 / 10,000 验证 / 10,000 独立测试
- 训练：MSE、AdamW、20 epoch、Apple M1 MPS、`torch.compile`
- 推理：`infer.py` 独立加载 `best_model.pt`，32×32 PNG → 64×64 PNG

> 为什么不用第一阶段的 CIFAR-10？CIFAR-10 原生只有 32×32，放大到 64×64 只能得到
> 插值复制，不能当作真实高清标签。因此按任务书要求改用原生 64×64 的 Tiny ImageNet；
> 第一阶段的“先按原图划分、再做面积降采样”流程被沿用。

## 结果速览

测试集为官方 valid 的 **10,000 张、200 类完全独立图片**，训练/验证阶段均未使用。
指标按逐图计算后取平均；“全局 PSNR”由平均 MSE 另外计算。

| 指标 | Transformer | 双三次 2× | 差值（Transformer − 双三次） |
|---|---:|---:|---:|
| MAE ↓ | **0.049894** | 0.051208 | **−0.001314** |
| MSE ↓ | **0.006578** | 0.006904 | **−0.000326** |
| PSNR ↑ | **22.927 dB** | 22.732 dB | **+0.195 dB** |
| 全局 PSNR ↑ | **21.819 dB** | 21.609 dB | **+0.210 dB** |
| SSIM ↑ | **0.7509** | 0.7377 | **+0.0132** |
| 逐图 PSNR 胜率 | **82.76%**（8,276/10,000） | — | — |
| 逐图 SSIM 胜率 | **84.38%**（8,438/10,000） | — | — |

- 逐图 ΔPSNR：均值 **+0.195 dB**，中位数 **+0.150 dB**，标准差 0.411 dB；
- 模型参数量 **4,817,344**，checkpoint **18.4 MB**（19,302,006 bytes）；
- 单张推理 **1.06 ms**，batch=256 时 **0.536 ms/张（1,866 张/秒）**（M1 MPS）；
- 最佳 epoch 为第 20 轮，验证（2,000 张）MSE 0.006640、PSNR 21.778 dB；
- 训练 20 epoch，含低负载节流累计约 **2 小时 37 分**。

模型在总体上**稳定优于双三次基线**，但优势不大；输出仍明显比真实标签平滑：
在 2,000 张测试图上，模型平均梯度为 GT 的 **52.1%**，双三次为 **45.7%**。
也就是说，Transformer 学到了一部分高频修正，但远没有恢复全部细节。

按纹理分组（按 GT 平均梯度四分位）：

| 分组 | 模型 PSNR | 双三次 PSNR | ΔPSNR |
|---|---:|---:|---:|
| Q1 最平滑 | 27.145 | 26.991 | +0.154 |
| Q2 | 23.659 | 23.413 | +0.246 |
| Q3 | 21.691 | 21.481 | +0.210 |
| Q4 纹理最多 | 19.213 | 19.044 | +0.169 |

模型在四组中都优于基线，Q2/Q3 的中等纹理图收益最大；绝对 PSNR 随纹理增加明显下降。

![随机测试样例](results/figures/test_random.png)

从左到右：32×32 输入（最近邻放大展示）、双三次、Transformer、64×64 真值。
行标签为“模型 PSNR / 双三次 PSNR”。

完整指标、逐类结果、失败案例和推理说明见
[`docs/experiment_report.md`](docs/experiment_report.md)。

## 示例图片与恢复效果对照

仓库保留 6 组小体积示例，覆盖“模型明显胜出 / 典型小幅提升 / 最好 / 最差 / 基线胜出”：

![示例对照](examples/comparison_grid.png)

| 案例 | 类别 | 模型 PSNR | 双三次 | Δ |
|---|---|---:|---:|---:|
| 模型胜出 | goldfish | 27.26 | 23.30 | **+3.96** |
| 模型胜出 | mushroom | 24.91 | 21.55 | **+3.35** |
| 典型 | ox | 22.83 | 22.46 | +0.38 |
| 最好（绝对） | centipede | **41.85** | 42.29 | −0.45 |
| 最差（纹理） | brain coral | 13.51 | 13.31 | +0.20 |
| 基线胜出 | jellyfish | 28.77 | **43.23** | −14.46 |

每组的 LR / 最近邻 / 双三次 / Transformer / GT 单图与说明在
[`examples/`](examples/README.md)。更多 8 行对比图在 `results/figures/`。

## 仓库内容与数据说明

为了不超过 GitHub 单文件 100 MB 限制，并尊重 Tiny ImageNet/ImageNet 的研究用途许可，
以下文件**有意未上传**（可完全重建）：

| 未上传 | 大小 | 重建方式 |
|---|---:|---|
| `data/raw/tiny-imagenet/` | ~161 MB | `python download_data.py` |
| `data/paired_tinyimagenet_32to64.npz` | ~1.7 GB | `python generate_data.py` |
| `results/test_predictions.npz` | ~235 MB | `python evaluate.py` |
| `checkpoints/last_model.pt` | ~55 MB | `python train.py` |

仓库中保留：全部源码/配置/测试、18.4 MB 的 `best_model.pt`、指标 JSON/CSV、
训练日志、模型卡、结果图、6 组示例对照图。完整说明和许可注意事项见
[`NOTICE.md`](NOTICE.md)。

> 示例图片来自 Tiny ImageNet（ImageNet 派生），仅用于研究与效果展示；
> 版权归原权利人，不授权商业使用，权利人要求时可删除。

## 快速开始

本机使用 `../.venv313/bin/python`（Python 3.13 + PyTorch 2.14.1 + NumPy 2.5.5）。
若当前 Python 已安装 `requirements.txt`，把 `../.venv313/bin/python` 换成 `python`。

```bash
cd transformer-image-sr
PY=../.venv313/bin/python

# 1) 下载原生 64x64 Tiny ImageNet（约 161 MB parquet）
$PY download_data.py

# 2) 生成配对数据（32x32 输入 / 64x64 标签）+ 索引
$PY generate_data.py

# 3) Patch 切分/拼接与模型独立测试
$PY tests/test_patches.py

# 4) 参数量核算（写 results/parameter_report.json）
$PY count_params.py

# 5) 训练（支持 --resume；默认开启低负载节流）
$PY train.py

# 6) 在独立测试集上评测 + 生成图表
$PY evaluate.py

# 7) 独立推理
$PY infer.py --input my_32x32.png --output restored_64x64.png
$PY infer.py --input photo.jpg --resize --output restored.png
$PY infer.py --demo --demo-index 7 --save-intermediates
```

训练默认会在每步后 sleep 0.25 秒，并以 nice=10（本机实际优先级 15）运行，以降低对日常使用的影响。
如需全速训练：

```bash
$PY train.py --step-sleep 0 --nice 0
```

断点续训：

```bash
$PY train.py --resume
```

## 数据

| 项目 | 说明 |
|---|---|
| 来源 | Tiny ImageNet（CS231n 版本），HuggingFace 镜像 `zh-plus/tiny-imagenet` |
| 原始分辨率 | 64×64 RGB（真实照片） |
| 数量 | 100,000 train / 10,000 valid，200 类 |
| 本实验划分 | 官方 train 随机 90k 训练 / 10k 验证；官方 valid 10k 作测试 |
| 输入 | 64×64 做精确 2×2 面积平均 → 32×32 |
| 标签 | 原生 64×64 |
| 归一化 | uint8 / 255 → [0,1] |
| 数据文件 | `data/paired_tinyimagenet_32to64.npz`，1.70 GB |
| SHA-256 | `4f66259bed6b0581718c202fc4b2cb6d0a361f158acf61de7e84e4931a77fb85` |
| 许可 | ImageNet 条款，研究/教育用途，不适合商业使用 |

完整来源、下载文件哈希、划分索引、逐类计数、降采样校验见
`data/dataset_index.json`；类别 id → 名称见 `data/class_names.json`。

## Patch 约定

| 方向 | 尺寸 | 网格 | Token 数 | 每 token 维度 |
|---|---|---|---:|---:|
| 输入 | 32×32×3 | 8×8 | 64 | 4×4×3 = 48 |
| 输出 | 64×64×3 | 8×8 | 64 | 8×8×3 = 192 |

- token 顺序：网格行优先（`t = row*8 + col`）；
- patch 内顺序：`(h, w, c)` 行优先；
- 输入 token `t` 与输出 token `t` 覆盖同一空间块；
- 切分/拼接测试：`tests/test_patches.py`（逐像素无损、位置、顺序、一次性输出、跨 patch 注意力）。

## 模型与参数

```
PatchEmbed(48→256) + Pos2D(8×8 网格, 256 维)
→ 6 × [LN → 4-head Self-Attention → 残差 → LN → FFN(256→1024→256) → 残差]
→ LN → Linear(256→192) → Sigmoid → Unpatchify(64×64)
```

| 模块 | 参数量 |
|---|---:|
| Patch Embedding | 12,544 |
| Position Embedding | 16,384 |
| Transformer ×6 | 4,738,560 |
| Final LayerNorm | 512 |
| Output Projection | 49,344 |
| **总计** | **4,817,344** |

详细逐层统计见 `results/parameter_report.json`。checkpoint 约 18.4 MB。

## 训练

| 项目 | 值 |
|---|---|
| 损失 | MSE |
| 优化器 | AdamW，weight decay 0.01 |
| 学习率 | 1e-4，2 epoch warmup + cosine 到 1e-6 |
| Batch | 128 |
| Epoch | 20 |
| 增强 | 成对随机水平翻转 |
| 梯度裁剪 | 1.0 |
| 设备 | Apple M1 MPS |
| 最佳模型 | 验证 MSE 最低，保存 `checkpoints/best_model.pt` |
| 续训 | `checkpoints/last_model.pt` + `train.py --resume` |

逐轮日志：`results/train_log.json`；损失曲线：`results/figures/training_curve.png`。
实际训练最佳为第 20 轮（验证 PSNR 21.778 dB），累计约 2 小时 37 分（含低负载节流）；
验证曲线到最后一轮仍未完全走平。

## 测试与评价

- 总体：PSNR **22.927 dB**、SSIM **0.7509**、MAE 0.049894、MSE 0.006578；
- 双三次：PSNR 22.732 dB、SSIM 0.7377；
- 胜率：PSNR 82.76%、SSIM 84.38%；
- 推理：单张 1.06 ms、批量 0.536 ms/张（M1 MPS）；
- 模型：4,817,344 参数，checkpoint 18.4 MB。

模型恢复较好的类型：大面积平滑背景、主体清晰、边缘规整的图（dugong、jellyfish、
goldfish、lemon、banana、Persian cat 等绝对 PSNR 最高）；相对双三次提升最大的
类别包括 academic gown、espresso、iPod、obelisk、miniskirt（结构化边缘/物体）。
恢复较差的类型：纹理密集、杂乱或小目标场景（comic book、jinrikisha、
confectionery、maypole、scoreboard、monarch 等，PSNR 仅 18–20 dB）。
在水下/平滑场景（jellyfish、dugong、goldfish）双三次本身已很强，模型反而略低。

可视化：

- `results/figures/test_random.png`：随机样例；
- `results/figures/test_best.png` / `test_worst.png`：模型最好/最差；
- `results/figures/test_model_wins.png` / `test_baseline_wins.png`：相对基线最大涨/跌；
- `results/figures/per_class_delta.png`：200 类中 ΔPSNR 最差/最好的 12 类；
- `results/figures/training_curve.png`：损失、验证 PSNR、学习率。

逐图指标见 `results/test_per_image_metrics.csv`，汇总见 `results/test_metrics.json`。

## 推理

```bash
# 输入必须为 32x32 RGB；--resize 会先用面积/BOX 缩到 32x32
$PY infer.py --input path/to/32x32.png --output path/to/64x64.png

# 有 GT 时可同时打印模型与双三次的指标
$PY infer.py --input lr.png --check gt64.png --output pred64.png

# 用测试集第 7 张演示，并保存 LR/bicubic/pred/GT
$PY infer.py --demo --demo-index 7 --save-intermediates
```

- 输出为 64×64 RGB PNG，像素 `round(pred*255)`；
- 推理只依赖 `common.py`、`model.py`、`patches.py` 和 checkpoint；
- 不读取训练数据、优化器状态或训练临时变量。

## 目录

```text
transformer-image-sr/
├── README.md
├── NOTICE.md               # 数据/示例/权重的许可与分发说明
├── config.json
├── requirements.txt
├── run_all.sh
├── common.py               # 路径、设备、变换、checkpoint、指标辅助
├── model.py                # TransformerSR + 参数统计
├── patches.py              # patchify / unpatchify
├── download_data.py        # Tiny ImageNet 并行分段下载
├── generate_data.py        # 32->64 配对数据 + 数据索引
├── count_params.py         # 参数量核算
├── train.py                # 训练 / 验证 / 最佳模型 / 断点续训
├── evaluate.py             # 测试指标、逐类分析、可视化、模型卡
├── infer.py                # 独立推理
├── tests/test_patches.py   # patch 与一次性前向测试
├── examples/               # 6 组小体积 LR/双三次/模型/GT 对照
├── data/                   # 数据索引、类别名（大 npz 未上传）
├── checkpoints/            # best_model.pt（last_model.pt 未上传）
├── results/                # 日志、指标、图、样例、模型卡
└── docs/                   # 实验报告与实验日志
```

## 已知限制

- 仅在 64×64 Tiny ImageNet 照片上训练；人脸、文字、截图、大图等域未测试；
- 监督仅为像素 MSE，没有感知损失/对抗损失，输出可能偏平滑；
- 纯 patch Transformer，无卷积 stem、无 bicubic 残差跳连；
- 64×64 属于低分辨率，结论不一定能直接外推到 256px+ 的 2×/4× 超分。

## 许可与引用

- Tiny ImageNet 源自 ImageNet，研究/教育用途；商业使用需确认许可。
- Deng et al., *ImageNet: A Large-Scale Hierarchical Image Database*, CVPR 2009.
- Le & Yang, *Tiny ImageNet Visual Recognition Challenge*.
- 完整的实验方法、结果与分析见 [`docs/experiment_report.md`](docs/experiment_report.md)，
  过程记录见 [`docs/experiment_log.md`](docs/experiment_log.md)。
