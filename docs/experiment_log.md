# 实验日志（第二阶段：轻量 Transformer 超分）

本文件按时间顺序记录数据、实现、训练与评测中的决策和结果。最终汇总见
[`experiment_report.md`](experiment_report.md)。

## 1. 现状检查与数据决策

1. 检查第一阶段目录 `../mlp-image-restoration/`：
   - 原始数据为 CIFAR-10，官方分辨率 **32×32**；
   - 第一阶段任务为 16×16 → 32×32，标签是 CIFAR-10 原生 32×32 图；
   - 数据准备脚本、划分方式、面积降采样、指标实现均可复用。
2. 第二阶段要求 32×32 → 64×64，并明确要求“真实的 64×64 清晰图片作为标签”。
   - CIFAR-10 原生只有 32×32，把 32×32 放大到 64×64 只是插值复制，
     不构成真实高清标签，因此**没有**用 CIFAR-10 伪造 64×64 标签。
   - 按任务书“应优先寻找真实 64×64 或更高分辨率图片来源”的要求，
     改用 **Tiny ImageNet**：真实照片，原生 64×64 RGB，100,000 训练 / 10,000 验证，
     200 类。其数据准备流程沿用第一阶段的“先划分原图、再做面积降采样”约定。
3. Tiny ImageNet 来源与许可写入 `data/dataset_index.json`：
   - HuggingFace 镜像 `zh-plus/tiny-imagenet`（源数据来自 ImageNet）；
   - 研究/教育用途；ImageNet 条款限制商业使用。

## 2. 数据生成（2026-12-04）

命令：

```bash
../.venv313/bin/python download_data.py
../.venv313/bin/python generate_data.py
```

结果：

| 划分 | 来源 | 数量 | 说明 |
|---|---|---|---:|
| train | 官方 train 100k 的随机 90k | 90,000 | 500 张/类附近 |
| val | 官方 train 100k 的剩余 10k | 10,000 | 与 train 不重叠 |
| test | 官方 valid 10k | 10,000 | 完全独立，每类 50 张 |

- 输入：64×64 原生图做 **精确 2×2 面积平均** 得到 32×32，四舍五入为 uint8。
- 标签：原生 64×64。
- 存储：`data/paired_tinyimagenet_32to64.npz`，1.70 GB，
  SHA-256 `4f66259bed6b0581718c202fc4b2cb6d0a361f158acf61de7e84e4931a77fb85`。
- 完整性检查：存储的 LR 与重新计算的面积降采样逐像素完全一致；
  train/val 索引不重叠；110,000 张全部为原生 64×64，无需缩放。
- 与 PIL `BOX` 在 100 张测试图上的最大绝对差见 `dataset_index.json`（像素舍入级差异）。

## 3. Patch 模块与测试（2026-12-04）

实现：`patches.py`（切分/拼接）、`tests/test_patches.py`（独立测试）。

- 输入 patch：4×4×3 → 48 维；64 个 token；8×8 网格。
- 输出 patch：8×8×3 → 192 维；64 个 token；同一 8×8 网格。
- 展平顺序：patch 内 `(h, w, c)` 行优先；token 顺序为网格行优先。
- 测试覆盖：
  1. 32×32 和 64×64 的切分→拼接逐像素无损；
  2. token t 必须落在第 `t//8` 行、第 `t%8` 列的 8×8 块；
  3. patch 内展平顺序为 `(h,w,c)`；
  4. 输入/输出同一 token 的空间位置一致；
  5. 模型一次性前向输出全部 64 个输出 patch；
  6. 改变一个输入 patch 会影响多个输出 patch（自注意力全局混合）；
  7. 非法尺寸报错。
- 结果：全部通过，详见测试输出与 `README.md`。

## 4. 模型与参数量（正式训练前）

命令：

```bash
../.venv313/bin/python count_params.py
```

| 模块 | 参数量 |
|---|---:|
| Patch Embedding (48→256) | 12,544 |
| 可学习二维网格位置表 (64×256，按 8×8 网格索引) | 16,384 |
| Transformer Encoder ×6 | 4,738,560 |
| Final LayerNorm | 512 |
| Output Projection (256→192) | 49,344 |
| **总计** | **4,817,344** |

- 目标 5,000,000，偏差 −182,656（−3.65%），在“约 5M”范围内；
- 单层参数量 789,760（QKV 197,376 + proj 65,792 + MLP 525,568 + LN 1,024）；
- 纯权重文件序列化约 18.4 MB；
- 结构：pre-LN、4 heads、FFN 1024、GELU、残差、Sigmoid 输出。

## 5. 训练

### 5.1 第一次启动与中止

最初按 30 epoch 启动。训练日志显示每步都执行 `loss.item()` / `flip.any()`
造成 MPS 队列同步，实际吞吐明显低于基准。训练不足 1 个 epoch 后停止，
未保留该次 checkpoint；改为每 100 步同步一次后重新开始。

### 5.2 正式训练配置

| 项目 | 值 |
|---|---|
| 设备 | Apple M1 MPS，torch 2.14.1 |
| 训练/验证 | 90,000 / 10,000（每轮验证固定前 2,000 张） |
| Epoch | 20 |
| Batch size | 128 |
| 优化器 | AdamW，weight decay 0.01 |
| 学习率 | 1e-4，2 epoch 线性 warmup + cosine 到 1e-6 |
| 损失 | MSE |
| 数据增强 | 成对随机水平翻转 |
| 梯度裁剪 | 1.0 |
| 编译 | `torch.compile`（MPS） |
| 最佳模型选择 | 验证集 MSE 最低 |

逐 epoch 详细日志见 `results/train_log.json`，标准输出见
`results/train_stdout.log`。训练/验证损失、验证 PSNR、学习率、耗时、
进程 CPU 利用率、RSS、MPS 分配显存均逐轮记录。

### 5.3 训练结果

- 最佳 epoch：**20**（最后一代）；
- 最佳验证 MSE：0.00663995；验证 PSNR：21.778 dB（固定 2,000 张）；
- 最终 train MSE：0.006626；
- 总 epoch 时间：9,461 s（2 h 37 min 41 s），纯训练 9,438 s；
- epoch 5 起按用户要求降负载：nice=10（本机实际优先级 15） + 每步 sleep 0.25 s，吞吐约
  172–179 张/秒；前 4 轮全速约 294–299 张/秒；
- 验证 PSNR 到第 20 轮仍在缓慢上升，没有过拟合；
- 曲线：`results/figures/training_curve.png`；逐轮数据：`results/train_log.json`。

## 6. 测试与推理结果

命令：

```bash
../.venv313/bin/python evaluate.py
../.venv313/bin/python infer.py --demo --demo-index 7 --save-intermediates
../.venv313/bin/python infer.py --input results/samples/custom_lr32.png \
    --output results/samples/custom_pred64.png \
    --check results/samples/custom_gt64.png
```

10,000 张独立测试图结果：

| 指标 | Transformer | 双三次 | 差值 |
|---|---:|---:|---:|
| MAE | 0.049894 | 0.051208 | −0.001314 |
| MSE | 0.006578 | 0.006904 | −0.000326 |
| PSNR | **22.927 dB** | 22.732 dB | **+0.195 dB** |
| 全局 PSNR | 21.819 dB | 21.609 dB | +0.210 dB |
| SSIM | **0.7509** | 0.7377 | **+0.0132** |
| PSNR 胜率 | 82.76% | — | — |
| SSIM 胜率 | 84.38% | — | — |

- 平均梯度：GT 0.15635、模型 0.08141（52.1%）、双三次 0.07138（45.7%）；
- 纹理四分位 ΔPSNR：Q1 +0.154、Q2 +0.246、Q3 +0.210、Q4 +0.169 dB；
- 单张推理 1.06 ms，batch=256 时 0.536 ms/张（M1 MPS）；
- 模型 4,817,344 参数，checkpoint 19,302,006 bytes（18.4 MB）。

结论：模型在四项指标上均小幅优于双三次，且 82.8% 的图 PSNR 更高；但输出仍偏平滑，
在平滑水下场景会输给双三次，在结构化边缘/物体上收益最大。完整分析见
`experiment_report.md` 第 6–7 节。

## 7. 复现实验

```bash
cd transformer-image-sr
PY=../.venv313/bin/python
$PY download_data.py
$PY generate_data.py
$PY tests/test_patches.py
$PY count_params.py
$PY train.py            # 默认 nice=10（本机实际优先级 15） + 0.25s/step；全速用 --nice 0 --step-sleep 0
$PY evaluate.py
$PY infer.py --demo --demo-index 7 --save-intermediates
```

也可直接运行 `./run_all.sh`。所有指标、逐类统计、逐图 CSV、预测 npz 和图表
均在 `results/` 下。
