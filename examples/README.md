# 示例图片与恢复效果对照

本目录是仓库中**有意保留的小体积示例**，不是训练/测试数据全集。

![comparison grid](comparison_grid.png)

每行从左到右：

1. `LR 32x32 (x2 nearest)`：真实模型输入（32×32，为了看清用最近邻放大到 64×64 展示）
2. `Bicubic 64x64`：双三次 2× 基线
3. `Transformer 64x64`：本模型输出
4. `Ground truth 64x64`：原始 64×64 标签

行标签为 `模型 PSNR / 双三次 PSNR`。

| 目录 | 类别 | 模型 PSNR | 双三次 | Δ | 说明 |
|---|---|---:|---:|---:|---|
| `case01_goldfish_model_win` | goldfish | 27.26 | 23.30 | **+3.96** | 模型输出更锐、颜色更接近 GT |
| `case02_mushroom_model_win` | mushroom | 24.91 | 21.55 | **+3.35** | 菌柄/背景边缘更干净 |
| `case03_ox_typical` | ox | 22.83 | 22.46 | +0.38 | 典型的小幅提升 |
| `case04_centipede_best` | centipede | **41.85** | 42.29 | −0.45 | 平滑背景下模型绝对 PSNR 最高 |
| `case05_brain_coral_worst` | brain coral | 13.51 | 13.31 | +0.20 | 极端纹理，两种方法都无法恢复 |
| `case06_jellyfish_baseline_win` | jellyfish | 28.77 | **43.23** | **−14.46** | 双三次几乎完美，模型过平滑/偏色 |

每个子目录包含：

- `lr_32x32.png`：原始 32×32 输入
- `lr_nearest_64x64.png`：最近邻放大，仅用于展示
- `bicubic_64x64.png`
- `transformer_64x64.png`
- `ground_truth_64x64.png`
- `README.txt`：来源 id、类别、指标

## 这些图片可以公开吗？

这些示例来自 **Tiny ImageNet**（源自 ImageNet），只取极少量图片用于研究和效果展示，
版权归原权利人所有。仓库不重新分发完整数据集，也不授权商业使用；如权利人要求，
可删除对应示例。详见仓库根目录的 [`NOTICE.md`](../NOTICE.md)。

完整测试集上的 8 行对比图在：

- `results/figures/test_random.png`
- `results/figures/test_best.png`
- `results/figures/test_worst.png`
- `results/figures/test_model_wins.png`
- `results/figures/test_baseline_wins.png`
