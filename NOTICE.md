# 数据、示例图片与模型权重说明

本仓库是第二阶段 Transformer 超分实验的**代码、结果、文档和小体积示例**。
为了避免超出 GitHub 限制以及尊重原始数据许可，以下内容**不随仓库分发**：

| 未上传内容 | 大小 | 原因 | 如何获得 |
|---|---:|---|---|
| `data/raw/tiny-imagenet/` | ~161 MB | Tiny ImageNet/ImageNet 原始数据；许可为研究/教育用途，不重新分发 | `python download_data.py` |
| `data/paired_tinyimagenet_32to64.npz` | ~1.7 GB | 由原始图生成，体积大；可由脚本确定性重建 | `python generate_data.py` |
| `results/test_predictions.npz` | ~235 MB | 10,000 张测试图的预测缓存；可重建 | `python evaluate.py` |
| `checkpoints/last_model.pt` | ~55 MB | 含优化器的可续训 checkpoint；体积大 | `python train.py`（重新训练） |

仓库中**保留**的内容：

- 全部源码、配置、测试、数据索引、类别名；
- `checkpoints/best_model.pt`（约 18.4 MB，最终模型权重）；
- `results/test_metrics.json`、逐图指标 CSV、训练日志、模型卡；
- 训练曲线、分类对比、随机/最好/最差样例等结果图；
- `examples/` 下 6 组小体积 LR/双三次/模型/GT 对照图。

## 许可与使用限制

- **Tiny ImageNet** 源自 ImageNet。ImageNet 数据条款面向研究与教育用途，
  不授权商业使用；本仓库不重新分发完整数据，只保留少量示例图片。
- **示例图片**（`examples/`、`results/figures/`、`results/samples/`）版权归原权利人，
  仅用于研究、复现和效果展示；如权利人要求，可删除。
- **模型权重** `checkpoints/best_model.pt` 是在 Tiny ImageNet 上训练的派生结果，
  仅建议用于研究/复现，不构成商业使用授权，也不提供任何效果或权利担保。
- 代码用于研究与复现；未附带商业许可。使用数据、权重或示例前请自行确认许可。

## 重建数据与评测

```bash
cd transformer-image-sr
PY=../.venv313/bin/python

$PY download_data.py      # 下载 ~161 MB parquet
$PY generate_data.py      # 生成 1.7 GB 配对 npz + 数据索引
$PY evaluate.py           # 重新生成 235 MB 预测缓存和全部指标/图
```

数据划分使用固定种子 42；重建后的配对数据 SHA-256 记录在
`data/dataset_index.json` 中（不同环境下的 parquet 缓存可能因镜像重编码而略有差异，
但划分和面积降采样逻辑是确定性的）。
