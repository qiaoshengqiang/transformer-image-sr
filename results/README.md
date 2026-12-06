# 结果文件说明

> 公开仓库不包含 `test_predictions.npz`（约 235 MB）和 `../checkpoints/last_model.pt`
> （约 55 MB）；它们可由 `evaluate.py` / `train.py` 重建。原因见根目录 `NOTICE.md`。

| 文件 | 内容 |
|---|---|
| `parameter_report.json` | 训练前参数量核算：模块/逐层明细、目标偏差、state_dict 大小 |
| `train_config.json` | 实际训练配置（模型、优化器、数据、设备） |
| `train_log.json` | 逐 epoch 训练/验证损失、验证 PSNR、学习率、耗时、CPU/RSS/MPS 显存、最佳 epoch |
| `train_stdout.log` | 训练标准输出（含中途停止/恢复记录） |
| `eval_stdout.log` | 最终 10,000 张测试集评测输出 |
| `test_metrics.json` | 测试集总体指标、双三次基线、逐类指标、纹理分组、时延、最好/最差样例索引 |
| `test_per_image_metrics.csv` | 10,000 张测试图逐图 PSNR/SSIM/MAE/MSE 与基线差值 |
| `test_predictions.npz` | 模型与双三次的 uint8 预测、标签、source_id |
| `model_card.json` | 模型卡：结构、参数量、checkpoint 哈希、测试指标、限制 |
| `figures/training_curve.png` | 训练/验证损失、验证 PSNR、学习率 |
| `figures/data_pairs.png` | 数据配对样例 |
| `figures/test_random.png` | 随机测试样例（LR / 双三次 / Transformer / GT） |
| `figures/test_best.png` | 模型 PSNR 最高的样例 |
| `figures/test_worst.png` | 模型 PSNR 最低的样例 |
| `figures/test_model_wins.png` | 相对双三次提升最大的样例 |
| `figures/test_baseline_wins.png` | 相对双三次差距最大的样例 |
| `figures/per_class_delta.png` | 200 类中 ΔPSNR 最差/最好的 12 类 |
| `figures/psnr_scatter.png` | 逐图 PSNR：Transformer vs 双三次 |
| `figures/delta_hist.png` | 逐图 ΔPSNR 分布 |
| `samples/` | 独立推理演示输出 |

模型文件在 `../checkpoints/`：

- `best_model.pt`：验证集最优权重 + 模型/训练配置元数据（18 MB 级）；
- `last_model.pt`：含优化器状态，可 `train.py --resume` 继续训练。
