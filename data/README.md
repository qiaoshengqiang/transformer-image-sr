# 数据目录说明

本目录在公开仓库中只保留**元数据**：

- `dataset_index.json`：Tiny ImageNet 来源、许可、划分、面积降采样方法、文件哈希、校验结果；
- `class_names.json`：200 个类别 id → 名称。

以下大文件**未上传**，需要本地生成：

| 文件 | 生成命令 | 说明 |
|---|---|---|
| `raw/tiny-imagenet/` | `python download_data.py` | 约 161 MB parquet，来自 HuggingFace 镜像 |
| `paired_tinyimagenet_32to64.npz` | `python generate_data.py` | 约 1.7 GB；90k/10k/10k 的 32→64 uint8 配对 |

```bash
cd ..
PY=../.venv313/bin/python
$PY download_data.py
$PY generate_data.py
```

重建后可用 `python evaluate.py` 在独立测试集上复现指标。数据许可与再分发限制见
[`../NOTICE.md`](../NOTICE.md)。
