# Food-500 Cap 原始资源

## 来源与目录

- 标注：Food-500 Cap 官方仓库 [aaronma2020/Food500-Cap](https://github.com/aaronma2020/Food500-Cap)，使用 `finetune_data.json` 和 `evaluation_data.json`。下载脚本会将两文件放入 `annotations/`。
- 图片：ISIA Food-500 作者提供的[官方资源页](http://123.57.42.89/FoodComputing-Dataset/ISIA-Food500.html)及官方资源服务器。FoodLens 下载器默认从 `http://123.57.42.89/Dataset_ict/ISIA_Food500_Dir/dataset` 下载归档。
- `mirror_parquet/`、`mirror_test_parquet/` 是本机可选镜像快照，不是官方原始来源，也不是常规训练的必要输入；本仓库不提供它们。

官方数据没有随 Git 分发。Food-500 Cap 仓库未列明数据再分发许可，ISIA 论文也要求发布/再分发前取得许可；组内使用前请遵守来源许可。

## 准备命令

在 `FoodLens/` 目录运行。先下载官方标注和官方图片压缩包，再仅解出标注所需图片：

```powershell
python scripts/download_food500_annotations.py
python scripts/download_food500_images.py --download-full-archive
python scripts/extract_food500_subset.py
```

归档保留在 `data/external/food500_cap/images/`，抽取后的训练/验证/测试图片放在同目录的 `images/<类别>/<文件名>`。冻结评价还要求单独的 `test_images/<类别>/<文件名>`；可从已抽取的 `images/` 按 `annotations/evaluation_data.json` 中唯一 `filename` 复制现存文件，缺失项保持缺失并沿用现有测试审计，不得补造或替换。

在 Windows PowerShell 中从 `FoodLens/` 运行以下代码生成测试图片子目录（只复制现存文件）：

```powershell
@'
import json, shutil
from pathlib import Path

base = Path("data/external/food500_cap")
rows = json.loads((base / "annotations/evaluation_data.json").read_text(encoding="utf-8"))
for name in sorted({row["filename"] for row in rows}):
    source = base / "images" / name
    target = base / "test_images" / name
    if source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
'@ | python -
```

取得并放好数据后，固定预处理入口为：

```powershell
python scripts/prepare_food500.py --annotations-dir data/external/food500_cap/annotations --output-dir data/processed/food500_cap --seed 20261201 --val-fraction 0.05 --require-images --image-root data/external/food500_cap/images
```

它从官方 train 标注生成固定 train/val/test 清单、词表和 manifest。若组内提供了已冻结的 `data/processed/food500_cap/`，应直接复用并校验，不要重新生成或更改划分。图片抽取和处理清单均为本地数据，不进入 Git。
