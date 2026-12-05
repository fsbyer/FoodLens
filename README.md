# NNDL 课程设计：FoodLens

FoodLens 包含课程设计两个必做任务：Food-500 Cap 图像描述和 Nutrition5k-student 膳食结构化估计。仓库导航见 [工作空间布局](WORKSPACE_LAYOUT.md)、[FoodLens 工程说明](FoodLens/README.md)、[最终结果索引](FoodLens/RESULTS_INDEX.md) 和 [报告目录说明](reports/README.md)。

## 仓库边界与数据获取

仓库沿用当前本地工作空间和 FoodLens 工程骨架，保留有效源码、配置、测试、依赖、实验记录、训练历史、聚合验证/测试指标、分析和可共享图表。数据及权重目录保留 README 占位说明，但不含实际资源。老师提供的课程资料、Nutrition5k-student 图片及标注、Food-500 Cap 图片/字幕及派生清单/词表/统计量、逐样本结果和模型权重均不纳入 Git；克隆后不能直接运行完整训练、推理或冻结测试。请从课程渠道或获授权的组内存储取得资源，并按 [数据关系与路径](WORKSPACE_LAYOUT.md) 放置。

- Food-500 Cap 官方说明提供字幕文件并指向 ISIA Food-500 图片来源，但没有明确授予数据再分发许可；ISIA Food-500 论文版权声明要求将材料发布到服务器或再分发前取得许可。因此仓库不包含图片、字幕、数据清单或含原图的案例图。[Food-500 Cap 说明](https://github.com/aaronma2020/Food500-Cap) · [ISIA Food-500 论文](https://doi.org/10.1145/3394171.3414031)
- 上游 Nutrition5k 按 CC BY 4.0 发布；课程使用的是老师提供的 Nutrition5k-student 子集及标注，未确认这份课程材料单独的组内再分发授权，因此不随仓库分发。请从老师/数据负责人处获取，并遵循上游署名要求。[Nutrition5k 官方说明](https://github.com/google-research-datasets/Nutrition5k)
- Qwen3-VL-8B-Instruct 基座权重需从 [Hugging Face 模型页](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)单独下载；B3-E4 adapter 及 A/B 任务训练权重通过获授权的团队存储获取，不提交到 Git。对应 SHA、结果和用途见结果索引。

## 环境与运行入口

建议 Python 3.12。先按机器 CUDA 版本安装匹配的 PyTorch，再安装项目依赖：

```bash
python -m pip install -r FoodLens/requirements.txt
```

Linux 云端 Qwen B2/B3 还需要：

```bash
python -m pip install -r FoodLens/requirements-qwen-cloud.txt
```

AutoDL 当前镜像已有 PyTorch 2.8.0、CUDA 12.8 时，保留镜像中的 PyTorch，只补装 Qwen 依赖。主要训练入口、冻结评价入口和测试保护参数见 [FoodLens README](FoodLens/README.md)；执行前还需准备相应数据、固定处理文件和权重。测试集只用于冻结的最终评价，不用于调参或选模。

## 实验结果与报告

`FoodLens/outputs/` 与 `FoodLens/cloud_results/` 保留有效训练历史、验证与正式测试聚合指标、运行配置/元数据、分析记录和不含原图的图表；`.gitignore` 排除逐样本预测/ID、样本级标注衍生表、权重和含原图可视化。课程报告后续写入 `reports/`，当前仓库不含报告正文。
