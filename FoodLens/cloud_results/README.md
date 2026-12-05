# Qwen 云端实验结果与 adapter

此目录保存 `FoodLens_B2_B3_Results/` 和 `FoodLens_B3_Continue2_Stable_Results/` 的小型配置、训练历史、聚合验证指标与运行元数据；这些有效实验记录可随代码协作。逐样本预测、adapter 权重、trainer/optimizer 状态和复制的 Qwen tokenizer 文件不进入 Git。

最终 B3-E4 adapter 的预期相对路径、SHA-256 与用途见 [RESULTS_INDEX.md](../RESULTS_INDEX.md)。adapter 需向组内权重维护者获取并放回索引路径；没有公共下载地址。Qwen3-VL-8B-Instruct 基座需从 [Hugging Face 官方模型页](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)获取。云端训练配置、推理入口和依赖说明见本目录中的实验快照及 `CLOUD_QWEN3VL_GUIDE.md`。
