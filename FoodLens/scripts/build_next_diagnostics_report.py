"""Compile the completed validation-only diagnostics into a Markdown report and figures."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def f(value, digits=4):
    if value is None:
        return "—"
    value = float(value)
    if digits == 2 and abs(value) >= 1e7:
        return f"{value:.3e}"
    return f"{value:.{digits}f}"


def pct(value):
    return f"{100 * value:.1f}%"


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in row) + " |" for row in rows],
    ])


def plot_figures(grid_base, grid_new, clip, b4, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(output_dir / ".matplotlib_cache")
    import matplotlib.pyplot as plt

    base_rows = {(row["model"], row["decoder"]): row for row in grid_base}
    new_rows = {(row["model"], row["decoder"]): row for row in grid_new}
    points = [
        ("A2 Base\nGreedy", float(base_rows[("A2", "greedy")]["CIDEr-D"]), "base"),
        ("A2-HR\nGreedy", float(new_rows[("A2-HR-320", "greedy")]["CIDEr-D"]), "enhanced"),
        ("A2-HR\nBest grid", max(float(r["CIDEr-D"]) for r in grid_new if r["model"] == "A2-HR-320"), "decode"),
        ("A3 Base\nGreedy", float(base_rows[("A3", "greedy")]["CIDEr-D"]), "base"),
        ("A3-FT\nGreedy", float(new_rows[("A3-FT", "greedy")]["CIDEr-D"]), "enhanced"),
        ("A3-FT\nBest grid", max(float(r["CIDEr-D"]) for r in grid_new if r["model"] == "A3-FT"), "decode"),
    ]
    color = {"base": "#4472C4", "enhanced": "#ED7D31", "decode": "#70AD47"}
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    for i, (label, value, group) in enumerate(points):
        ax.bar(i, value, color=color[group], width=0.72)
        ax.text(i, value + 0.006, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax.axvline(2.5, color="#888888", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(points)), [item[0] for item in points])
    ax.set_ylabel("Validation CIDEr-D")
    ax.set_ylim(0, max(item[1] for item in points) * 1.18)
    ax.set_title("Training-configuration gain and validation decoding gain")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "caption_cider_training_vs_decoding.png", dpi=180)
    plt.close(fig)

    labels = list(b4["models"])
    classes = ["matched TP", "missed FN", "false-positive FP"]
    keys = ["matched_true_positive", "missed_false_negative", "false_positive"]
    colors = ["#4472C4", "#ED7D31", "#A5A5A5"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, share_key, title in zip(axes,
                                    ("share_of_total_absolute_error", "share_of_total_squared_error"),
                                    ("Absolute error share", "Squared error share")):
        bottom = [0.0] * len(labels)
        for category, key, color in zip(classes, keys, colors):
            values = [b4["models"][label]["error_decomposition"][key][share_key] for label in labels]
            ax.bar(range(len(labels)), values, bottom=bottom, color=color, label=category, width=0.65)
            bottom = [a + b for a, b in zip(bottom, values)]
        ax.set_title(title)
        ax.set_xticks(range(len(labels)), [x.replace("_v2", "") for x in labels], rotation=18, ha="right")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Share of B4 validation item-weight error")
    fig.suptitle("B4 item-weight error: classification misses/extras vs matched regression")
    fig.legend(classes, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(output_dir / "b4_item_weight_error_decomposition.png", dpi=180)
    plt.close(fig)

    conditions = list(clip["condition_metrics"])
    cider = [clip["condition_metrics"][key]["caption_metrics"]["CIDEr-D"] for key in conditions]
    unique = [clip["condition_metrics"][key]["generation_diagnostics"]["unique_full_text_count_exact_normalized"]
              for key in conditions]
    names = ["Correct image", "Other image", "Dataset mean"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    axes[0].bar(names, cider, color=["#4472C4", "#ED7D31", "#A5A5A5"])
    axes[0].set_ylabel("Validation CIDEr-D")
    axes[0].set_title("Caption metric")
    axes[1].bar(names, unique, color=["#4472C4", "#ED7D31", "#A5A5A5"])
    axes[1].set_ylabel("Unique full captions / 993")
    axes[1].set_ylim(0, 1050)
    axes[1].set_title("Output diversity")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("A3-CLIP visual-feature intervention (existing checkpoint)")
    fig.tight_layout()
    fig.savefig(output_dir / "a3_clip_visual_dependence.png", dpi=180)
    plt.close(fig)


def _prediction_map(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            result[(row["model"], row["decoder"], row["filename"])] = row
    return result


def build_report():
    out = PROJECT / "outputs"
    base_grid = read_csv(out / "caption_decoding_grid_val/metrics.csv")
    new_grid = read_csv(out / "caption_enhancement_decoding/metrics.csv")
    enh_summary = read_json(out / "caption_enhancement_analysis/summary.json")
    clip = read_json(out / "a3_clip_diagnostics/summary.json")
    b1 = read_json(out / "b1_constrained_decoding/summary.json")
    coverage = read_json(out / "b1_numeric_audit/constraint_coverage.json")
    b4 = read_json(out / "b4_error_decomposition/summary.json")
    grads = {p.stem: read_json(p) for p in (out / "b4_gradient_diagnostics").glob("*.json")}
    b4_val = {}
    for label in b4["models"]:
        b4_val[label] = read_json(out / f"b4_validation_diagnostics_v2/{label}/summary.json")

    grid_rows = {}
    for row in base_grid + new_grid:
        grid_rows[(row["model"], row["decoder"])] = row
    summary = enh_summary["model_summaries"]
    captions_table = []
    for label, grid_label in (("A2-Base", "A2"), ("A2-HR-320", "A2-HR-320"),
                              ("A3-Base", "A3"), ("A3-FT", "A3-FT")):
        greedy = grid_rows[(grid_label, "greedy")]
        captions_table.append([label, *[f(float(greedy[metric])) for metric in METRICS]])

    best_rows = []
    grid_cider = []
    for label, grid_label in (("A2-Base", "A2"), ("A2-HR-320", "A2-HR-320"),
                              ("A3-Base", "A3"), ("A3-FT", "A3-FT")):
        rows = [row for row in (base_grid + new_grid) if row["model"] == grid_label]
        best = max(rows, key=lambda row: float(row["CIDEr-D"]))
        best_rows.append([label, best["decoder"], *[f(float(best[metric])) for metric in METRICS]])
        if label in ("A2-HR-320", "A3-FT"):
            grid_cider.append((label, rows))

    decode_gain = []
    for base, enhanced, grid_label in (("A2-Base", "A2-HR-320", "A2-HR-320"),
                                       ("A3-Base", "A3-FT", "A3-FT")):
        base_row = grid_rows[("A2" if base == "A2-Base" else "A3", "greedy")]
        enhanced_greedy = grid_rows[(grid_label, "greedy")]
        best = max((row for row in base_grid + new_grid if row["model"] == grid_label),
                   key=lambda row: float(row["CIDEr-D"]))
        training_gain = float(enhanced_greedy["CIDEr-D"]) - float(base_row["CIDEr-D"])
        decoding_gain = float(best["CIDEr-D"]) - float(enhanced_greedy["CIDEr-D"])
        decode_gain.append([base.replace("-Base", ""), enhanced,
                            best["decoder"], f(training_gain), f(decoding_gain),
                            f(training_gain + decoding_gain)])

    training_rows = []
    for label in ("A2-Base", "A2-HR-320", "A3-Base", "A3-FT-4-blocks"):
        item = summary[label]
        grid_label = {"A2-Base": "A2", "A2-HR-320": "A2-HR-320",
                      "A3-Base": "A3", "A3-FT-4-blocks": "A3-FT"}[label]
        infer_row = next(row for row in (base_grid + new_grid) if row["model"] == grid_label)
        training_rows.append([label, item["best_epoch"], f"{item['parameters']:,}",
                              f(item["epoch_elapsed_seconds_sum"] / 60, 1),
                              f(item["peak_allocated_gb"], 2),
                              f(float(infer_row["full_grid_wall_seconds"]), 1),
                              f(float(infer_row["peak_cuda_allocated_gb"]), 2)])

    b1_format_rows, b1_anomaly_rows, b1_numeric_rows = [], [], []
    for run in b1["runs"]:
        m = run["metrics"]
        b1_format_rows.append([run["method"], f(m["json_valid_rate"]), f(m["schema_compliance_rate"]),
                               f(m["ingredient_precision"]), f(m["ingredient_recall"]), f(m["ingredient_f1"])])
        anomaly = run["anomalies"]
        counts = anomaly["generated_numeric_value_counts"]
        extreme_by_field = counts["extreme_by_field"]
        b1_anomaly_rows.append([run["method"], anomaly["invalid_json_count"],
                                anomaly["schema_failure_count"], counts["negative"], counts["nonfinite"],
                                *[extreme_by_field.get(field, 0) for field in
                                  ("item_weight_g", "total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g")],
                                anomaly["samples_with_repeated_digit_runs_ge_5"]])
        dish_mae, dish_mse = m["dish_mae"], m["dish_mse"]
        b1_numeric_rows.append([run["method"], f(m["item_weight_mae_g"], 2), f(m["item_weight_mse_g2"], 2),
                                f(dish_mae["total_weight_g"], 2), f(dish_mse["total_weight_g"], 2),
                                f(dish_mae["total_calories_kcal"], 2), f(dish_mse["total_calories_kcal"], 2),
                                f(dish_mae["protein_g"], 2), f(dish_mse["protein_g"], 2),
                                f(dish_mae["fat_g"], 2), f(dish_mse["fat_g"], 2),
                                f(dish_mae["carbohydrate_g"], 2), f(dish_mse["carbohydrate_g"], 2)])
    coverage_rows = []
    for field, v in coverage["fields"].items():
        coverage_rows.append([field, f(v["train_max"], 1), f(v["constraint_cap_2x_train_max"], 1),
                              f(v["validation_max"], 1), v["val_values_above_train_max"],
                              v["val_values_above_cap"]])

    b4_rows = []
    for label, model in b4["models"].items():
        fp = model["error_decomposition"]["false_positive"]
        fn = model["error_decomposition"]["missed_false_negative"]
        tp = model["error_decomposition"]["matched_true_positive"]
        b4_rows.append([label, f(model["ingredient_precision_micro"]), f(model["ingredient_recall_micro"]),
                        f(model["ingredient_f1_micro"]), f(model["item_weight_union_mae_g"], 2),
                        f(model["item_weight_union_mse_g2"], 2),
                        f(tp["mae_g"], 2), f(fn["mae_g"], 2), f(fp["mae_g"], 2),
                        pct(tp["share_of_total_absolute_error"]),
                        pct(fn["share_of_total_absolute_error"]), pct(fp["share_of_total_absolute_error"])])

    figure_dir = out / "next_diagnostics_figures"
    plot_figures(base_grid, new_grid, clip, b4, figure_dir)

    # Pull the same fixed sample cases from the stored greedy and best-grid predictions.
    preds = {}
    preds.update(_prediction_map(out / "caption_decoding_grid_val/predictions.jsonl"))
    preds.update(_prediction_map(out / "caption_enhancement_decoding/predictions.jsonl"))
    cases = [("Aburaage/Aburaage_0074.jpg", "A2-HR recognizes aburaage"),
             ("Agedashi_tofu/Agedashi_tofu_0033.jpg", "Beam search recovers the main dish"),
             ("Abalone/Abalone_0080.jpg", "A2 base is correct; enhanced variants err")]
    example_rows = []
    for filename, note in cases:
        key = ("A2", "greedy", filename)
        row = preds.get(key)
        if row is None:
            continue
        refs = row["references"]
        example_rows.append([filename, refs[0] if refs else "",
                             preds[("A2", "greedy", filename)]["prediction"],
                             preds[("A2-HR-320", "greedy", filename)]["prediction"],
                             preds[("A2-HR-320", "beam5_lp07", filename)]["prediction"],
                             preds[("A3", "greedy", filename)]["prediction"],
                             preds[("A3-FT", "greedy", filename)]["prediction"],
                             preds[("A3-FT", "beam3_lp10", filename)]["prediction"], note])

    clip_rows = []
    for label, item in clip["condition_metrics"].items():
        metrics = item["caption_metrics"]
        diag = item["generation_diagnostics"]
        clip_rows.append([label, *[f(metrics[key]) for key in METRICS],
                          diag["unique_full_text_count_exact_normalized"],
                          diag["samples_beyond_first_occurrence_of_full_text"],
                          diag["captions_with_repeated_bigram"],
                          diag["repeated_bigram_excess_total"]])
    clip_examples = []
    for line in (out / "a3_clip_diagnostics/paired_examples.jsonl").read_text(encoding="utf-8").splitlines()[:3]:
        row = json.loads(line)
        clip_examples.append([row["filename"], row["references"][0] if row["references"] else "",
                              row["correct_image_features"], row["deranged_other_image_features"],
                              row["dataset_mean_patch_features"]])

    b4_gradient_rows = []
    for name in ("class_scale", "global_scale", "pos_weight_raw"):
        grad = grads[name]
        norms = grad["lambda_weighted_encoder_layer11_gradient_norms"]
        cos = grad["pairwise_cosines"]
        b4_gradient_rows.append([name, grad["classification_loss_kind"],
                                 f(norms["ingredient"], 3), f(norms["item_mass"], 3), f(norms["dish"], 3),
                                 f(cos["ingredient_vs_item_mass"], 3), f(cos["ingredient_vs_dish"], 3),
                                 f(cos["item_mass_vs_dish"], 3)])

    lines = [
        "# FoodLens 下一阶段验证集诊断报告",
        "",
        "## 范围与协议",
        "",
        "本报告仅使用既定验证集：Food-500 Cap 的 993 张验证图像、Nutrition5k-student 的 414 个验证样本；B1 约束覆盖审计另读取训练标签构造上界。没有读取或评价正式测试集，没有训练新模型，也没有覆盖先前权重、配置和预测产物。Captioning 网格沿用原六种设置与 PTB 评价协议；验证集 CIDEr-D 只用于网格内展示/诊断，不代表测试表现。",
        "",
        "## 1. Captioning 增强模型与解码网格",
        "",
        "### Greedy：训练配置变化的直接对照",
        "",
        "| 模型 | " + " | ".join(METRICS) + " |",
        "| --- | " + " | ".join("---:" for _ in METRICS) + " |",
        *["| " + " | ".join(row) + " |" for row in captions_table],
        "",
        "A2-HR-320 相对 A2-Base 在 Greedy 下七项均提升；A3-FT 相对 A3-Base 在 Greedy 下七项均提升。这部分是训练设置/训练图像尺度的收益，尚未叠加 Beam Search。A2-HR 把输入从 224 提到 320（仍解冻 ResNet layer4）；A3-FT 保持 224，但从只解冻 ViT 最后一层扩展为解冻 layers.8–11。两者基础训练均为 30 轮，沿用对应实验的其余训练协议。",
        "",
        "### 每个模型的验证集 CIDEr-D 最佳网格项",
        "",
        "| 模型 | 验证集最优解码 | " + " | ".join(METRICS) + " |",
        "| --- | --- | " + " | ".join("---:" for _ in METRICS) + " |",
        *["| " + " | ".join(row) + " |" for row in best_rows],
        "",
        "### 解码收益与训练收益拆分（CIDEr-D）",
        "",
        table(["模型族", "增强模型", "增强模型最佳解码", "Greedy 训练配置增益", "增强模型内解码增益", "相对基础 Greedy 总增益"], decode_gain),
        "",
        "六种设置的完整七指标记录在 `outputs/caption_enhancement_decoding/metrics.csv`。CIDEr-D 随解码设置变化如下：",
        "",
        table(["解码设置", "A2-HR-320", "A3-FT"], [
            [rows[0]["decoder"], f(float(next(r for r in rows if r["model"] == "A2-HR-320" and r["decoder"] == rows[0]["decoder"])["CIDEr-D"])),
             f(float(next(r for r in rows if r["model"] == "A3-FT" and r["decoder"] == rows[0]["decoder"])["CIDEr-D"]))]
            for rows in [[r for r in new_grid if r["model"] in ("A2-HR-320", "A3-FT") and r["decoder"] == decoder]
                         for decoder in ("greedy", "beam2_lp07", "beam3_lp00", "beam3_lp07", "beam3_lp10", "beam5_lp07")]
        ]),
        "",
        f"![Captioning training and decoding gains]({(figure_dir / 'caption_cider_training_vs_decoding.png').as_posix()})",
        "",
        "### 训练成本与生成案例",
        "",
        table(["模型", "最佳轮次", "参数量", "30轮累计 epoch 时间(min)", "训练峰值显存(GB)", "完整解码网格时间(s)", "网格峰值显存(GB)"], training_rows),
        "",
        "累计 epoch 时间为训练历史中逐轮 `epoch_seconds` 求和（含每轮验证，不含进程启动与 checkpoint 写盘）；基础与增强模型均在本机 RTX 4060 Laptop GPU 上完成。",
        "",
        table(["验证图像", "参考描述", "A2 Base Greedy", "A2-HR Greedy", "A2-HR Beam-5 lp0.7", "A3 Base Greedy", "A3-FT Greedy", "A3-FT Beam-3 lp1.0", "观察"], example_rows),
        "",
        "这些例子显示解码配置会改变具体食材描述：Agedashi tofu 样本中，A2-HR 的 Greedy 错认，Beam-5 又回到正确主菜；也存在增强模型误判而基础模型正确的 Abalone 样本。表中样本仅作定性说明，不替代整体指标。",
        "",
        "## 2. A3-CLIP 失败诊断（未重训）",
        "",
        "### 实现核查",
        "",
        "- 预处理：共享验证变换为 `Resize(256) → CenterCrop(224) → ToTensor → ImageNet Normalize`；CLIP 分支反归一化回 RGB 后再使用 CLIP mean/std，均值/标准差与 OpenAI ViT-B/16 权重配置一致。本机 OpenCLIP 权重元数据的验证预处理为 shortest-side 224、bicubic；当前共享流程是 shortest-side 256 后裁到 224，且 torchvision Resize 默认 bilinear。**这是确认的预训练输入预处理不匹配**（有中心裁切/放大差异且插值不同），可能损害 CLIP 特征，但现有证据不能断言它单独造成崩塌。",
        "- Patch 特征：使用 ViT-B/16 的 14×14 网格，共 196 个 patch token；加入位置编码与 CLS 后送入 CLIP Transformer，经过 `ln_pre`、Transformer、`ln_post` 后丢弃 CLS。A3 自己的投影层把 768 维 patch 映射到 512 维。现有诊断记忆形状为 196×512，投影特征范数均值/标准差为 %.3f/%.3f。" % (clip["visual_feature_norm_mean"], clip["visual_feature_norm_std"]),
        "- 特征归一化：CLIP patch tokens 经过 `ln_post`，没有再做逐 token L2 归一化；随后由 A3 学习的线性投影映射到 Decoder 维度。CLIP 对比式全局图像向量常做 L2 归一化，但当前输入是空间 patch 表示，未 L2 归一化本身不能据此判定为实现错误；投影后记忆范数统计已记录。",
        "- Decoder：四层、512 维、8 头的 PyTorch Transformer Decoder；上三角布尔 causal mask 将未来 token 置为不可见，视觉 memory 传入每层 cross-attention。代码路径正确连通。",
        "- 冻结/优化：A3-CLIP 配置冻结第 1 轮，随后仅解冻 CLIP 的 `layers.11`；AdamW 的视觉/解码器初始学习率分别为 1e-5/3e-4，AMP 开启。训练 CE 从 %.3f 降到 %.3f，但 30 轮中最佳验证 CIDEr-D 出现在第 3 轮（%.4f），说明 token CE 改善没有转成验证集描述质量改善。" % (5.1277, 1.9013, 0.137751),
        "",
        "### 现有 checkpoint 的特征介入实验（993 张验证图像）",
        "",
        table(["特征条件", *METRICS, "全文唯一数", "重复全文样本数", "含重复 bigram 描述数", "重复 bigram 超额数"], clip_rows),
        "",
        table(["验证图像", "参考描述", "正确图像特征", "换成其他图像特征", "逐 patch 均值特征"], clip_examples),
        "",
        "正确图像记忆与随机无固定点置换后的特征相比，879/993（88.5%%）预测全文发生变化；CIDEr-D 从 %.4f 降至 %.4f。替换为验证图像逐 patch 均值特征后，993 张全部变化，但输出塌缩到 1 条全文，CIDEr-D 为 %.4f。正确特征仍只有 33 条不同全文；按大小写折叠并压缩空白后，有 960/993（96.7%%）个样本超出各全文首次出现的数量。" % (
            clip["condition_metrics"]["correct_image_features"]["caption_metrics"]["CIDEr-D"],
            clip["condition_metrics"]["deranged_other_image_features"]["caption_metrics"]["CIDEr-D"],
            clip["condition_metrics"]["dataset_mean_patch_features"]["caption_metrics"]["CIDEr-D"]),
        "",
        "重复率定义：全文唯一数按 lower-case + whitespace collapse 后精确比对；`样本超出首次出现数 = 993 - 唯一全文数`；词重复用 `[a-z0-9]+`（可跟 `'s`）分词，统计相邻同词对/千词及每句内重复 bigram 的超额出现次数。正确/置换条件均无相邻重复词；重复 bigram 描述为 82/993，超额次数 247。",
        "",
        f"![CLIP 视觉特征对照]({(figure_dir / 'a3_clip_visual_dependence.png').as_posix()})",
        "",
        "**诊断结论：**未发现 patch 提取、特征投影、cross-attention 或 causal mask 断连错误；生成对视觉记忆有响应，但 CIDEr-D 对随机错配仅小幅下降，且输出仍高度塌缩，说明模型不是完全忽略图像，可能是视觉区分信号偏弱或语言先验占主导。确认存在预训练前处理不匹配，建议下一阶段先改为 CLIP 专用 shortest-side 224 + bicubic 验证变换，并配套检查训练变换和归一化链路，再做独立重训对照。当前仅报告问题与修复方案，不改现有代码、不启动重训；重训决策留待后续。",
        "",
        "## 3. B1 数值约束解码",
        "",
        "### 格式与食材指标",
        "",
        table(["方法", "JSON 有效率", "Schema 合规率", "P", "R", "F1"], b1_format_rows),
        "",
        "异常值统计中，极端数值定义沿用原审计：单个字段值 > max(1000, 10×该字段训练集最大值)；重复数字统计原始生成文本中的 ≥5 连续相同数字。",
        "",
        table(["方法", "无效 JSON", "Schema 失败", "负值", "非有限值", "极端食材重量", "极端总重量", "极端热量", "极端蛋白质", "极端脂肪", "极端碳水", "含重复数字样本"], b1_anomaly_rows),
        "",
        "### 六项物理数值误差（验证集原始单位）",
        "",
        table(["方法", "食材重量 MAE(g)", "食材重量 MSE(g²)", "总重量 MAE(g)", "总重量 MSE(g²)", "热量 MAE(kcal)", "热量 MSE(kcal²)", "蛋白质 MAE(g)", "蛋白质 MSE(g²)", "脂肪 MAE(g)", "脂肪 MSE(g²)", "碳水 MAE(g)", "碳水 MSE(g²)"], b1_numeric_rows),
        "",
        "自由生成和格式约束仍出现极端数字；格式约束只保证语法/Schema，未解决数值爆炸。训练集数值上界约束将六类异常数降为 0，食材重量 MAE/MSE 从 70.20/775,955 降至 44.98/17,011；但总重量和热量误差仍较大。食材 F1 为 0.3633，与格式约束 0.3634 几乎相同，未见明显识别损失。",
        "",
        "### 训练集约束对验证标签的覆盖",
        "",
        table(["字段", "Train max", "解码 cap=2×max", "Val max", "Val>train max", "Val>cap"], coverage_rows),
        "",
        f"训练集唯一食材数上界为 {coverage['item_count_constraint']['train_max_unique_items']}，验证集最大为 {coverage['item_count_constraint']['validation_max_unique_items']}；训练集连续重复数字上界为 {coverage['max_consecutive_same_digit_constraint']['train_max_run']}，验证标注 3,847 个数值中有 {coverage['max_consecutive_same_digit_constraint']['validation_numeric_values_over_train_run']} 个超出。当前验证集没有数值或食材数量被这些硬上界排除。训练集极值本身很大（例如碳水 844.6g），所以 2× cap 相当宽；但未来若目标超过 cap，解码器仍会禁止该真值，未覆盖分布外长尾。",
        "",
        "## 4. B4 食材错误与重量回归关系",
        "",
        table(["模型", "P", "R", "F1", "union MAE(g)", "union MSE(g²)", "匹配 TP MAE", "漏检 FN MAE", "误报 FP MAE", "TP 绝对误差份额", "FN 份额", "FP 份额"], b4_rows),
        "",
        "食材名采用精确匹配，重复同名重量先求和。每盘按预测/目标食材并集给每个名称一个重量误差配对：TP 用预测−真值，漏检以 0 作为预测，误报以 0 作为真值。因此该总体 MAE/MSE把分类漏检/误报产生的整份重量也计入，不会只在成功匹配项上报数。",
        "",
        "误报与漏检合计解释了 86% 左右的绝对重量误差；仅已正确识别项上的回归误差约占 12–14%。以 pos_weight_raw 为例，误报占 57.4%、漏检占 28.8%，匹配食材回归只占 13.8%。在至少有一个正确食材的盘子中，盘级 F1 与匹配项 MAE 的 Spearman 相关约为 −0.10 至 −0.18，关系偏弱；因此当前主要瓶颈是食材名单错误，不是识别正确后的重量回归。",
        "",
        "低频组（训练出现次数<10）仍没有匹配 TP：class_scale/global_scale 各漏检 98 个验证食材，pos_weight_raw 匹配 4 个、漏检 94 个。pos_weight_raw 将总体 F1 从 class_scale 的 0.3034 提升至 0.3280，union MAE 从 39.84 降至 39.24g，改善有限；classification threshold 取验证集最优 F1 点（class_scale 0.15、global_scale 0.175、pos_weight_raw 0.40），这是验证指标选择，不是测试调参。",
        "",
        "### 多任务损失与共享编码器梯度",
        "",
        table(["训练变体", "分类损失", "分类梯度范数", "食材重量梯度范数", "盘级回归梯度范数", "cos(cls,item)", "cos(cls,dish)", "cos(item,dish)"], b4_gradient_rows),
        "",
        "这些梯度来自同一固定 train batch（8 样本）与共享 ViT 第 12 层的一次诊断，不是全训练集估计。普通 BCE 的分类梯度显著小于两个回归梯度，类别加权后分类梯度增大，但盘级回归仍更强；任务梯度余弦多为轻微负值，提示存在一定竞争。class_scale 验证 Huber 分量为 classification 0.0908、item 3.6499、dish 0.1115；global_scale item 分量 0.1777。不同归一化方案的损失单位不同，不能把分量大小直接当作任务质量或跨配置优劣。现阶段最有据可依的改进方向是降低误报/漏检，而不是继续大规模调回归 loss 权重。",
        "",
        f"![B4 重量误差分解]({(figure_dir / 'b4_item_weight_error_decomposition.png').as_posix()})",
        "",
        "## 总结：事实、推断与未确认项",
        "",
        "**已验证事实：**增强 captioning Greedy 下两组七项指标均高于对应基础模型；Beam Search 在 A2-HR/A3-FT 上继续抬升 CIDEr-D。A3-CLIP 解码输出会随 patch memory 变化，但仍只有 33 种全文。B1 数值约束消除既有异常输出且未损害验证食材 F1。B4 并集重量误差多数来自食材漏检/误报。",
        "",
        "**依据统计的推断：**更高输入分辨率和进一步解冻视觉层对该验证划分有帮助；A3-CLIP 失败更可能是视觉语义区分弱或训练/预处理不匹配，而不是 cross-attention 完全断连；B4 应优先降低 false positives/false negatives。",
        "",
        "**仍未确认：**CLIP 的 resize/crop 插值差异是否导致主要性能损失；B4 低频误差由训练稀缺、外观相似还是阈值造成；训练上界之外的真实数值是否会出现。上述问题需要独立、单变量验证。",
        "",
        "## 产物索引",
        "",
        "- Captioning 增强六设置完整预测/指标：`outputs/caption_enhancement_decoding/`；原基础网格仍在 `outputs/caption_decoding_grid_val/`。",
        "- A3-CLIP 对照完整预测、配对案例、统计：`outputs/a3_clip_diagnostics/`。",
        "- B1 新覆盖审计：`outputs/b1_numeric_audit/constraint_coverage.json`；既有三版本预测和汇总仍在 `outputs/b1_constrained_decoding/`。",
        "- B4 逐盘误差分解：`outputs/b4_error_decomposition/summary.json`、`per_dish.csv`；梯度诊断沿用 `outputs/b4_gradient_diagnostics/`。",
        "- 图表：`outputs/next_diagnostics_figures/`。",
        "- 可复现入口：`scripts/evaluate_caption_enhancement_decoding.py`、`scripts/diagnose_a3_clip_visual_dependence.py`、`scripts/analyze_b1_constraint_coverage.py`、`scripts/analyze_b4_error_decomposition.py`、`scripts/build_next_diagnostics_report.py`。",
        "",
    ]
    report = PROJECT / "NEXT_DIAGNOSTICS_REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    build_report()
