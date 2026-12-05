"""Create the frozen task-1 validation/test comparison artifacts."""
from __future__ import annotations

import csv
import json
import os
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/.matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = ROOT / "outputs/final_acceptance_test"
VAL = ROOT / "outputs/final_acceptance_validation_special_mask"
METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")
CASES = (
    ("Success: crab puffs", "Crab_puff/Crab_puff_0141.jpg"),
    ("Food-category error: banh bo", "Banh_bo/Banh_bo_0097.jpg"),
    ("Repetition error: burrito", "Burrito/Burrito_0091.jpg"),
)
CASE_MODEL = "A2-HR-320-beam5-lp07"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def fmt(value):
    return f"{value:.4f}"


def main():
    val_summary = read_json(VAL / "summary.json")
    test_summary = read_json(OUT / "summary.json")
    val_models, test_models = val_summary["models"], test_summary["models"]
    if set(val_models) != set(test_models):
        raise ValueError("Validation and test model groups differ")
    if test_summary["protocol"]["n_images"] != 4938:
        raise ValueError("Unexpected test evaluation sample count")
    if any(row["n_images"] != 4938 for row in test_models.values()):
        raise ValueError("Not all model groups used the same 4,938-image test range")

    names = list(test_models)
    rows = []
    for name in names:
        val, test = val_models[name], test_models[name]
        row = {
            "model": name,
            "checkpoint": test["checkpoint"],
            "epoch": test["checkpoint_epoch_field"],
            "decoder": test["decoder"]["decoder"],
            "beam_size": test["decoder"]["beam_size"],
            "length_penalty": test["decoder"]["length_penalty"],
            "image_size": test["image_size"],
            "test_images": test["n_images"],
            "test_inference_seconds": test["inference_wall_seconds"],
            "test_peak_cuda_allocated_gb": test["peak_cuda_allocated_gb"],
            "val_mean_length": val["diagnostics"]["generation_length_tokens"]["mean"],
            "test_mean_length": test["diagnostics"]["generation_length_tokens"]["mean"],
        }
        for metric in METRICS:
            row[f"val_{metric}"] = val["metrics"][metric]
            row[f"test_{metric}"] = test["metrics"][metric]
            row[f"delta_test_minus_val_{metric}"] = test["metrics"][metric] - val["metrics"][metric]
        rows.append(row)

    csv_path = OUT / "validation_test_comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Primary metric overview: paired CIDEr-D values, preserving the fixed group order.
    fig, ax = plt.subplots(figsize=(12, 6.2), constrained_layout=True)
    x = list(range(len(names)))
    width = 0.38
    val_scores = [val_models[n]["metrics"]["CIDEr-D"] for n in names]
    test_scores = [test_models[n]["metrics"]["CIDEr-D"] for n in names]
    ax.bar([i - width / 2 for i in x], val_scores, width, label="Validation (993)", color="#4C78A8")
    ax.bar([i + width / 2 for i in x], test_scores, width, label="Test (4,938 available)", color="#F58518")
    ax.set_ylabel("CIDEr-D")
    ax.set_title("Food-500 Cap: frozen validation vs. test CIDEr-D")
    ax.set_xticks(x, [n.replace("-", "\n", 1) for n in names], rotation=0, fontsize=8)
    ax.set_ylim(0, max(val_scores + test_scores) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    fig.savefig(OUT / "validation_test_cider.png", dpi=180)
    plt.close(fig)

    test_rows = read_jsonl(OUT / "predictions.jsonl")
    case_index = {(r["model"], r["filename"]): r for r in test_rows}
    case_records = []
    image_root = ROOT / test_summary["protocol"]["image_root"]
    for title, filename in CASES:
        row = case_index[(CASE_MODEL, filename)]
        case_records.append({"title": title, "filename": filename, "references": row["references"],
                             "prediction": row["prediction"], "image": image_root / Path(*filename.split("/"))})

    fig, axes = plt.subplots(len(case_records), 2, figsize=(15, 12),
                             gridspec_kw={"width_ratios": [1.0, 1.45]})
    fig.suptitle("Representative frozen-test examples — A2-HR-320 Beam-5, lp=0.7", fontsize=15)
    for ax, case in zip(axes[:, 0], case_records):
        with Image.open(case["image"]) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(case["title"], loc="left", fontsize=12, weight="bold")
        ax.axis("off")
    for ax, case in zip(axes[:, 1], case_records):
        ax.axis("off")
        refs = "\n".join(f"• {ref}" for ref in case["references"][:2])
        txt = (f"{case['filename']}\n\nReference(s):\n{refs}\n\n"
               f"Prediction:\n{case['prediction']}")
        ax.text(0.01, 0.95, textwrap.fill(txt, width=94, replace_whitespace=False),
                va="top", ha="left", fontsize=10, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "representative_test_cases.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    case_lines = ["# Frozen test-set examples", "",
                  f"All examples use `{CASE_MODEL}`. These are descriptive examples, not a tuning set.", ""]
    for case in case_records:
        case_lines.extend([f"## {case['title']}", "", f"Image: `{case['filename']}`", "",
                           "Reference: " + " / ".join(case["references"][:2]), "",
                           "Prediction: " + case["prediction"], ""])
    (OUT / "representative_test_cases.md").write_text("\n".join(case_lines), encoding="utf-8")

    all_metrics_table = ["| 配置 | " + " | ".join(METRICS) + " |", "|---|" + "|".join(["---:"] * len(METRICS)) + "|"]
    for name in names:
        metric_values = " | ".join(fmt(test_models[name]["metrics"][m]) for m in METRICS)
        all_metrics_table.append(f"| {name} | {metric_values} |")
    cider_delta_lines = []
    for name in names:
        va = val_models[name]["metrics"]["CIDEr-D"]
        te = test_models[name]["metrics"]["CIDEr-D"]
        delta = te - va
        pct = delta / va * 100 if va else 0
        cider_delta_lines.append(
            f"| {name} | {fmt(va)} | {fmt(te)} | {delta:+.4f} ({pct:+.1f}%) | "
            f"{test_models[name]['inference_wall_seconds']:.1f} |"
        )

    config_lines = ["| 评价组 | Checkpoint（epoch） | 图像尺寸 | 解码 |", "|---|---|---:|---|"]
    for name in names:
        item = test_models[name]
        checkpoint_rel = Path(item["checkpoint"]).relative_to(ROOT).as_posix()
        decoder = item["decoder"]
        decode_label = "Greedy" if decoder["decoder"] == "greedy" else (
            f"Beam-{decoder['beam_size']}, lp={decoder['length_penalty']:.1f}")
        config_lines.append(
            f"| {name} | `{checkpoint_rel}` (epoch {item['checkpoint_epoch_field']}) | "
            f"{item['image_size']} | {decode_label} |"
        )

    report = [
        "# FoodLens 任务一正式测试结果", "",
        "正式评价按已冻结的八组 checkpoint 与推理配置运行，没有根据测试结果改动参数。测试 manifest 有 4,940 张唯一图像；按既有记录，当前可用 `test_images` 中的 4,938 张统一参与八组评价。未提供替代图片。",
        "", "## 测试集七项指标", "", *all_metrics_table, "",
        "## 验证/测试 CIDEr-D 对照与推理时间", "",
        "| 配置 | Val CIDEr-D (993) | Test CIDEr-D (4,938) | Test − Val | Test 推理秒 |",
        "|---|---:|---:|---:|---:|", *cider_delta_lines, "",
        "![Validation and test CIDEr-D comparison](validation_test_cider.png)", "",
        "## 结论", "",
        "- A2-HR-320 在两套划分上均保持领先：Greedy 的 CIDEr-D 为 Val 0.5911 / Test 0.5541；Beam-5、lp=0.7 为 Val 0.6228 / Test 0.5921。高分辨率 A2 的优势能泛化到测试集，测试集分数低于验证集但排序领先。",
        "- A2-Base Greedy 的测试 CIDEr-D 为 0.5254，A3-Base 为 0.4637，A3-FT Greedy 为 0.4682。各自均延续验证集模型排序；A3-FT 的 Val→Test 降幅相对更大（Greedy 0.0517，Beam 0.0772），且 A3-FT 相对 A3-Base Greedy 的优势从验证集 0.0336 收窄至测试集 0.0045，表明该微调收益泛化较弱。",
        "- Beam 对三个预设模型的 CIDEr-D 在测试集均高于对应 Greedy：A1 +0.0315、A2-HR-320 +0.0380、A3-FT +0.0208。A2-HR-320 Beam-5 为八组总体最佳。",
        "- 测试集 BLEU-1 至 BLEU-4、METEOR、ROUGE-L 与 CIDEr-D 的完整验证/测试数值和逐指标差值见 `validation_test_comparison.csv`。",
        "- 八组推理时间合计约 {:.1f} 秒（模型推理计时之和），RTX 4060 Laptop GPU；每组显存峰值、生成长度与权重信息保存在 `summary.json`。".format(sum(x["inference_wall_seconds"] for x in test_models.values())),
        "", "## 冻结 checkpoint 与解码配置", "", *config_lines,
        "", "冻结配置文件：`configs/captioning_final_test.json`。实际运行命令：",
        "", "```powershell",
        r".\.venv\Scripts\python.exe scripts\evaluate_captioning_frozen.py --split test --confirm-test --output-dir outputs\final_acceptance_test",
        "```",
        "", "## 成功与失败案例", "",
        "案例来自总体测试 CIDEr-D 最高的 A2-HR-320 Beam-5、lp=0.7，仅作定性说明。可见图片、参考文本与生成文本见 `representative_test_cases.png` 和 `representative_test_cases.md`。成功样例正确概括 crab puffs 的类别和外观；失败样例将 banh bo 误认为 almond biscuits，另一个 burrito 样例出现重复短语，显示细粒度类别混淆及重复生成仍存在。",
        "", "## 运行记录与产物", "",
        f"- 评价图片根目录：`{test_summary['protocol']['image_root']}`。",
        "- 排除的不可用图像：`" + "`, `".join(test_summary["protocol"]["excluded_missing_images"]) + "`。每组均为 4,938 张。",
        "- 所有权重、图像尺寸、词表 hash、解码设置、完整预测、七项指标、每组推理时间和 CUDA 峰值见 `summary.json`；逐行预测见 `predictions.jsonl`。",
        "- 评分统一使用 COCO-caption PTBTokenizer 与项目 BLEU-1～4、METEOR、ROUGE-L、CIDEr-D 实现。模型选择或推理配置没有再基于测试集调整。",
    ]
    (OUT / "TASK1_FINAL_TEST_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(json.dumps({"output_dir": str(OUT), "rows": len(rows), "total_inference_seconds": sum(
        x["inference_wall_seconds"] for x in test_models.values()), "artifacts": [
            str(OUT / "validation_test_comparison.csv"), str(OUT / "validation_test_cider.png"),
            str(OUT / "representative_test_cases.png"), str(OUT / "representative_test_cases.md"),
            str(OUT / "TASK1_FINAL_TEST_REPORT.md")],
            "top_test_cider": max(test_models, key=lambda n: test_models[n]["metrics"]["CIDEr-D"])},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
