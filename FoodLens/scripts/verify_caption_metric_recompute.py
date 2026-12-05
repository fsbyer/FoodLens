"""Recompute stored Food-500 Cap validation caption metrics from saved predictions."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.evaluation.caption_metrics import compute_caption_metrics


SOURCES = (
    ("outputs/caption_decoding_grid_val", ("A1", "A2", "A3")),
    ("outputs/caption_enhancement_decoding", ("A2-HR-320", "A3-FT")),
)
METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "outputs/final_acceptance/metric_recompute_prepatch.json")
    parser.add_argument("--expected-images", type=int, default=993)
    args = parser.parse_args()
    results, manifest = {}, None
    for relative_dir, model_names in SOURCES:
        out_dir = PROJECT / relative_dir
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        groups = defaultdict(list)
        for row in read_jsonl(out_dir / "predictions.jsonl"):
            groups[(row["model"], row["decoder"])].append(row)
        for model_name in model_names:
            for decoder_name, stored_row in summary["models"][model_name]["results"].items():
                rows = groups[(model_name, decoder_name)]
                if len(rows) != args.expected_images:
                    raise ValueError(f"{model_name}/{decoder_name}: {len(rows)} rows, expected {args.expected_images}")
                rows.sort(key=lambda row: row["filename"])
                current_manifest = [(row["filename"], row["references"]) for row in rows]
                if manifest is None:
                    manifest = current_manifest
                elif current_manifest != manifest:
                    raise ValueError(f"Different reference manifest for {model_name}/{decoder_name}")
                references = {row["filename"]: row["references"] for row in rows}
                hypotheses = {row["filename"]: row["prediction"] for row in rows}
                recomputed = compute_caption_metrics(references, hypotheses)
                stored = stored_row["metrics"]
                deltas = {metric: recomputed[metric] - stored[metric] for metric in METRICS}
                results[f"{model_name}/{decoder_name}"] = {
                    "n_images": len(rows), "stored": {key: stored[key] for key in METRICS},
                    "recomputed": recomputed, "delta": deltas,
                    "max_abs_delta": max(abs(value) for value in deltas.values()),
                }
    output = {"split": "validation", "samples": len(manifest or []),
              "scorer": "shared COCO-caption PTBTokenizer, BLEU-1..4, METEOR, ROUGE-L, CIDEr-D",
              "groups": results,
              "all_match_within_1e-12": all(row["max_abs_delta"] <= 1e-12 for row in results.values()),
              "test_split_used": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "groups": len(results),
                      "all_match_within_1e-12": output["all_match_within_1e-12"],
                      "max_abs_delta": max((row["max_abs_delta"] for row in results.values()), default=0.0)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
