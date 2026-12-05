"""Compare free, schema-constrained, and train-stat-bounded B1 greedy decoding."""
from __future__ import annotations

import argparse
import codecs
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from foodlens.datasets.nutrition5k import NUTRITION_FIELDS, load_split
from foodlens.datasets.nutrition_json import (NutritionJsonDataset, NutritionJsonTokenizer,
                                               collate_nutrition_json)
from foodlens.datasets.transforms import build_transforms
from foodlens.evaluation.nutrition_metrics import (_schema_compliant, evaluate_nutrition_predictions,
                                                    strict_json_loads)
from foodlens.evaluation.structured_text_metrics import compute_structured_text_metrics
from foodlens.models.b1_structured_json import B1StructuredJsonGenerator
from foodlens.training.train_a1 import _autocast, pick_device


REPEATED_DIGITS = re.compile(r"(?<!\d)(\d)\1{4,}(?!\d)")
DISH_FIELDS = NUTRITION_FIELDS


def _training_limits(records):
    maxima = defaultdict(float)
    max_items = 0
    repeated_digit_max = 1
    for row in records:
        aggregated = defaultdict(float)
        for item in row["target"]["items"]:
            aggregated[item["name"]] += max(0.0, float(item["weight_g"]))
        max_items = max(max_items, len(aggregated))
        for value in aggregated.values():
            maxima["item_weight_g"] = max(maxima["item_weight_g"], value)
        for field in DISH_FIELDS:
            maxima[field] = max(maxima[field], max(0.0, float(row["target"][field])))
        for value in [*aggregated.values(), *(float(row["target"][field]) for field in DISH_FIELDS)]:
            rendered = f"{value:.1f}"
            for match in re.finditer(r"\d+", rendered):
                runs = [len(run.group()) for run in re.finditer(r"(\d)\1*", match.group())]
                repeated_digit_max = max(repeated_digit_max, *runs)
    # This conservative 2x envelope is built only from train labels. It allows room for
    # portions larger than any observed training serving while rejecting runaway output.
    caps = {field: round(2.0 * maximum, 1) for field, maximum in maxima.items()}
    return caps, dict(maxima), max(1, max_items), repeated_digit_max


class NutritionSchemaDecoder:
    """Finite-state token mask for the teacher's fixed JSON schema."""

    def __init__(self, tokenizer, *, numeric_caps=None, max_items=151, repeated_digit_max=18):
        self.tok = tokenizer
        self.numeric_caps = numeric_caps
        self.max_items = max_items
        self.repeated_digit_max = repeated_digit_max
        self.name_ids = dict(tokenizer.token_to_ingredient)
        self.byte_ids = {tokenizer.stoi[f"<BYTE_{value:02X}>"]: value for value in range(256)}
        self.id = tokenizer.stoi
        self.reset()

    def reset(self):
        self.state = "root_open"
        self.seen_names = set()
        self.name_bytes = bytearray()
        self.numeric_field = None
        self.numeric_prefix = ""

    def _utf8_prefix_valid(self, content):
        try:
            codecs.getincrementaldecoder("utf-8")("strict").decode(bytes(content), final=False)
            return True
        except UnicodeDecodeError:
            return False

    def _decoded_name(self, content, final=False):
        try:
            name = bytes(content).decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None
        if final and not name.strip():
            return None
        return name

    def _number_prefix_valid(self, prefix):
        if not prefix:
            return True
        if prefix.count(".") > 1:
            return False
        integer, dot, fraction = prefix.partition(".")
        if not integer or (len(integer) > 1 and integer.startswith("0")):
            return False
        if dot and len(fraction) > 1:
            return False
        max_integer_digits = 18
        if len(integer) > max_integer_digits:
            return False
        if self.numeric_caps is None:
            return True
        cap_key = "item_weight_g" if self.numeric_field == "weight_g" else self.numeric_field
        cap = float(self.numeric_caps[cap_key])
        integer_value = int(integer)
        if integer_value > cap:
            return False
        if dot and fraction:
            return integer_value + int(fraction) / 10.0 <= cap + 1e-9
        return True

    def _run_valid(self, prefix):
        if self.numeric_caps is None:
            return True
        integer, _, fraction = prefix.partition(".")
        runs = [len(run.group()) for part in (integer, fraction)
                for run in re.finditer(r"(\d)\1*", part)]
        return max(runs, default=0) <= self.repeated_digit_max

    def _number_complete(self):
        if "." not in self.numeric_prefix:
            return False
        integer, fraction = self.numeric_prefix.split(".", 1)
        if not integer or len(fraction) != 1:
            return False
        value = float(self.numeric_prefix)
        if not torch.isfinite(torch.tensor(value)):
            return False
        cap_key = "item_weight_g" if self.numeric_field == "weight_g" else self.numeric_field
        if self.numeric_caps is not None and value > self.numeric_caps[cap_key] + 1e-9:
            return False
        return self._run_valid(self.numeric_prefix)

    def _digit_candidate(self, digit):
        prefix = self.numeric_prefix + str(digit)
        return self._number_prefix_valid(prefix) and self._run_valid(prefix)

    def allowed_ids(self):
        t = self.id
        state = self.state
        fixed = {
            "root_open": ("<LBRACE>",),
            "root_items_key": ("<KEY_ITEMS>",),
            "root_items_colon": ("<COLON>",),
            "items_open": ("<LBRACKET>",),
            "item_open": ("<LBRACE>",),
            "item_name_key": ("<KEY_NAME>",),
            "item_name_colon": ("<COLON>",),
            "item_weight_comma": ("<COMMA>",),
            "item_weight_key": ("<KEY_WEIGHT>",),
            "item_weight_colon": ("<COLON>",),
            "item_close": ("<RBRACE>",),
            "top_weight_comma": ("<COMMA>",),
            "top_weight_key": ("<KEY_TOTAL_WEIGHT>",),
            "top_weight_colon": ("<COLON>",),
            "top_calories_comma": ("<COMMA>",),
            "top_calories_key": ("<KEY_TOTAL_CALORIES>",),
            "top_calories_colon": ("<COLON>",),
            "top_protein_comma": ("<COMMA>",),
            "top_protein_key": ("<KEY_PROTEIN>",),
            "top_protein_colon": ("<COLON>",),
            "top_fat_comma": ("<COMMA>",),
            "top_fat_key": ("<KEY_FAT>",),
            "top_fat_colon": ("<COLON>",),
            "top_carb_comma": ("<COMMA>",),
            "top_carb_key": ("<KEY_CARBOHYDRATE>",),
            "top_carb_colon": ("<COLON>",),
            "root_close": ("<RBRACE>",),
            "done": ("<EOS>",),
        }
        if state in fixed:
            return [t[token] for token in fixed[state]]
        if state == "items_start":
            allowed = [t["<RBRACKET>"]]
            if self.max_items > 0:
                allowed.append(t["<LBRACE>"])
            return allowed
        if state == "items_after":
            allowed = [t["<RBRACKET>"]]
            if len(self.seen_names) < self.max_items:
                allowed.append(t["<COMMA>"])
            return allowed
        if state == "item_start_after_comma":
            return [t["<LBRACE>"]] if len(self.seen_names) < self.max_items else []
        if state == "item_name":
            allowed = [token_id for token_id, name in self.name_ids.items() if name not in self.seen_names]
            allowed.append(t["<NAME_START>"])
            return allowed
        if state == "name_bytes":
            allowed = [token_id for token_id, value in self.byte_ids.items()
                       if self._utf8_prefix_valid((*self.name_bytes, value))]
            name = self._decoded_name(self.name_bytes, final=True)
            if name is not None and name not in self.seen_names:
                allowed.append(t["<NAME_END>"])
            return allowed
        if state == "number":
            prefix = self.numeric_prefix
            allowed = []
            if "." not in prefix:
                for digit in range(10):
                    if len(prefix) < 18 and (not (prefix == "0" and digit != 0)) and self._digit_candidate(digit):
                        allowed.append(self.byte_ids_to_id[ord("0") + digit])
                if prefix and self._number_prefix_valid(prefix):
                    allowed.append(self.byte_ids_to_id[ord(".")])
            elif len(prefix.split(".", 1)[1]) == 0:
                for digit in range(10):
                    if self._digit_candidate(digit):
                        allowed.append(self.byte_ids_to_id[ord("0") + digit])
            if self._number_complete():
                if self.numeric_field == "weight_g":
                    allowed.append(t["<RBRACE>"])
                elif self.numeric_field == "carbohydrate_g":
                    allowed.append(t["<RBRACE>"])
                else:
                    allowed.append(t["<COMMA>"])
            return allowed
        raise RuntimeError(f"Unknown constrained-decoding state: {state}")

    def consume(self, token_id):
        t = self.id
        state = self.state
        fixed_transitions = {
            "root_open": (t["<LBRACE>"], "root_items_key"),
            "root_items_key": (t["<KEY_ITEMS>"], "root_items_colon"),
            "root_items_colon": (t["<COLON>"], "items_open"),
            "items_open": (t["<LBRACKET>"], "items_start"),
            "item_open": (t["<LBRACE>"], "item_name_key"),
            "item_name_key": (t["<KEY_NAME>"], "item_name_colon"),
            "item_name_colon": (t["<COLON>"], "item_name"),
            "item_weight_comma": (t["<COMMA>"], "item_weight_key"),
            "item_weight_key": (t["<KEY_WEIGHT>"], "item_weight_colon"),
            "item_weight_colon": (t["<COLON>"], "number"),
            "item_close": (t["<RBRACE>"], "items_after"),
            "top_weight_comma": (t["<COMMA>"], "top_weight_key"),
            "top_weight_key": (t["<KEY_TOTAL_WEIGHT>"], "top_weight_colon"),
            "top_weight_colon": (t["<COLON>"], "number"),
            "top_calories_comma": (t["<COMMA>"], "top_calories_key"),
            "top_calories_key": (t["<KEY_TOTAL_CALORIES>"], "top_calories_colon"),
            "top_calories_colon": (t["<COLON>"], "number"),
            "top_protein_comma": (t["<COMMA>"], "top_protein_key"),
            "top_protein_key": (t["<KEY_PROTEIN>"], "top_protein_colon"),
            "top_protein_colon": (t["<COLON>"], "number"),
            "top_fat_comma": (t["<COMMA>"], "top_fat_key"),
            "top_fat_key": (t["<KEY_FAT>"], "top_fat_colon"),
            "top_fat_colon": (t["<COLON>"], "number"),
            "top_carb_comma": (t["<COMMA>"], "top_carb_key"),
            "top_carb_key": (t["<KEY_CARBOHYDRATE>"], "top_carb_colon"),
            "top_carb_colon": (t["<COLON>"], "number"),
            "root_close": (t["<RBRACE>"], "done"),
            "done": (t["<EOS>"], "done"),
        }
        if state in fixed_transitions:
            expected, next_state = fixed_transitions[state]
            if token_id != expected:
                raise ValueError(f"Illegal token in {state}: {self.tok.tokens[token_id]}")
            self.state = next_state
            if next_state == "number":
                self.numeric_prefix = ""
                if state == "item_weight_colon":
                    self.numeric_field = "weight_g"
                elif state == "top_weight_colon":
                    self.numeric_field = "total_weight_g"
                elif state == "top_calories_colon":
                    self.numeric_field = "total_calories_kcal"
                elif state == "top_protein_colon":
                    self.numeric_field = "protein_g"
                elif state == "top_fat_colon":
                    self.numeric_field = "fat_g"
                else:
                    self.numeric_field = "carbohydrate_g"
            return
        if state == "items_start":
            if token_id == t["<RBRACKET>"]:
                self.state = "top_weight_comma"
            elif token_id == t["<LBRACE>"]:
                self.state = "item_name_key"
            else:
                raise ValueError("Expected first item or empty list")
            return
        if state == "items_after":
            if token_id == t["<RBRACKET>"]:
                self.state = "top_weight_comma"
            elif token_id == t["<COMMA>"]:
                self.state = "item_start_after_comma"
            else:
                raise ValueError("Expected item separator or list end")
            return
        if state == "item_start_after_comma":
            if token_id != t["<LBRACE>"]:
                raise ValueError("Expected a new item after comma")
            self.state = "item_name_key"
            return
        if state == "item_name":
            if token_id in self.name_ids:
                name = self.name_ids[token_id]
                if name in self.seen_names:
                    raise ValueError(f"Duplicate ingredient: {name}")
                self.seen_names.add(name)
                self.state = "item_weight_comma"
            elif token_id == t["<NAME_START>"]:
                self.name_bytes = bytearray()
                self.state = "name_bytes"
            else:
                raise ValueError("Expected ingredient token or byte-name start")
            return
        if state == "name_bytes":
            if token_id == t["<NAME_END>"]:
                name = self._decoded_name(self.name_bytes, final=True)
                if name is None or name in self.seen_names:
                    raise ValueError("Empty or duplicate byte-fallback ingredient name")
                self.seen_names.add(name)
                self.state = "item_weight_comma"
            elif token_id in self.byte_ids:
                self.name_bytes.append(self.byte_ids[token_id])
            else:
                raise ValueError("Expected UTF-8 name byte or end")
            return
        if state == "number":
            if token_id == t["<COMMA>"] or token_id == t["<RBRACE>"]:
                if not self._number_complete():
                    raise ValueError("Incomplete numeric value")
                field = self.numeric_field
                if field == "weight_g":
                    if token_id != t["<RBRACE>"]:
                        raise ValueError("Ingredient weight must close its object")
                    self.state = "items_after"
                elif field == "carbohydrate_g":
                    if token_id != t["<RBRACE>"]:
                        raise ValueError("Carbohydrate must close the root object")
                    self.state = "done"
                else:
                    expected = {"total_weight_g": "top_calories_key",
                                "total_calories_kcal": "top_protein_key",
                                "protein_g": "top_fat_key", "fat_g": "top_carb_key"}[field]
                    if token_id != t["<COMMA>"]:
                        raise ValueError(f"{field} must be followed by a comma")
                    self.state = expected
                return
            byte_value = self.byte_ids.get(token_id)
            if byte_value is None:
                raise ValueError("Expected a numeric byte")
            self.numeric_prefix += chr(byte_value)
            return
        raise RuntimeError(f"No consume handler for state={state}")

    def attach_tokenizer_byte_index(self):
        self.byte_ids_to_id = {value: token_id for token_id, value in self.byte_ids.items()}


@torch.inference_mode()
def constrained_generate(model, images, tokenizer, max_length, amp_enabled, amp_dtype, limits=None):
    with _autocast(images.device, amp_enabled, amp_dtype):
        memory, _ = model.encode(images)
    outputs = []
    for batch_index in range(images.shape[0]):
        fsm = NutritionSchemaDecoder(tokenizer, **(limits or {}))
        fsm.attach_tokenizer_byte_index()
        prefix = torch.tensor([[tokenizer.bos_id]], dtype=torch.long, device=images.device)
        sequence = []
        for _ in range(max_length):
            with _autocast(images.device, amp_enabled, amp_dtype):
                logits = model.decode_prefix(memory[batch_index:batch_index + 1], prefix)[0, -1].float()
            allowed = fsm.allowed_ids()
            if not allowed:
                raise RuntimeError(f"Constraint dead end at {fsm.state}, prefix={fsm.numeric_prefix!r}")
            index = torch.tensor(allowed, dtype=torch.long, device=logits.device)
            next_logits = torch.full_like(logits, float("-inf"))
            next_logits[index] = logits[index]
            token_id = int(torch.argmax(next_logits).item())
            sequence.append(token_id)
            fsm.consume(token_id)
            if fsm.state == "done":
                break
            prefix = torch.cat([prefix, torch.tensor([[token_id]], device=images.device)], dim=1)
        outputs.append(sequence)
    return outputs


def _parse_outputs(texts):
    parsed = []
    for text in texts:
        try:
            parsed.append(strict_json_loads(text))
        except (json.JSONDecodeError, TypeError, ValueError):
            parsed.append(None)
    return parsed


def _anomaly_summary(texts, parsed, train_maxima):
    invalid = sum(value is None for value in parsed)
    schema_fail = sum(not _schema_compliant(value) for value in parsed)
    repeated = 0
    extreme = 0
    negative = 0
    nonfinite = 0
    extreme_by_field = defaultdict(int)
    numeric_counts = defaultdict(int)
    for raw, prediction in zip(texts, parsed):
        repeated += bool(REPEATED_DIGITS.search(raw))
        if not isinstance(prediction, dict):
            continue
        values = []
        for item in prediction.get("items", []) if isinstance(prediction.get("items"), list) else []:
            if isinstance(item, dict):
                values.append(("item_weight_g", item.get("weight_g")))
        values.extend((field, prediction.get(field)) for field in DISH_FIELDS)
        for field, raw_value in values:
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            numeric_counts[field] += 1
            if not torch.isfinite(torch.tensor(value)):
                nonfinite += 1
            elif value < 0:
                negative += 1
            elif value > max(1000.0, 10.0 * train_maxima.get(field, 0.0)):
                extreme += 1
                extreme_by_field[field] += 1
    return {"invalid_json_count": invalid, "schema_failure_count": schema_fail,
            "samples_with_repeated_digit_runs_ge_5": repeated,
            "generated_numeric_value_counts": {"negative": negative, "nonfinite": nonfinite,
                                                "extreme": extreme,
                                                "extreme_by_field": dict(extreme_by_field),
                                                "parsed_numeric_values_by_field": dict(numeric_counts)}}


def evaluate(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    paths, data_cfg, model_cfg, train_cfg = (config[key] for key in ("paths", "data", "model", "training"))
    train_records = load_split(paths["annotations_dir"], "train")
    val_records = load_split(paths["annotations_dir"], "val")
    tokenizer = NutritionJsonTokenizer.load(paths["tokenizer"])
    numeric_caps, train_maxima, max_items, repeated_digit_max = _training_limits(train_records)
    _, transform = build_transforms(int(data_cfg["image_size"]))
    dataset = NutritionJsonDataset(val_records, paths["image_root"], tokenizer, transform)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0,
                        collate_fn=lambda batch: collate_nutrition_json(
                            batch, tokenizer.pad_id, int(data_cfg["max_sequence_length"])))
    device = pick_device("auto")
    torch.hub.set_dir(str(paths.get("weights_cache_dir", "data/cache/torch")))
    model = B1StructuredJsonGenerator(
        len(tokenizer.tokens), tokenizer.pad_id, d_model=int(model_cfg["d_model"]),
        num_heads=int(model_cfg["num_heads"]), decoder_layers=int(model_cfg["decoder_layers"]),
        feedforward_dim=int(model_cfg["feedforward_dim"]), max_length=int(data_cfg["max_sequence_length"]),
        dropout=float(model_cfg["dropout"]), pretrained=False,
        backbone_name=str(model_cfg["backbone_name"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    amp_dtype = torch.bfloat16 if str(train_cfg.get("amp_dtype", "float16")).lower() == "bfloat16" else torch.float16
    amp_enabled = bool(train_cfg.get("amp", True) and device.type == "cuda")

    methods = {
        "free_generation": None,
        "format_constrained": {"numeric_caps": None, "max_items": max_items,
                               "repeated_digit_max": 18},
        "train_stat_numeric_constrained": {"numeric_caps": numeric_caps, "max_items": max_items,
                                            "repeated_digit_max": repeated_digit_max},
    }
    result = {"checkpoint": str(args.checkpoint.resolve()), "split": "val",
              "samples": len(val_records), "constraints": {
                  "max_numeric_value": numeric_caps, "train_max_value": train_maxima,
                  "max_unique_items_per_dish": max_items,
                  "max_consecutive_repeated_digits": repeated_digit_max,
                  "origin": "training split only; caps are 2x train maximum, repeated-digit run limit is longest train-label run",
                  "validation_target_audit": {}}, "runs": []}
    for row in val_records:
        if len({item["name"] for item in row["target"]["items"]}) > max_items:
            result["constraints"]["validation_target_audit"].setdefault("samples_over_item_count_cap", 0)
            result["constraints"]["validation_target_audit"]["samples_over_item_count_cap"] += 1
    result["constraints"]["validation_target_audit"].setdefault("samples_over_item_count_cap", 0)
    for field in ["item_weight_g", *DISH_FIELDS]:
        count = 0
        for row in val_records:
            if field == "item_weight_g":
                values = defaultdict(float)
                for item in row["target"]["items"]:
                    values[item["name"]] += float(item["weight_g"])
                count += sum(value > numeric_caps[field] for value in values.values())
            else:
                count += float(row["target"][field]) > numeric_caps[field]
        result["constraints"]["validation_target_audit"][f"{field}_values_over_cap"] = count

    for method, limits in methods.items():
        print(f"Evaluating {method} on {len(val_records)} validation samples")
        rows = []
        for batch in tqdm(loader, desc=method):
            images = batch["image"].to(device, non_blocking=True)
            if limits is None:
                with _autocast(device, amp_enabled, amp_dtype):
                    sequences = model.generate_greedy(images, tokenizer.bos_id, tokenizer.eos_id,
                                                      int(data_cfg["max_sequence_length"]))
            else:
                sequences = constrained_generate(model, images, tokenizer,
                                                 int(data_cfg["max_sequence_length"]), amp_enabled,
                                                 amp_dtype, limits)
            for dish_id, image_path, sequence, record in zip(batch["dish_id"], batch["image_path"],
                                                              sequences, val_records[len(rows):len(rows) + len(sequences)]):
                text = tokenizer.decode(sequence)
                rows.append({"dish_id": dish_id, "image": image_path,
                             "generated_token_count": len(sequence), "prediction_text": text,
                             "prediction": _parse_outputs([text])[0], "target": record["target"]})
        texts = [row["prediction_text"] for row in rows]
        parsed = [row["prediction"] for row in rows]
        metrics = evaluate_nutrition_predictions(parsed,
                                                 [{"dish_id": row["dish_id"], "target": row["target"]}
                                                  for row in rows])
        metrics.update(compute_structured_text_metrics(parsed,
                            [{"dish_id": row["dish_id"], "target": row["target"]} for row in rows], texts))
        run_summary = {"method": method, "metrics": metrics,
                       "anomalies": _anomaly_summary(texts, parsed, train_maxima),
                       "mean_generation_tokens": sum(row["generated_token_count"] for row in rows) /
                                                max(1, len(rows))}
        result["runs"].append(run_summary)
        out = args.output_dir / method
        out.mkdir(parents=True, exist_ok=True)
        with (out / "val_predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        (out / "summary.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()),
                      "runs": [{"method": row["method"], **row["anomalies"],
                                "ingredient_f1": row["metrics"]["ingredient_f1"],
                                "item_weight_mae_g": row["metrics"]["item_weight_mae_g"],
                                "item_weight_mse_g2": row["metrics"]["item_weight_mse_g2"]}
                               for row in result["runs"]]}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=PROJECT / "checkpoints/b1_nutrition5k_student_continue30/best.pt")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT / "outputs/b1_constrained_decoding")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
