import json

import pytest
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from foodlens.datasets.nutrition5k import (Nutrition5kDataset, build_ingredient_vocab,
                                          collate_nutrition)
from foodlens.datasets.nutrition_json import (NutritionJsonDataset, NutritionJsonTokenizer,
                                               collate_nutrition_json)
from foodlens.evaluation.nutrition_metrics import evaluate_nutrition_predictions
from foodlens.models.b4_multitask import B4NutritionNet
from foodlens.models.b1_structured_json import load_a3_compatible_weights
from foodlens.training.nutrition_objectives import (B4TargetStats, b4_multitask_loss,
                                                    b4_prediction_to_json, build_b4_target_stats)


def _record(split="train", name="bacon"):
    target = {"items": [{"name": name, "weight_g": 23.0}], "total_weight_g": 23.0,
              "total_calories_kcal": 124.4, "protein_g": 8.5, "fat_g": 9.7, "carbohydrate_g": 0.3}
    return {"dish_id": "dish_1", "image": f"images/{split}/dish_1.png", "split": split, "target": target}


def test_b1_tokenizer_roundtrips_known_and_unknown_names():
    train = [_record(name="bacon"), _record(name="white rice")]
    tokenizer = NutritionJsonTokenizer.from_train_records(train)
    for row in train:
        assert json.loads(tokenizer.decode(tokenizer.encode_target(row["target"]))) == row["target"]
    unseen = _record(name="fictional café item")
    assert json.loads(tokenizer.decode(tokenizer.encode_target(unseen["target"]))) == unseen["target"]


def test_train_only_vocab_and_statistics_reject_other_splits():
    with pytest.raises(ValueError, match="train records only"):
        build_ingredient_vocab([_record("val")])
    with pytest.raises(ValueError, match="train records only"):
        NutritionJsonTokenizer.from_train_records([_record("test")])
    with pytest.raises(ValueError, match="train records only"):
        build_b4_target_stats([_record("val")], {"bacon": 0})


def test_b4_global_item_scale_is_train_only_and_shared():
    train = [_record(name="bacon"), _record(name="white rice")]
    vocab = build_ingredient_vocab(train)
    stats = build_b4_target_stats(train, vocab, item_scale_mode="global")
    restored = B4TargetStats.from_dict(stats.to_dict())
    assert restored.item_scale_mode == "global"
    assert len(set(restored.item_log_mean)) == 1
    assert len(set(restored.item_log_std)) == 1


def test_b1_transfer_interpolates_positions_and_skips_token_specific_layers(tmp_path):
    class TinyTransferModel(torch.nn.Module):
        def __init__(self, position_count):
            super().__init__()
            self.encoder = torch.nn.Linear(2, 2, bias=False)
            self.decoder_position = torch.nn.Parameter(torch.zeros(1, position_count, 2))
            self.embedding = torch.nn.Embedding(3, 2)
            self.classifier = torch.nn.Linear(2, 3)

    source_model = TinyTransferModel(2)
    source_model.decoder_position.data.copy_(torch.tensor([[[0.0, 1.0], [2.0, 3.0]]]))
    checkpoint_path = tmp_path / "a3.pt"
    torch.save({"model": source_model.state_dict()}, checkpoint_path)
    target_model = TinyTransferModel(4)
    original_embedding = target_model.embedding.weight.detach().clone()
    report = load_a3_compatible_weights(target_model, checkpoint_path)
    assert report["loaded_key_count"] == 2
    assert "decoder_position" in report["loaded_keys"]
    assert "embedding.weight" in report["skipped_keys"]
    assert torch.equal(target_model.embedding.weight, original_embedding)
    assert torch.isfinite(target_model.decoder_position).all()


def test_nutrition_datasets_and_collators_read_rgb_image(tmp_path):
    image_path = tmp_path / "images" / "train" / "dish_1.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (12, 8), color=(25, 50, 75)).save(image_path)
    record = _record()
    vocab = build_ingredient_vocab([record])
    task2 = Nutrition5kDataset([record], tmp_path, vocab, transform=ToTensor())
    batch = collate_nutrition([task2[0]])
    assert tuple(batch["image"].shape) == (1, 3, 8, 12)
    assert batch["ingredient_targets"].tolist() == [[1.0]]
    tokenizer = NutritionJsonTokenizer.from_train_records([record])
    json_task = NutritionJsonDataset([record], tmp_path, tokenizer, transform=ToTensor())
    json_batch = collate_nutrition_json([json_task[0]], tokenizer.pad_id, max_length=64)
    assert json.loads(tokenizer.decode(json_batch["target_ids"][0]))["items"][0]["name"] == "bacon"


class _TinyGridEncoder(torch.nn.Module):
    output_dim = 8

    def forward(self, images):
        signal = images.mean((1, 2, 3)).view(-1, 1, 1)
        return signal.expand(-1, 4, self.output_dim), (2, 2)


def test_b4_forward_masked_loss_backward_and_nonnegative_decode():
    train = [_record(), _record(name="bacon")]
    vocab = build_ingredient_vocab(train)
    stats = build_b4_target_stats(train, vocab)
    stats = B4TargetStats.from_dict(stats.to_dict())
    model = B4NutritionNet(1, encoder=_TinyGridEncoder(), dropout=0.0)
    output = model(torch.rand(2, 3, 16, 16))
    batch = {"ingredient_targets": torch.ones(2, 1), "item_weights_g": torch.tensor([[23.0], [23.0]]),
             "dish_targets": torch.tensor([[23.0, 124.4, 8.5, 9.7, 0.3], [23.0, 124.4, 8.5, 9.7, 0.3]])}
    losses = b4_multitask_loss(output, batch, stats)
    losses["total"].backward()
    assert all(torch.isfinite(value) for value in losses.values())
    prediction = b4_prediction_to_json(output, stats)
    assert set(prediction) == {"items", "total_weight_g", "total_calories_kcal", "protein_g", "fat_g", "carbohydrate_g"}
    assert all(value >= 0 for value in prediction.values() if isinstance(value, (float, int)))
    assert all(item["weight_g"] >= 0 for item in prediction["items"])


def test_invalid_json_prediction_is_counted_as_missing_content():
    target = _record()
    scores = evaluate_nutrition_predictions([None], [target])
    assert scores["json_valid_rate"] == 0
    assert scores["schema_compliance_rate"] == 0
    assert scores["ingredient_recall"] == 0
    assert scores["item_weight_mae_g"] == 23
    assert scores["item_weight_mse_g2"] == 23 ** 2
    assert scores["item_weight_absolute_error_quantiles_g"]["median"] == 23
    assert scores["dish_mae"]["total_weight_g"] == 23
    assert scores["dish_mse"]["total_weight_g"] == 23 ** 2
    assert scores["dish_absolute_error_quantiles"]["total_weight_g"]["p99"] == 23


def test_item_mass_mse_uses_union_pairs_and_sums_duplicate_names():
    target = _record()
    prediction = {"items": [{"name": "bacon", "weight_g": 10.0},
                            {"name": "bacon", "weight_g": 3.0},
                            {"name": "rice", "weight_g": 4.0}],
                  "total_weight_g": 23.0, "total_calories_kcal": 124.4,
                  "protein_g": 8.5, "fat_g": 9.7, "carbohydrate_g": 0.3}
    score = evaluate_nutrition_predictions([prediction], [target])
    # Bacon aggregates to 13 g (10 g error); the extra rice is a second 4 g union-pair error.
    assert score["item_weight_pairs"] == 2
    assert score["item_weight_mae_g"] == 7
    assert score["item_weight_mse_g2"] == 58
