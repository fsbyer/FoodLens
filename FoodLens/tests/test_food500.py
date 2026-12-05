from foodlens.datasets.food500_cap import make_fixed_split, collate_train
from foodlens.tokenizer import Vocabulary
import torch


def test_fixed_split_groups_captions_and_quarantines_overlap():
    rows = []
    for image_id in range(10):
        for caption_id in range(2):
            rows.append({"cat": "dish", "filename": f"dish/{image_id}.jpg",
                         "caption": f"a dish number {image_id} view {caption_id}"})
    train, val, train_images, val_images, excluded = make_fixed_split(
        rows, val_fraction=0.2, seed=7, excluded_filenames=["dish/9.jpg"])
    assert not (set(train_images) & set(val_images))
    assert all(row["filename"] != "dish/9.jpg" for row in train + val)
    assert len(excluded) == 2
    assert len(val) == 4  # Both captions for each selected validation image.
    again = make_fixed_split(rows, val_fraction=0.2, seed=7, excluded_filenames=["dish/9.jpg"])
    assert train_images == again[2] and val_images == again[3]


def test_vocabulary_and_teacher_forcing_batch():
    vocab = Vocabulary.build(["Fresh green salad.", "A green salad!"])
    encoded = vocab.encode("Fresh salad.")
    assert vocab.decode(encoded) == "fresh salad."
    batch = [(torch.zeros(3, 8, 8), torch.tensor(encoded), "a.jpg"),
             (torch.ones(3, 8, 8), torch.tensor(vocab.encode("green")), "b.jpg")]
    images, tokens, names = collate_train(batch, vocab.pad_id)
    assert images.shape == (2, 3, 8, 8)
    assert tokens.shape[0] == 2 and tokens[1, -1].item() == vocab.pad_id
    assert names == ["a.jpg", "b.jpg"]
