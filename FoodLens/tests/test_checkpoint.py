import torch

from foodlens.models.a1_cnn_gru import A1CNNGRU
from foodlens.tokenizer import Vocabulary
from foodlens.training.train_a1 import save_checkpoint


def test_checkpoint_roundtrip(tmp_path):
    vocab = Vocabulary.build(["a fresh meal"])
    model = A1CNNGRU(len(vocab.itos), vocab.pad_id, embedding_dim=8,
                     hidden_dim=12, dropout=0.0, pretrained=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    path = tmp_path / "roundtrip.pt"
    config = {"seed": 1, "training": {}, "paths": {}}
    save_checkpoint(path, model, optimizer, vocab, config, epoch=2, best_cider=0.5, global_step=4,
                    scheduler=scheduler, scaler=scaler)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    restored = A1CNNGRU(len(vocab.itos), vocab.pad_id, embedding_dim=8,
                        hidden_dim=12, dropout=0.0, pretrained=False)
    restored.load_state_dict(checkpoint["model"])
    assert checkpoint["epoch"] == 2 and checkpoint["global_step"] == 4
    assert checkpoint["vocab_tokens"] == vocab.itos
    assert checkpoint["scheduler"]["last_epoch"] == scheduler.state_dict()["last_epoch"]
    assert checkpoint["scaler"] == scaler.state_dict()
    assert all(torch.equal(left, right) for left, right in zip(model.parameters(), restored.parameters()))
