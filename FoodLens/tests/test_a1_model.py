import torch

from foodlens.models.a1_cnn_gru import A1CNNGRU


def test_forward_backward_greedy_and_beam():
    model = A1CNNGRU(vocab_size=12, pad_id=0, embedding_dim=16, hidden_dim=24,
                     dropout=0.0, pretrained=False)
    model.set_encoder_trainable(())
    model.train()
    images = torch.randn(2, 3, 64, 64)
    inputs = torch.tensor([[1, 4, 5], [1, 6, 0]])
    targets = torch.tensor([[4, 5, 2], [6, 2, 0]])
    logits = model(images, inputs)
    assert logits.shape == (2, 3, 12)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 12), targets.reshape(-1), ignore_index=0)
    loss.backward()
    assert model.classifier.weight.grad is not None
    assert all(p.grad is None for p in model.encoder.parameters())
    model.eval()
    greedy = model.generate_greedy(images, bos_id=1, eos_id=2, max_length=4)
    assert len(greedy) == 2
    assert model.generate_beam(images[:1], bos_id=1, eos_id=2, beam_size=1, max_length=4) == greedy[0]
    assert len(model.generate_beam(images[:1], bos_id=1, eos_id=2, beam_size=2, max_length=4)) <= 4
