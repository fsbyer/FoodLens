import torch
import torch.nn.functional as F

from foodlens.models.a2_cnn_attention_gru import A2CNNGridAttentionGRU
from foodlens.models.a3_vit_transformer import A3ViTTransformer


def _caption_batch():
    images = torch.randn(2, 3, 64, 64)
    tokens = torch.tensor([[1, 4, 5], [1, 6, 0]])
    targets = torch.tensor([[4, 5, 2], [6, 2, 0]])
    return images, tokens, targets


def test_a2_forward_backward_attention_and_decoders():
    model = A2CNNGridAttentionGRU(vocab_size=12, pad_id=0, embedding_dim=32,
                                  hidden_dim=32, attention_dim=32, num_heads=4,
                                  dropout=0.0, pretrained=False)
    model.set_encoder_trainable_layers(())
    images, tokens, targets = _caption_batch()
    logits, attention = model(images, tokens, return_attention=True)
    assert logits.shape == (2, 3, 12)
    assert attention.shape == (2, 3, 4)
    assert torch.allclose(attention.sum(dim=-1), torch.ones(2, 3), atol=1e-6)
    F.cross_entropy(logits.reshape(-1, 12), targets.reshape(-1), ignore_index=0).backward()
    assert model.classifier.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    model.eval()
    greedy, maps = model.generate_greedy(images, 1, 2, max_length=4, return_attention=True)
    assert len(greedy) == 2 and maps.shape == (2, maps.shape[1], 2, 2)
    assert model.generate_beam(images[:1], 1, 2, beam_size=1, max_length=4) == greedy[0]
    sample = model.generate_sample(images, 1, 2, max_length=3)
    assert sample["sequence_log_probs"].requires_grad
    sample["sequence_log_probs"].sum().backward()
    model.zero_grad(set_to_none=True)
    model.set_encoder_trainable_layers(("layer4",))
    model.train()
    unfrozen_logits = model(images, tokens)
    F.cross_entropy(unfrozen_logits.reshape(-1, 12), targets.reshape(-1), ignore_index=0).backward()
    assert model.encoder.backbone.layer4[0].conv1.weight.grad is not None
    assert not model.encoder.backbone.layer3[0].conv1.weight.requires_grad


def test_a3_causal_mask_forward_backward_and_decoders():
    model = A3ViTTransformer(vocab_size=12, pad_id=0, d_model=32, num_heads=4,
                             decoder_layers=2, feedforward_dim=64, max_length=8,
                             dropout=0.0, pretrained=False, backbone_name="vit_b_16")
    model.set_encoder_trainable_layers(())
    images, tokens, targets = _caption_batch()
    model.eval()
    memory, _ = model.encode(images[:1])
    first = torch.tensor([[1, 4, 5]])
    changed_future = torch.tensor([[1, 9, 8]])
    logits_first = model.decode_prefix(memory, first)
    logits_changed = model.decode_prefix(memory, changed_future)
    assert torch.allclose(logits_first[:, 0], logits_changed[:, 0], atol=1e-6)
    logits = model(images, tokens)
    assert logits.shape == (2, 3, 12)
    F.cross_entropy(logits.reshape(-1, 12), targets.reshape(-1), ignore_index=0).backward()
    assert model.classifier.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    model.eval()
    greedy = model.generate_greedy(images, 1, 2, max_length=4)
    assert len(greedy) == 2
    assert model.generate_beam(images[:1], 1, 2, beam_size=1, max_length=4) == greedy[0]
    sample = model.generate_sample(images, 1, 2, max_length=3)
    assert sample["sequence_log_probs"].requires_grad
    sample["sequence_log_probs"].sum().backward()
    model.zero_grad(set_to_none=True)
    model.set_encoder_trainable_layers(("layers.11",))
    model.train()
    unfrozen_logits = model(images, tokens)
    F.cross_entropy(unfrozen_logits.reshape(-1, 12), targets.reshape(-1), ignore_index=0).backward()
    assert model.encoder.backbone.encoder.layers[11].ln_1.weight.grad is not None
    assert not model.encoder.backbone.encoder.layers[10].ln_1.weight.requires_grad


def test_configurable_pretrained_encoder_names_without_weights():
    from foodlens.models.a2_cnn_attention_gru import ResNetGridEncoder
    from foodlens.models.a3_vit_transformer import ViTPatchEncoder

    assert ResNetGridEncoder(pretrained=False, backbone_name="resnet101").output_dim == 2048
    assert ViTPatchEncoder(pretrained=False, backbone_name="vit_b_32").output_dim == 768
    assert ViTPatchEncoder(pretrained=False, backbone_name="vit_l_16").output_dim == 1024


def test_a2_a3_gpu_profiles_load_and_share_data_manifests():
    from pathlib import Path
    from foodlens.training.train_a1 import load_config

    project = Path(__file__).resolve().parents[1]
    for name in ("a2_food500_8gb", "a2_food500_24gb", "a2_food500_32gb",
                 "a2_food500_8gb_smoke", "a3_food500_8gb", "a3_food500_24gb",
                 "a3_food500_32gb", "a3_food500_8gb_smoke"):
        config = load_config(project / "configs" / f"{name}.yaml")
        assert config["paths"]["processed_dir"] == (project / "data/processed/food500_cap").resolve()
        assert config["paths"]["images_dir"] == (project / "data/external/food500_cap/images").resolve()
        assert config["data"]["image_size"] % 16 == 0
        assert config["training"]["batch_size"] >= 1
