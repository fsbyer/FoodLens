"""Shared normalization and train/validation image transforms."""
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, profile: str = "shared"):
    if profile == "open_clip_vit_b16":
        return build_open_clip_transforms(image_size)
    if profile != "shared":
        raise ValueError(f"Unknown image transform profile: {profile}")
    train = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    evaluation = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train, evaluation


def build_open_clip_transforms(image_size: int):
    """Use the OpenCLIP ViT-B/16 OpenAI train/eval transforms and CLIP normalization."""
    import open_clip
    from open_clip.transform import PreprocessCfg, image_transform_v2

    model_cfg = open_clip.get_model_config("ViT-B-16-quickgelu")
    weight_cfg = open_clip.get_pretrained_cfg("ViT-B-16-quickgelu", "openai")
    configured_size = model_cfg["vision_cfg"]["image_size"]
    if int(image_size) != int(configured_size):
        raise ValueError(f"OpenCLIP ViT-B/16 official profile expects {configured_size}, got {image_size}")
    preprocess_cfg = PreprocessCfg(
        size=configured_size,
        mean=weight_cfg["mean"],
        std=weight_cfg["std"],
        interpolation=weight_cfg["interpolation"],
        resize_mode=weight_cfg["resize_mode"],
    )
    return (image_transform_v2(preprocess_cfg, is_train=True),
            image_transform_v2(preprocess_cfg, is_train=False))
