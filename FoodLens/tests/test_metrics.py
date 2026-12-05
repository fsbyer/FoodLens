import math

from foodlens.evaluation.caption_metrics import compute_caption_metrics


def test_coco_caption_metrics_on_identical_known_sample():
    refs = {"image-1": ["A plate of green salad.", "Green salad on a plate."]}
    pred = {"image-1": "A plate of green salad."}
    scores = compute_caption_metrics(refs, pred)
    assert set(scores) == {"BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr-D"}
    assert all(math.isfinite(value) for value in scores.values())
    assert all(scores[f"BLEU-{n}"] > 0.99 for n in range(1, 5))
    assert scores["METEOR"] > 0.9 and scores["ROUGE-L"] > 0.9
