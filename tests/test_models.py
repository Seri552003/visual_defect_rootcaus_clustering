"""Tests for the backbone, PatchCore / PaDiM internals and the data pipeline."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.dataset import MVTecDataset, denormalize, load_mask
from src.models.anomaly_detector import (
    EMBEDDING_MODES,
    PaDiM,
    PatchCore,
    gaussian_blur,
    greedy_coreset,
    nearest_neighbors,
    pooled_embeddings,
)
from src.models.backbone import FeatureExtractor
from src.utils.config import category_config, deep_merge

torch.manual_seed(0)
SMALL = dict(backbone="resnet18", pretrained=False, device="cpu", blur_sigma=1.0)


def test_feature_extractor_shapes_and_frozen():
    fx = FeatureExtractor("resnet18", ("layer2", "layer3"), pretrained=False)
    out = fx(torch.randn(2, 3, 64, 64))
    assert out["layer2"].shape == (2, 128, 8, 8)
    assert out["layer3"].shape == (2, 256, 4, 4)
    assert "layer4" not in fx.stages  # not computed past the deepest requested stage
    assert all(not p.requires_grad for p in fx.parameters())
    fx.train()
    assert not fx.training  # BatchNorm stays in eval mode
    with pytest.raises(ValueError):
        FeatureExtractor("vgg", pretrained=False)


def test_greedy_coreset_covers_outliers():
    x = torch.cat([torch.randn(500, 8) * 0.1, torch.tensor([[50.0] * 8])])
    idx = greedy_coreset(x, ratio=0.02, projection_dim=0, seed=0)
    assert len(idx) == 10 and len(set(idx.tolist())) == 10
    assert 500 in idx.tolist()  # k-center always picks the far-away point
    assert len(greedy_coreset(x, ratio=1.0)) == len(x)


def test_nearest_neighbors_matches_bruteforce():
    q, bank = torch.randn(37, 5), torch.randn(301, 5)
    d, i = nearest_neighbors(q, bank, k=3, chunk=64)
    ref = torch.cdist(q, bank).topk(3, largest=False)
    assert torch.allclose(d, ref.values, atol=1e-5)
    assert torch.equal(i, ref.indices)


def test_gaussian_blur_preserves_constant_and_mass():
    const = torch.ones(1, 1, 16, 16)
    assert torch.allclose(gaussian_blur(const, 2.0), const, atol=1e-5)
    spike = torch.zeros(1, 1, 33, 33)
    spike[..., 16, 16] = 1
    out = gaussian_blur(spike, 2.0)
    assert out.sum().item() == pytest.approx(1.0, abs=1e-4)
    assert out.argmax().item() == 16 * 33 + 16


def test_pooled_embeddings_modes():
    patches = torch.zeros(1, 4, 2)
    patches[0, 3] = torch.tensor([1.0, 1.0])  # the anomalous patch
    scores = torch.tensor([[0.0, 0.0, 0.0, 5.0]])
    emb = pooled_embeddings(patches, scores, torch.zeros_like(patches), topk=1)
    assert set(emb) == set(EMBEDDING_MODES)
    assert torch.allclose(emb["topk_patches"], torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(emb["anomaly_weighted"], torch.tensor([[1.0, 1.0]]))
    assert torch.allclose(emb["global"], torch.tensor([[0.25, 0.25]]))
    assert torch.allclose(emb["residual_topk"], torch.tensor([[1.0, 1.0]]))


def _loader(images):
    n = len(images)
    batch = {
        "image": images,
        "mask": torch.zeros(n, 1, *images.shape[-2:]),
        "label": torch.zeros(n, dtype=torch.long),
        "defect_type": ["good"] * n,
        "image_path": [f"{i}.png" for i in range(n)],
    }
    return [batch]


@pytest.mark.parametrize(
    "cls,kw", [(PatchCore, {"coreset_ratio": 0.5}), (PaDiM, {"reduced_dim": 32})]
)
def test_detector_scores_anomaly_higher(cls, kw):
    g = torch.Generator().manual_seed(0)
    normal = torch.randn(1, 3, 64, 64, generator=g) * 0.1
    train = normal.repeat(6, 1, 1, 1) + torch.randn(6, 3, 64, 64, generator=g) * 0.01
    test = normal.repeat(2, 1, 1, 1).clone()
    test[1, :, 20:36, 20:36] += 3.0  # inject a defect
    det = cls(**kw, **SMALL).fit(_loader(train), verbose=False)
    pred = det.predict(_loader(test), verbose=False)
    assert pred.image_scores[1] > pred.image_scores[0]
    assert pred.anomaly_maps.shape == (2, 64, 64)
    amap = pred.anomaly_maps[1].astype(np.float32)
    assert amap[20:36, 20:36].mean() > amap[:10, :10].mean()  # localised at the defect
    assert set(pred.embeddings) == set(EMBEDDING_MODES)


def test_patchcore_state_roundtrip():
    train = torch.randn(3, 3, 64, 64)
    torch.manual_seed(1)  # same random backbone weights for both instances
    det = PatchCore(coreset_ratio=0.3, **SMALL).fit(_loader(train), verbose=False)
    torch.manual_seed(1)
    other = PatchCore(**SMALL)
    other.load_state_dict(det.state_dict())
    a = det.predict(_loader(train[:1]), verbose=False).image_scores
    b = other.predict(_loader(train[:1]), verbose=False).image_scores
    assert np.allclose(a, b)


def test_dataset_items(fake_mvtec):
    ds = MVTecDataset(fake_mvtec, "screw", "test", resize=40, crop=32)
    item = ds[len(ds) - 1]
    assert item["image"].shape == (3, 32, 32)  # grayscale replicated to RGB
    assert item["mask"].shape == (1, 32, 32) and item["label"] == 1
    assert item["mask"].sum() > 0
    good = MVTecDataset(fake_mvtec, "screw", "train", resize=40, crop=32, subset=[0, 1])
    assert len(good) == 2 and good[0]["mask"].sum() == 0
    assert denormalize(item["image"]).shape == (32, 32, 3)
    assert load_mask(None, 40, 32).sum() == 0
    with pytest.raises(ValueError):
        MVTecDataset(fake_mvtec, "screw", "val")


def test_config_inheritance():
    cfg = category_config("bottle")
    assert cfg["category"] == "bottle"
    assert cfg["model"]["backbone"] == "wide_resnet50_2"
    assert cfg["transfer"]["held_out"] == "bottle"
    assert "bottle" not in cfg["transfer"]["sources"]
    cfg2 = category_config("screw", {"model": {"patchcore": {"coreset_ratio": 0.01}}})
    assert cfg2["model"]["patchcore"]["coreset_ratio"] == 0.01
    assert cfg2["model"]["patchcore"]["patch_size"] == 3  # untouched sibling key survives
    assert deep_merge({"a": {"b": 1}}, {"a": {"c": 2}}) == {"a": {"b": 1, "c": 2}}
