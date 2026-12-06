"""Tests for embedding selection, clustering and cluster validation."""

from __future__ import annotations

import numpy as np
import pytest

from src.clustering.cluster import hdbscan, kmeans, run_clustering, select_k_silhouette
from src.clustering.embed_extraction import EmbeddingProjector, get_embeddings, select_defects
from src.clustering.validate_clusters import contingency, matched_accuracy, purity, validate
from src.models.anomaly_detector import Prediction


def blobs(k=3, n=20, d=16, sep=8.0, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, sep, (k, d))
    x = np.concatenate([c + rng.normal(0, 1, (n, d)) for c in centers])
    y = np.repeat([f"type_{i}" for i in range(k)], n)
    return x, y


def test_validate_perfect_permuted_partition():
    true = np.array(["a", "a", "b", "b", "c", "c"])
    pred = np.array([2, 2, 0, 0, 1, 1])
    m = validate(true, pred)
    assert m["ari"] == pytest.approx(1.0) and m["purity"] == 1.0
    assert m["matched_accuracy"] == 1.0 and m["nmi"] == pytest.approx(1.0)


def test_purity_rewards_oversegmentation_but_ari_does_not():
    true = np.array(["a"] * 4 + ["b"] * 4)
    singletons = np.arange(8)
    assert purity(true, singletons) == 1.0
    assert validate(true, singletons)["ari"] < 0.1


def test_matched_accuracy_and_contingency():
    true = np.array(["a", "a", "a", "b", "b", "b"])
    pred = np.array([0, 0, 1, 1, 1, 1])
    table = contingency(true, pred)
    assert table.loc["a", 0] == 2 and table.loc["b", 1] == 3
    assert matched_accuracy(true, pred) == pytest.approx(5 / 6)
    assert purity(true, pred) == pytest.approx(5 / 6)


def test_noise_counts_as_cluster():
    true = np.array(["a", "a", "b", "b"])
    m = validate(true, np.array([0, -1, 1, -1]))
    assert m["noise_fraction"] == 0.5 and m["n_clusters"] == 2


def test_kmeans_recovers_blobs():
    x, y = blobs()
    res = kmeans(x, 3)
    assert validate(y, res.labels)["ari"] == pytest.approx(1.0)


def test_silhouette_finds_k():
    x, y = blobs(k=4)
    k, scores = select_k_silhouette(x, (2, 7))
    assert k == 4 and set(scores) == set(range(2, 8))
    res = run_clustering(x, "kmeans", k_selection="silhouette", k_range=(2, 7))
    assert res.n_clusters == 4 and res.params["k_selection"] == "silhouette"


def test_hdbscan_on_blobs():
    x, y = blobs(k=3, n=25)
    res = hdbscan(x, min_cluster_size=5)
    assert res.n_clusters == 3
    assert validate(y, res.labels)["ari"] > 0.9


def test_run_clustering_tiny_input():
    res = run_clustering(np.zeros((1, 4)), "kmeans", k=2)
    assert len(res.labels) == 1


def test_projector_fit_transform_and_transfer():
    x, _ = blobs(d=64)
    proj = EmbeddingProjector(pca_dim=8).fit(x)
    z = proj.transform(x)
    assert z.shape == (len(x), 8)
    assert np.allclose(z.mean(0), 0, atol=1e-8)
    other = proj.transform(blobs(d=64, seed=1)[0])  # apply a frozen projection elsewhere
    assert other.shape[1] == 8
    with pytest.raises(RuntimeError):
        EmbeddingProjector().transform(x)


def _pred():
    n = 6
    return Prediction(
        image_scores=np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.95], np.float32),
        anomaly_maps=np.zeros((n, 4, 4), np.float16),
        masks=np.zeros((n, 4, 4), bool),
        labels=np.array([0, 0, 1, 1, 1, 1]),
        defect_types=np.array(["good", "good", "a", "a", "b", "b"]),
        image_paths=np.array([f"{i}.png" for i in range(n)]),
        embeddings={"global": np.arange(n * 3, dtype=np.float32).reshape(n, 3)},
    )


def test_select_defects_only_true_positives():
    pred = _pred()
    assert select_defects(pred, threshold=0.5).tolist() == [2, 4, 5]
    assert select_defects(pred, threshold=0.5, only_true_positives=False).tolist() == [2, 3, 4, 5]
    assert select_defects(pred, threshold=None).tolist() == [2, 3, 4, 5]
    assert get_embeddings(pred, "global", np.array([2])).tolist() == [[6, 7, 8]]
    with pytest.raises(ValueError):
        get_embeddings(pred, "nope")


def test_prediction_roundtrip(tmp_path):
    pred = _pred()
    pred.save(tmp_path / "p.npz")
    back = Prediction.load(tmp_path / "p.npz")
    assert np.array_equal(back.defect_types, pred.defect_types)
    assert np.array_equal(back.embeddings["global"], pred.embeddings["global"])
    sub = back.subset(np.array([0, 2]))
    assert sub.labels.tolist() == [0, 1]


def test_save_is_atomic_and_overwrites(tmp_path):
    pred = _pred()
    pred.save(tmp_path / "p.npz")
    pred.save(tmp_path / "p.npz")  # overwrite in place
    assert [p.name for p in tmp_path.iterdir()] == ["p.npz"]  # no leftover temp file


def test_corrupt_cache_is_recomputed(tmp_path, monkeypatch):
    from src import pipeline

    cfg = {"category": "x", "paths": {"cache": str(tmp_path)}, "model": {"method": "patchcore"}}
    out = pipeline.cache_dir(cfg)
    out.mkdir(parents=True)
    (out / "test.npz").write_bytes(b"truncated")
    (out / "calib.npz").write_bytes(b"truncated")
    monkeypatch.setattr(pipeline, "build_category_index", lambda *a: (_ for _ in ()).throw(
        RuntimeError("recompute reached")))  # fmt: skip
    cfg["data"] = {"root": "unused"}
    with pytest.raises(RuntimeError, match="recompute reached"):
        pipeline.run_detection(cfg, verbose=False)
