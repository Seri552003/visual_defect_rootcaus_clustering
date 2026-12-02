"""End-to-end smoke test: detection -> clustering -> transfer -> report on synthetic data.

Uses a randomly initialised ResNet-18 (no downloads) and 64px images, so the
numbers say nothing about real performance — the test checks that every stage
runs, writes its outputs, and produces sane values.
"""

from __future__ import annotations

import json

import pytest

from src import report
from src.clustering import run_clustering
from src.data import mvtec_index
from src.evaluation import run_baseline
from src.transfer import cross_category_transfer
from tests.conftest import make_structured_mvtec

CATS = ["cat_a", "cat_b", "cat_c"]


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory, monkeypatch_module):
    root = make_structured_mvtec(tmp_path_factory.mktemp("data") / "mvtec_ad", CATS)
    results = tmp_path_factory.mktemp("results")
    for c in CATS:  # register synthetic categories
        monkeypatch_module.setitem(mvtec_index.CATEGORY_TYPE, c, "texture")
    common = ["--categories", *CATS, "--results", str(results), "--data-root", str(root)]
    det = run_baseline.main(
        [*common, "--backbone", "resnet18", "--no-pretrained", "--image-size", "64",
         "--device", "cpu", "--quiet", "--coreset-ratio", "0.25"]
    )  # fmt: skip
    clu = run_clustering.main([*common])
    tr = cross_category_transfer.main(
        ["--held-out", "cat_c", "--sources", "cat_a", "cat_b", "--results", str(results),
         "--data-root", str(root)]
    )  # fmt: skip
    return results, det, clu, tr


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_detection_outputs(synthetic_run):
    results, det, _, _ = synthetic_run
    assert (results / "metrics" / "detection_patchcore.csv").exists()
    assert (results / "figures" / "pr_curves" / "pr_roc_patchcore.png").exists()
    assert det["mean_image_auroc"] > 0.7  # obvious synthetic defects
    op = det["overall_testpr_operating_point"]
    assert op["fpr"] <= 0.05 + 1e-9
    for c in CATS:
        assert (results / "cache" / "patchcore" / c / "test.npz").exists()


def test_clustering_outputs(synthetic_run):
    results, _, clu, _ = synthetic_run
    assert clu["mean_ari"] is not None and -1 <= clu["mean_ari"] <= 1
    assert 0 < clu["mean_purity"] <= 1
    assert (results / "cluster_reports" / "cat_a_contingency.csv").exists()
    assert (results / "metrics" / "clustering_ablation_patchcore.csv").exists()


def test_transfer_outputs(synthetic_run):
    results, _, _, tr = synthetic_run
    assert tr["held_out"] == "cat_c" and tr["sources"] == ["cat_a", "cat_b"]
    saved = json.loads(
        (results / "metrics" / "transfer_cat_c_patchcore.json").read_text(encoding="utf-8")
    )
    assert "ari_retention" in saved and saved["selected_on_sources"]["k_selection"] == "silhouette"


def test_report_and_readme_update(synthetic_run, tmp_path):
    results, _, _, _ = synthetic_run
    md = report.build_markdown(results)
    assert "Headline numbers" in md and "ARI retention" in md
    readme = tmp_path / "README.md"
    readme.write_text(
        f"intro\n{report.START}\nSTALE_PLACEHOLDER\n{report.END}\noutro\n", encoding="utf-8"
    )
    assert report.update_readme(readme, md)
    text = readme.read_text(encoding="utf-8")
    assert (
        "STALE_PLACEHOLDER" not in text and "Headline numbers" in text and text.endswith("outro\n")
    )
