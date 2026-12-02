"""Tests for the MVTec AD index, download/validation helpers and Week 1 EDA."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from src.data import download_mvtec as dl
from src.data import eda
from src.data.mvtec_index import (
    CATEGORIES,
    CATEGORY_TYPE,
    INDEX_COLUMNS,
    REFERENCE_COUNTS,
    build_category_index,
    build_index,
    count_table,
    defect_types,
    missing_masks,
    validate_against_reference,
)
from tests.conftest import IMG_SIZE, SYNTHETIC_SPEC

FAKE_CATS = list(SYNTHETIC_SPEC)


def _expected_total(cat: str) -> int:
    n_train, n_good, defects, _ = SYNTHETIC_SPEC[cat]
    return n_train + n_good + sum(defects.values())


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
def test_reference_tables_cover_project_categories():
    assert set(CATEGORIES) == set(REFERENCE_COUNTS) == set(CATEGORY_TYPE)
    for cat, groups in REFERENCE_COUNTS.items():
        assert "train/good" in groups and "test/good" in groups
        assert all(g.startswith(("train/", "test/")) for g in groups)


def test_build_index_shape_and_columns(fake_mvtec):
    index = build_index(fake_mvtec, FAKE_CATS)
    assert list(index.columns) == INDEX_COLUMNS
    assert len(index) == sum(_expected_total(c) for c in FAKE_CATS)


def test_labels_and_masks(fake_mvtec):
    index = build_index(fake_mvtec, FAKE_CATS)
    train = index[index["split"] == "train"]
    assert (train["label"] == 0).all() and (train["defect_type"] == "good").all()

    defects = index[index["label"] == 1]
    assert (defects["split"] == "test").all()
    assert defects["mask_path"].notna().all()
    for img, mask in zip(defects["image_path"], defects["mask_path"]):
        assert Path(mask).stem == Path(img).stem + "_mask"
    assert index[index["label"] == 0]["mask_path"].isna().all()
    assert missing_masks(index).empty


def test_defect_types_and_counts(fake_mvtec):
    index = build_index(fake_mvtec, FAKE_CATS)
    assert defect_types(index, "screw") == ["scratch_head", "thread_top"]
    counts = count_table(index)
    row = counts[(counts.category == "screw") & (counts.defect_type == "thread_top")]
    assert int(row["n_images"].iloc[0]) == 3


def test_missing_category_raises(fake_mvtec):
    with pytest.raises(FileNotFoundError):
        build_category_index(fake_mvtec, "bottle")


def test_defect_folder_in_train_split_is_rejected(fake_mvtec):
    (fake_mvtec / "tile" / "train" / "crack").mkdir()
    with pytest.raises(ValueError, match="train split"):
        build_category_index(fake_mvtec, "tile")


def test_missing_mask_detected(fake_mvtec):
    (fake_mvtec / "tile" / "ground_truth" / "oil" / "000_mask.png").unlink()
    index = build_index(fake_mvtec, ["tile"])
    assert len(missing_masks(index)) == 1


def test_validate_against_reference():
    index = pd.DataFrame(
        [
            {"category": "x", "split": "train", "defect_type": "good"},
            {"category": "x", "split": "train", "defect_type": "good"},
            {"category": "x", "split": "test", "defect_type": "cut"},
            {"category": "x", "split": "test", "defect_type": "extra"},
        ]
    )
    reference = {"x": {"train/good": 2, "test/cut": 2, "test/good": 1}}
    mm = {(m.group, m.expected, m.found) for m in validate_against_reference(index, reference)}
    assert mm == {("test/cut", 2, 1), ("test/good", 1, 0), ("test/extra", 0, 1)}

    ok_ref = {"x": {"train/good": 2, "test/cut": 1, "test/extra": 1}}
    assert validate_against_reference(index, ok_ref) == []


# --------------------------------------------------------------------------- #
# Download / extraction helpers
# --------------------------------------------------------------------------- #
def _tar_dir(src: Path, archive: Path, arc_prefix: str = "") -> Path:
    with tarfile.open(archive, "w:gz") as tar:
        for cat_dir in sorted(src.iterdir()):
            tar.add(cat_dir, arcname=f"{arc_prefix}{cat_dir.name}")
    return archive


def test_archive_extract_and_validate(fake_mvtec, tmp_path, capsys):
    archive = _tar_dir(fake_mvtec, tmp_path / "full.tar.gz", arc_prefix="nested/")
    dest = tmp_path / "out" / "mvtec_ad"
    dl.main(["--archive", str(archive), "--categories", *FAKE_CATS, "--dest", str(dest)])
    for cat in FAKE_CATS:
        assert (dest / cat / "train" / "good").is_dir()
    assert not (dest.parent / "_extract_tmp").exists()
    out = capsys.readouterr().out
    assert "[OK] screw" in out and "[OK] tile" in out
    # synthetic counts differ from the real release -> reported as warnings only
    assert "(warning)" in out


def test_strict_validation_fails_on_count_mismatch(fake_mvtec):
    with pytest.raises(SystemExit):
        dl.main(["--validate-only", "--dest", str(fake_mvtec), "--categories", "screw", "--strict"])


def test_validate_only_reports_missing_category(fake_mvtec):
    with pytest.raises(SystemExit):
        dl.main(["--validate-only", "--dest", str(fake_mvtec), "--categories", "bottle"])


def test_safe_extract_rejects_path_traversal(tmp_path):
    archive = tmp_path / "evil.tar"
    with tarfile.open(archive, "w") as tar:
        data = b"x"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="outside"):
        dl.safe_extract(archive, tmp_path / "extract")
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_rejects_symlinks(tmp_path):
    archive = tmp_path / "link.tar"
    with tarfile.open(archive, "w") as tar:
        info = tarfile.TarInfo("screw/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(ValueError, match="link"):
        dl.safe_extract(archive, tmp_path / "extract")


# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
def test_category_summary(fake_mvtec):
    summary = eda.category_summary(build_index(fake_mvtec, FAKE_CATS)).set_index("category")
    s = summary.loc["screw"]
    assert (s.n_train_good, s.n_test_good, s.n_test_defect, s.n_defect_subtypes) == (4, 2, 5, 2)
    assert s.subtype_imbalance == 1.5
    assert summary.loc["tile", "category_type"] == "texture"


def test_image_properties_and_channel_stats(fake_mvtec):
    index = build_index(fake_mvtec, FAKE_CATS)
    props = eda.image_properties(index)
    assert set(props["width"]) == {IMG_SIZE}
    assert set(props.loc[props.category == "screw", "mode"]) == {"L"}
    chans = eda.channel_statistics(index, max_images=2, resize=None).set_index("category")
    # grayscale replicated to RGB -> identical channel stats
    assert chans.loc["screw", "mean_r"] == chans.loc["screw", "mean_g"]
    assert 0.3 < chans.loc["tile", "mean_r"] < 0.7  # uniform random pixels


def test_mask_statistics(fake_mvtec):
    masks = eda.mask_statistics(build_index(fake_mvtec, FAKE_CATS), cc_resize=IMG_SIZE)
    assert len(masks) == 8
    one_blob = masks[masks["n_components"] == 1]["area_fraction"]
    assert pytest.approx(one_blob.iloc[0]) == 32 / IMG_SIZE**2
    assert set(masks["n_components"]) == {1, 2}


def test_run_eda_writes_outputs(fake_mvtec, tmp_path):
    out = tmp_path / "results"
    result = eda.run_eda(fake_mvtec, out, FAKE_CATS, max_images=2, make_figures=True)
    assert result["n_images"] == sum(_expected_total(c) for c in FAKE_CATS)
    assert result["n_defects_missing_mask"] == 0
    assert (
        json.loads((out / "metrics" / "eda_summary.json").read_text(encoding="utf-8"))["categories"]
        == FAKE_CATS
    )
    for name in ("split_counts", "defect_subtypes", "defect_area", "samples_screw", "samples_tile"):
        assert (out / "figures" / "eda" / f"{name}.png").stat().st_size > 0
