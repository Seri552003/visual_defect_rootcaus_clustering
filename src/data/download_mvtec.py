"""
download_mvtec.py

Helper for fetching, laying out and validating MVTec AD categories locally.

MVTec AD requires free registration and license acceptance before download
(https://www.mvtec.com/company/research/datasets/mvtec-ad), so this script
does NOT scrape or bypass that. It expects one of:

  (a) a direct download URL you obtained after logging in,
  (b) one or more archives you already downloaded manually (either the full
      `mvtec_anomaly_detection.tar.xz` or per-category archives such as
      `screw.tar.xz`), or
  (c) `--validate-only`, to check an existing `data/mvtec_ad/` folder,

and handles extraction + validation from there.

Validation checks, per category:
  * `train/`, `test/` and `ground_truth/` exist,
  * the train split contains only `good/` images,
  * every defective test image has a ground-truth mask,
  * per-folder image counts match the official release.

Usage:
    python -m src.data.download_mvtec --archive /path/to/mvtec_anomaly_detection.tar.xz \
        --categories screw metal_nut bottle carpet tile --dest data/mvtec_ad

    python -m src.data.download_mvtec --archive screw.tar.xz tile.tar.xz \
        --categories screw tile

    python -m src.data.download_mvtec --url "https://.../mvtec_anomaly_detection.tar.xz" \
        --categories screw metal_nut bottle carpet tile

    python -m src.data.download_mvtec --validate-only --dest data/mvtec_ad
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

if __package__ in (None, ""):  # allow `python src/data/download_mvtec.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.mvtec_index import (  # noqa: E402
    CATEGORIES,
    build_category_index,
    missing_masks,
    validate_against_reference,
)

EXPECTED_SUBDIRS = ("train", "test", "ground_truth")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch, lay out and validate MVTec AD.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", type=str, help="Direct download URL for the MVTec AD archive.")
    source.add_argument(
        "--archive",
        type=Path,
        nargs="+",
        help="One or more already-downloaded archives (full release or per-category).",
    )
    source.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip download/extraction and only validate the existing --dest folder.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(CATEGORIES),
        help="Category names to keep/validate (default: the five project categories).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/mvtec_ad"),
        help="Destination directory for the extracted, per-category dataset.",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep a URL-downloaded archive after processing (default: delete).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat image-count mismatches vs. the official release as errors.",
    )
    return parser.parse_args(argv)


def download(url: str, dest_path: Path) -> Path:
    print(f"Downloading MVTec AD archive from {url} ...")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, dest_path)
    print(f"Saved to {dest_path}")
    return dest_path


def _is_within(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def safe_extract(archive_path: Path, extract_to: Path) -> Path:
    """Extract a tar archive, refusing members that escape `extract_to` or are links."""
    print(f"Extracting {archive_path} -> {extract_to} ...")
    extract_to.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path) as tar:
        members = tar.getmembers()
        for m in members:
            if m.issym() or m.islnk() or m.isdev():
                raise ValueError(f"Refusing to extract link/device member: {m.name}")
            if not _is_within(extract_to, extract_to / m.name):
                raise ValueError(f"Refusing to extract member outside target dir: {m.name}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(path=extract_to, members=members, filter="data")
        else:  # pragma: no cover - Python < 3.10.12
            tar.extractall(path=extract_to, members=members)
    return extract_to


def find_category_dir(extract_root: Path, category: str) -> Path | None:
    """Locate `<category>/` anywhere in the extracted tree (archives differ in nesting)."""
    for candidate in sorted(extract_root.rglob(category)):
        if candidate.is_dir() and (candidate / "train").is_dir():
            return candidate
    return None


def validate_category(category_dir: Path, strict: bool = False) -> bool:
    """Print a validation report for one category and return whether it passed."""
    if not category_dir.is_dir():
        print(f"  [MISSING] {category_dir}")
        return False
    missing = [s for s in EXPECTED_SUBDIRS if not (category_dir / s).is_dir()]
    if missing:
        print(f"  [INCOMPLETE] {category_dir} missing subdirs: {missing}")
        return False

    try:
        index = build_category_index(category_dir.parent, category_dir.name)
    except ValueError as err:
        print(f"  [INVALID] {category_dir.name}: {err}")
        return False

    ok = True
    no_mask = missing_masks(index)
    if len(no_mask):
        print(f"  [MASKS] {category_dir.name}: {len(no_mask)} defective images lack a mask")
        ok = False

    mismatches = validate_against_reference(index)
    for mm in mismatches:
        print(
            f"  [COUNT] {mm.category}/{mm.group}: expected {mm.expected}, found {mm.found}"
            + ("" if strict else " (warning)")
        )
    if strict and mismatches:
        ok = False

    n_train = int((index["split"] == "train").sum())
    n_test = int((index["split"] == "test").sum())
    n_types = index.loc[index["label"] == 1, "defect_type"].nunique()
    status = "OK" if ok else "FAIL"
    print(
        f"  [{status}] {category_dir.name}: {n_train} train/good, {n_test} test, "
        f"{n_types} defect subtypes"
    )
    return ok


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.dest.mkdir(parents=True, exist_ok=True)

    if not args.validate_only:
        if args.url:
            archives = [download(args.url, Path("data/_downloads/mvtec_ad.tar.xz"))]
        else:
            archives = list(args.archive)
            for a in archives:
                if not a.exists():
                    sys.exit(f"Archive not found: {a}")

        extract_root = args.dest.parent / "_extract_tmp"
        try:
            for a in archives:
                safe_extract(a, extract_root)

            print("Selecting requested categories:")
            for category in args.categories:
                src = find_category_dir(extract_root, category)
                if src is None:
                    print(f"  [MISSING IN ARCHIVE] {category}")
                    continue
                dst = args.dest / category
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(src), str(dst))
        finally:
            shutil.rmtree(extract_root, ignore_errors=True)
            if args.url and not args.keep_archive:
                archives[0].unlink(missing_ok=True)

    print(f"Validating {args.dest}:")
    all_ok = True
    for category in args.categories:
        all_ok &= validate_category(args.dest / category, strict=args.strict)

    if not all_ok:
        sys.exit("\nOne or more categories failed validation — see log above.")
    print(f"\nDone. Dataset ready at: {args.dest.resolve()}")


if __name__ == "__main__":
    main()
