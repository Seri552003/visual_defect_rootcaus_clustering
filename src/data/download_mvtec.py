"""
download_mvtec.py

Helper for fetching and laying out MVTec AD categories locally.

MVTec AD requires free registration and license acceptance before download
(https://www.mvtec.com/company/research/datasets/mvtec-ad), so this script
does NOT scrape or bypass that — it expects either:

  (a) a direct download URL you obtained after logging in, or
  (b) a path to an archive you already downloaded manually,

and handles extraction + folder validation from there, for one or more
categories.

Usage:
    # From an already-downloaded local archive covering all categories:
    python download_mvtec.py --archive /path/to/mvtec_anomaly_detection.tar.xz \
        --categories screw metal_nut bottle carpet tile --dest data/mvtec_ad

    # From a direct URL (obtained after logging into your MVTec account):
    python download_mvtec.py --url "https://.../mvtec_anomaly_detection.tar.xz" \
        --categories screw metal_nut bottle carpet tile --dest data/mvtec_ad
"""

import argparse
import shutil
import sys
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

EXPECTED_SUBDIRS = ("train", "test", "ground_truth")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and lay out MVTec AD categories.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", type=str, help="Direct download URL for the MVTec AD archive.")
    source.add_argument("--archive", type=Path, help="Path to an already-downloaded archive.")
    parser.add_argument(
        "--categories",
        nargs="+",
        required=True,
        help="Category names to keep, e.g. screw metal_nut bottle carpet tile",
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
        help="Keep the downloaded/extracted archive after processing (default: delete).",
    )
    return parser.parse_args()


def download(url: str, dest_path: Path) -> Path:
    print(f"Downloading MVTec AD archive from {url} ...")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, dest_path)
    print(f"Saved to {dest_path}")
    return dest_path


def extract(archive_path: Path, extract_to: Path) -> Path:
    print(f"Extracting {archive_path} -> {extract_to} ...")
    extract_to.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path) as tar:
        tar.extractall(path=extract_to)
    return extract_to


def validate_category(category_dir: Path) -> bool:
    if not category_dir.is_dir():
        print(f"  [MISSING] {category_dir}")
        return False
    missing = [s for s in EXPECTED_SUBDIRS if not (category_dir / s).is_dir()]
    if missing:
        print(f"  [INCOMPLETE] {category_dir} missing subdirs: {missing}")
        return False
    n_train_good = len(list((category_dir / "train" / "good").glob("*.png")))
    n_test = sum(1 for _ in (category_dir / "test").rglob("*.png"))
    print(f"  [OK] {category_dir.name}: {n_train_good} train/good images, {n_test} test images")
    return True


def main() -> None:
    args = parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)

    if args.url:
        archive_path = download(args.url, Path("data/_downloads/mvtec_ad.tar.xz"))
    else:
        archive_path = args.archive
        if not archive_path.exists():
            sys.exit(f"Archive not found: {archive_path}")

    extract_root = Path("data/_extract_tmp")
    extract(archive_path, extract_root)

    print("Selecting requested categories:")
    all_ok = True
    for category in args.categories:
        src = extract_root / category
        dst = args.dest / category
        if not src.exists():
            print(f"  [MISSING IN ARCHIVE] {category}")
            all_ok = False
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        all_ok &= validate_category(dst)

    if not args.keep_archive:
        shutil.rmtree(extract_root, ignore_errors=True)
        if args.url:
            archive_path.unlink(missing_ok=True)

    if not all_ok:
        sys.exit("\nOne or more categories failed validation — see log above.")

    print(f"\nDone. Dataset ready at: {args.dest.resolve()}")


if __name__ == "__main__":
    main()
