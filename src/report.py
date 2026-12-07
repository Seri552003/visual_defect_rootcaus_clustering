"""
report.py

Builds `results/RESULTS.md` from the metric files written by the three
experiment entry points, and (with --update-readme) replaces the block between
`<!-- RESULTS:START -->` and `<!-- RESULTS:END -->` in README.md with the same
content. Every number in the README therefore traces back to a file under
`results/metrics/`; nothing is typed in by hand.

Usage:
    python -m src.report --update-readme
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _f(x, digits: int = 3, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x * 100:.1f}%" if pct else f"{x:.{digits}f}"


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def label_free_setting(clu_sum: dict) -> dict | None:
    """Ablation row for the primary embedding with KMeans and silhouette (label-free) k."""
    emb = clu_sum.get("primary_setting", {}).get("embedding")
    for a in clu_sum.get("ablation_mean_over_categories", []):
        if (a["embedding"], a["cluster_method"], a["k_selection"]) == (
            emb,
            "kmeans",
            "silhouette",
        ):
            return a
    return None


def build_markdown(results: Path, method: str = "patchcore") -> str:
    m = results / "metrics"
    det = m / f"detection_{method}.csv"
    det_sum = _read_json(m / f"detection_{method}_summary.json")
    clu = m / f"clustering_primary_{method}.csv"
    clu_sum = _read_json(m / f"clustering_summary_{method}.json")
    transfers = sorted(m.glob(f"transfer_*_{method}.json"))
    padim_sum = _read_json(m / "detection_padim_summary.json")

    out: list[str] = []
    if det_sum is None:
        return "_No results yet — run `bash scripts/run_all.sh` (see Usage)._\n"

    # ---- Headline -------------------------------------------------------------
    ot = det_sum["overall_testpr_operating_point"]
    oc = det_sum["overall_calibrated_operating_point"]
    out += ["### Headline numbers", "", "| Claim | Value | Source file |", "|---|:---:|---|"]
    out.append(
        f"| Mean image AUROC, {len(det_sum['categories'])} categories ({method}) | "
        f"**{_f(det_sum['mean_image_auroc'], pct=True)}** | `detection_{method}_summary.json` |"
    )
    out.append(
        f"| Published PatchCore mean image AUROC, same categories | "
        f"{_f(det_sum['mean_published_image_auroc'], pct=True)} | `src/evaluation/sota.py` |"
    )
    out.append(
        f"| Overall recall, threshold calibrated on defect-free images only (deployable) | "
        f"**{_f(oc['recall'], pct=True)}** at **{_f(oc['fpr'], pct=True)}** FPR | "
        f"`detection_{method}_summary.json` |"
    )
    out.append(
        f"| Overall recall at ≤{det_sum['fpr_budget']:.0%} FPR, threshold picked on the "
        f"labelled test curve (benchmark view, optimistic) | "
        f"{_f(ot['recall'], pct=True)} at {_f(ot['fpr'], pct=True)} FPR | "
        f"`detection_{method}_summary.json` |"
    )
    n_embeddings = None
    if clu_sum and clu_sum.get("mean_ari") is not None:
        ps = clu_sum["primary_setting"]
        abl = clu_sum.get("ablation_mean_over_categories", [])
        n_embeddings = len({a["embedding"] for a in abl}) or None
        free = label_free_setting(clu_sum)
        src = f"`clustering_summary_{method}.json` |"
        if free and ps["k_selection"] == "oracle":
            out.append(
                f"| Clustering mean ARI vs. true defect types, k chosen without labels "
                f"(silhouette) | **{_f(free['ari'])}** | {src}"
            )
            out.append(
                f"| Clustering mean ARI with the true number of types given (upper bound) | "
                f"{_f(clu_sum['mean_ari'])} | {src}"
            )
            out.append(
                f"| Clustering mean purity, label-free k / true k | "
                f"**{_f(free['purity'], pct=True)}** / {_f(clu_sum['mean_purity'], pct=True)} | "
                f"{src}"
            )
        else:
            out.append(
                f"| Clustering mean ARI ({ps['embedding']}, KMeans {ps['k_selection']} k) | "
                f"**{_f(clu_sum['mean_ari'])}** | {src}"
            )
            out.append(
                f"| Clustering mean purity | **{_f(clu_sum['mean_purity'], pct=True)}** | {src}"
            )
    for tp in transfers:
        t = json.loads(tp.read_text(encoding="utf-8"))
        out.append(
            f"| Clustering ARI retention on unseen `{t['held_out']}` (one held-out category) | "
            f"**{_f(t['ari_retention'], pct=True)}** | `{tp.name}` |"
        )
    out += ["", "**Read these numbers with their caveats:**", ""]
    out.append(
        "- **Threshold.** The calibrated threshold is the deployable estimate: it catches more "
        "defects but flags far more good parts than the 5% budget. The test-PR pair uses test "
        "labels to place the threshold and is a benchmark number, not a deployment number."
    )
    if clu_sum and clu_sum.get("mean_ari") is not None:
        best_of = f"best of {n_embeddings}" if n_embeddings else "best"
        out.append(
            f"- **Selection bias.** The embedding (`{clu_sum['primary_setting']['embedding']}`) "
            f"is the {best_of} in an ablation scored against test labels, so in-distribution "
            "clustering scores are optimistic. The transfer experiment re-selects it using "
            "source-category labels only."
        )
        out.append(
            "- **Upper bound.** Giving KMeans the true number of defect types is an upper-bound "
            "setting; the label-free k row is what you get without that knowledge."
        )
    out.append(
        "- **Small samples.** MVTec AD has 15–25 test images per defect type, so differences "
        "of a few hundredths in ARI are noise."
    )
    if transfers:
        out.append(
            "- **One held-out category.** Transfer is shown on a single category: feasibility, "
            "not a general guarantee. Rotating the held-out category across all five is future "
            "work."
        )
    out.append(
        "- **Clean labels.** MVTec defect types are curated and clear-cut; real factory defect "
        "taxonomies are messier (mixed, overlapping, inconsistently labelled), which would "
        "likely lower clustering agreement."
    )
    out.append("")

    # ---- Layer 1 --------------------------------------------------------------
    df = pd.read_csv(det)
    out += [
        "### Layer 1 — Detection vs. published PatchCore",
        "",
        "| Category | Type | Image AUROC | Pixel AUROC | AUPRO | Published (img / pix) | Δ image |",
        "|---|---|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in df.itertuples():
        out.append(
            f"| {r.category} | {r.category_type} | {_f(r.image_auroc)} | "
            f"{_f(r.pixel_auroc)} | {_f(getattr(r, 'aupro', None))} | "
            f"{_f(r.published_image_auroc)} / {_f(r.published_pixel_auroc)} | "
            f"{r.image_auroc_gap_vs_published:+.3f} |"
        )
    out.append(
        f"| **mean** | | **{_f(df.image_auroc.mean())}** | **{_f(df.pixel_auroc.mean())}** | "
        f"{_f(df['aupro'].mean() if 'aupro' in df else None)} | "
        f"{_f(df.published_image_auroc.mean())} / {_f(df.published_pixel_auroc.mean())} | "
        f"{df.image_auroc_gap_vs_published.mean():+.3f} |"
    )
    if padim_sum:
        out.append(
            f"\nPaDiM comparison (same splits): mean image AUROC "
            f"{_f(padim_sum['mean_image_auroc'])}, mean pixel AUROC "
            f"{_f(padim_sum['mean_pixel_auroc'])}."
        )
    out += ["", f"_Reference: {det_sum['published_reference']}._", ""]

    # ---- Layer 3 --------------------------------------------------------------
    out += [
        f"### Layer 3 — Operating point at a {det_sum['fpr_budget']:.0%} false-positive budget",
        "",
        "| Category | Recall (calibrated) | FPR (calibrated) | Recall (test-PR) | "
        "Precision (test-PR) | FPR (test-PR) | AP |",
        "|---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for r in df.itertuples():
        out.append(
            f"| {r.category} | {_f(r.calib_recall, pct=True)} | {_f(r.calib_fpr, pct=True)} | "
            f"{_f(r.testpr_recall, pct=True)} | {_f(r.testpr_precision, pct=True)} | "
            f"{_f(r.testpr_fpr, pct=True)} | {_f(r.average_precision)} |"
        )
    out.append(
        f"| **overall (pooled)** | **{_f(oc['recall'], pct=True)}** | "
        f"**{_f(oc['fpr'], pct=True)}** | {_f(ot['recall'], pct=True)} | "
        f"{_f(ot['precision'], pct=True)} | {_f(ot['fpr'], pct=True)} | |"
    )
    out += [
        "",
        "Calibrated = threshold set from held-out defect-free training images only (what a "
        "deployment can do; the deployable estimate). Test-PR = threshold picked on the "
        "labelled test PR/ROC curve (benchmark view, optimistic because it uses test labels). "
        "PR curves: `results/figures/pr_curves/`.",
        "",
    ]

    # ---- Layer 2 --------------------------------------------------------------
    if clu.exists():
        c = pd.read_csv(clu)
        out += [
            "### Layer 2 — Root-cause clustering vs. ground-truth subtypes",
            "",
            "| Category | Caught defects | GT subtypes | Clusters | ARI | NMI | Purity "
            "| Matched acc. |",
            "|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
        for r in c.itertuples():
            out.append(
                f"| {r.category} | {r.n}/{r.n_defects_total} | {r.n_true_subtypes} | "
                f"{r.n_clusters} | {_f(r.ari)} | {_f(r.nmi)} | {_f(r.purity, pct=True)} | "
                f"{_f(r.matched_accuracy, pct=True)} |"
            )
        out.append(
            f"| **mean** | | | | **{_f(c.ari.mean())}** | {_f(c.nmi.mean())} | "
            f"**{_f(c.purity.mean(), pct=True)}** | {_f(c.matched_accuracy.mean(), pct=True)} |"
        )
        free = label_free_setting(clu_sum) if clu_sum else None
        if free and clu_sum["primary_setting"]["k_selection"] == "oracle":
            out += [
                "",
                "This table gives KMeans the true number of defect types (upper bound). Choosing "
                f"k by silhouette instead, without labels, gives mean ARI {_f(free['ari'])} and "
                f"purity {_f(free['purity'], pct=True)}.",
            ]
        if clu_sum:
            out += [
                "",
                "Ablation (mean over categories, top 5 settings):",
                "",
                "| Embedding | Method | k | ARI | NMI | Purity |",
                "|---|---|---|:---:|:---:|:---:|",
            ]
            for a in clu_sum["ablation_mean_over_categories"][:5]:
                out.append(
                    f"| {a['embedding']} | {a['cluster_method']} | {a['k_selection']} | "
                    f"{_f(a['ari'])} | {_f(a['nmi'])} | {_f(a['purity'], pct=True)} |"
                )
        out += [
            "",
            "Contingency tables: `results/cluster_reports/`; projections: "
            "`results/figures/clusters/`.",
            "",
        ]

    # ---- Transfer -------------------------------------------------------------
    for tp in transfers:
        t = json.loads(tp.read_text(encoding="utf-8"))
        s = t["selected_on_sources"]
        op = t["target_calibrated_operating_point"]
        out += [
            f"### Cross-category transfer — held-out `{t['held_out']}`",
            "",
            "| Metric | Value |",
            "|---|:---:|",
            f"| Setting selected on sources only | {s['embedding']}, PCA {s['pca_dim']}, "
            f"{s['k_selection']} k |",
            f"| Image AUROC on held-out category | {_f(t['target_image_auroc'])} |",
            f"| Recall / FPR at normal-calibrated threshold | {_f(op['recall'], pct=True)} / "
            f"{_f(op['fpr'], pct=True)} |",
            f"| Target ARI / purity (no labels used, no retraining) | {_f(t['target']['ari'])} / "
            f"{_f(t['target']['purity'], pct=True)} |",
            f"| Source mean ARI / purity (same frozen pipeline) | {_f(t['source_mean_ari'])} / "
            f"{_f(t['source_mean_purity'], pct=True)} |",
            f"| **ARI retention** (target / source) | **{_f(t['ari_retention'], pct=True)}** |",
            f"| Purity retention | {_f(t['purity_retention'], pct=True)} |",
            f"| Context: target ARI with oracle k | {_f(t['context']['target_oracle_k']['ari'])} |",
            "",
        ]
    return "\n".join(out) + "\n"


def update_readme(readme: Path, block: str) -> bool:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return False
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{block}{END}{tail}", encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> str:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--method", default="patchcore")
    p.add_argument("--update-readme", action="store_true")
    p.add_argument("--readme", type=Path, default=Path("README.md"))
    args = p.parse_args(argv)
    md = build_markdown(args.results, args.method)
    (args.results / "RESULTS.md").write_text("# Results\n\n" + md, encoding="utf-8")
    print(md)
    if args.update_readme:
        ok = update_readme(args.readme, md)
        print(f"README {'updated' if ok else 'NOT updated (markers missing)'}")
    return md


if __name__ == "__main__":
    main()
