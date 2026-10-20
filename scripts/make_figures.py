"""
scripts/make_figures.py
=======================
Publication figures of the PolyNet case studies, built from the saved
experiment outputs with PolyNet and its dependencies:

- similarities and applicability domains: ``polynet.applicability``,
  ``polynet.featurizer.descriptors.polymer_count_fingerprints``;
- statistics: ``polynet.utils.statistical_analysis`` (Nadeau–Bengio corrected
  resampled t-test, Holm correction);
- plots: ``polynet.visualization`` (``plot_parity``, ``plot_pvalue_matrix``,
  ``save_plot``), matplotlib / seaborn, RDKit (fragment drawings).

Figures (``figures/``, PDF + 300-dpi PNG):

1. ``fig8_splitting`` — test MAE per model and sampler; test-set similarity to
   training per sampler; random vs target-property splits.
3. ``fig9_applicability_domain_tg`` / ``fig12_applicability_domain_snr`` — new-data error vs domain score (Ruzicka vs
   Euclidean) and per-model AUROC for the largest errors (Tg, SNR).
S. ``figS11_estimated_vs_observed_error_tg`` / ``figS16_estimated_vs_observed_error_snr`` —
   internal-test error estimates versus observed external error for the RF–RDKit model.
4. ``fig10_explainability`` — SHAP directions (random forest, RDKit) and GNN
   BRICS-fragment attributions vs fragment chemistry.
6. ``fig11_ratio_ablation`` — molar-ratio encodings (TML) and GNN weighting.
E. ``fig4_evaluation_outputs`` — the model-evaluation plots of PolyNet's Analyse
   Results page (parity, metric box plots, GCN learning curve, p-value matrix) for the Tg random
   splits, drawn with PolyNet's own plotting functions.
X. ``fig5_explain_gnn`` / ``fig6_explain_tml`` — PolyNet's explainability plots (GNN
   fragment attributions, TML SHAP; global and local) for the ¹⁹F MRI SNR
   example experiment ``snr_explain``, as saved by ``polynet run``.
S. ``figS_pvalues_*`` — pairwise p-value matrices (PolyNet's own plot).
S. ``figS13_tg_vs_size_fsp3`` — measured Tg of the training polymers vs total atoms and Fsp3, and rotatable bonds per heavy atom vs Fsp3.
S. ``figS12_attribution_vs_flexibility`` — fragment attribution vs several flexibility-related descriptors (as fig4 c).
S. ``FigS1_GNNGlobalExplanations`` — the global GNN explanation of fig5_explain_gnn a with the other two GUI plot types (bar, strip).
S. ``FigS2_TMLGlobalExplanations`` — the global SHAP explanation of fig6_explain_tml a with the other two GUI plot types (bar, violin).
S. ``FigS3_TMLLocalExplanations`` — the local SHAP explanation of fig6_explain_tml b with the other two GUI plot types (force, bar).

Needs ``results/`` (from the experiments) and ``datasets/``. From the
repository root::

    python scripts/make_figures.py
"""

from __future__ import annotations

import io
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.text  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402
import seaborn as sns  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from fragment_descriptors import (  # noqa: E402
    fraction_csp3,
    has_aromatic_ring,
    heavy_atoms,
    heteroatom_fraction,
    rotatable_bonds,
    total_atoms,
)
from polynet.applicability import KNNApplicabilityDomain, knn_similarity  # noqa: E402
from polynet.applicability.reference import load_split_ids, load_training_dataset  # noqa: E402
from polynet.config.io import load_options  # noqa: E402
from polynet.config.paths import data_options_path, representation_options_path  # noqa: E402
from polynet.config.schemas import (  # noqa: E402
    ApplicabilityDomainConfig,
    DataConfig,
    RepresentationConfig,
)
from polynet.featurizer.descriptors import polymer_count_fingerprints  # noqa: E402
from polynet.utils.statistical_analysis import (  # noqa: E402
    correct_pvalue_matrix,
    mean_split_sizes,
    metrics_pvalue_matrix,
)
from polynet.config.display_names import prettify_label  # noqa: E402
from polynet.visualization import (  # noqa: E402
    plot_bootstrap_boxplots,
    plot_parity,
    plot_pvalue_matrix,
    save_plot,
)

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures"
ALPHA = 0.05

# --- Style -------------------------------------------------------------------
# Categorical slots (validated reference palette): representations keep their
# colour in every figure; algorithms are told apart by marker.
REP_COLOURS = {"morgan": "#2a78d6", "rdkit": "#eb6834", "polymetrix": "#1baf7a", "graph": "#eda100"}
REP_LABELS = {"morgan": "Morgan (count)", "rdkit": "RDKit", "polymetrix": "PolyMetriX", "graph": "Graph"}
ALGO_MARKERS = {"random_forest": "o", "xgboost": "s", "linear_regression": "^", "GCN": "D", "GAT": "P"}
ALGO_LABELS = {"random_forest": "RF", "xgboost": "XGB", "linear_regression": "LR", "GCN": "GCN", "GAT": "GAT"}
# Samplers ordered from interpolative to extrapolative: one sequential blue ramp.
SAMPLER_COLOURS = {"random": "#86b6ef", "kmeans": "#0d366b", "target_property": "#eb6834"}
SAMPLER_LABELS = {"random": "Random", "kmeans": "k-means", "target_property": "Target property"}
FAMILIAR, NEW = "#2a78d6", "#eb6834"
# Applicability-domain distances: own colours and markers, distinct from familiar/new.
DIST_STYLE = {"Ruzicka": ("#1baf7a", "s"), "Euclidean": ("#4a3aa7", "^")}
POS, NEG = "#d03b3b", "#2a78d6"  # diverging: raises / lowers Tg
INK, MUTED, GRID = "#1f2329", "#6b7280", "#e5e7eb"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    """PDF (vector, for the manuscript) and PNG (300 dpi) via PolyNet's save_plot."""
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    save_plot(fig, OUT / f"{name}.png", dpi=300)
    print(f"  {name}")


def panel(ax, letter: str, size: float = 10) -> None:
    ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=size, fontweight="bold", va="bottom")


def model_parts(model: str) -> tuple[str, str]:
    """``"random_forest-rdkit"`` → (``"random_forest"``, ``"rdkit"``); GNNs → (arch, ``"graph"``)."""
    if "-" in model:
        algo, rep = model.rsplit("-", 1)
        return algo.replace(" ", "_"), rep
    return model, "graph"


def model_label(model: str) -> str:
    algo, rep = model_parts(model)
    return ALGO_LABELS.get(algo, algo) if rep == "graph" else f"{ALGO_LABELS.get(algo, algo)} · {REP_LABELS[rep]}"


# --- Data access ---------------------------------------------------------------


def configs(path: Path) -> tuple[DataConfig, RepresentationConfig]:
    return (
        load_options(data_options_path(path), DataConfig),
        load_options(representation_options_path(path), RepresentationConfig),
    )


def metrics(name: str) -> dict:
    return json.loads((RESULTS / name / "ml_results" / "metrics.json").read_text())


def per_split(name: str, metric: str = "mae", set_: str = "Test") -> dict[str, list[float]]:
    m = metrics(name)
    return {model: [m[s][model][set_][metric] for s in m] for model in m["1"]}


def corrected_pvalues(series: dict[str, list[float]], name: str) -> tuple[np.ndarray, list[str]]:
    sizes = mean_split_sizes(json.loads((RESULTS / name / "split_indices.json").read_text()))
    p, names = metrics_pvalue_matrix(
        series, test="corrected_ttest", test_train_ratio=sizes["Test"] / sizes["Training"]
    )
    return correct_pvalue_matrix(p, "holm"), names


def letter_display(p: np.ndarray, means: list[float], alpha: float = ALPHA) -> list[str]:
    """
    Compact letter display (insert-and-absorb, Piepho 2004): items sharing a letter do not
    differ significantly. Letters are ordered so that "a" contains the lowest mean.
    """
    n = len(means)
    groups = [set(range(n))]
    for i in range(n):
        for j in range(i + 1, n):
            if p[i, j] < alpha:
                new = []
                for g in groups:
                    if i in g and j in g:
                        new += [g - {i}, g - {j}]
                    else:
                        new.append(g)
                # absorb: drop groups contained in another group
                groups = [g for g in new if not any(g < h for h in new)]
                groups = [set(t) for t in {frozenset(g) for g in groups}]
    groups.sort(key=lambda g: min(means[k] for k in g))
    return ["".join("abcdefghij"[k] for k, g in enumerate(groups) if i in g) for i in range(n)]


_FP_CACHE: dict[str, pd.DataFrame] = {}


def fingerprints(name: str) -> pd.DataFrame:
    """Count-Morgan fingerprints of an experiment's training data (PolyNet AD defaults)."""
    if name not in _FP_CACHE:
        path = RESULTS / name
        data_cfg, repr_cfg = configs(path)
        data = load_training_dataset(path, data_cfg)
        fp = ApplicabilityDomainConfig().fingerprint
        _FP_CACHE[name] = pd.DataFrame(
            polymer_count_fingerprints(
                data, data_cfg.smiles_cols, repr_cfg.weights_col, fp.fingerprint, fp.settings()
            ),
            index=data.index,
        )
    return _FP_CACHE[name]


def test_similarity(name: str) -> pd.DataFrame:
    """Per split: similarity of each test polymer to that split's training set + in-domain flag.

    Cached in ``results/.cache/`` (delete it after re-running an experiment).
    """
    cache = RESULTS / ".cache" / f"{name}_test_similarity.csv"
    if cache.exists():
        return pd.read_csv(cache, dtype={"id": str})
    fps = fingerprints(name)
    rows = []
    for split, ids in load_split_ids(RESULTS / name).items():
        ref, test = fps.loc[ids["train"]].to_numpy(), fps.loc[ids["test"]].to_numpy()
        sim = knn_similarity(test, ref, k=5)
        inside = KNNApplicabilityDomain().fit(ref).score(test)["in_domain"].to_numpy()
        rows.append(pd.DataFrame({"id": ids["test"], "split": int(split), "similarity": sim, "in_domain": inside}))
    out = pd.concat(rows, ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    return out


def test_errors(name: str, target: str) -> pd.DataFrame:
    """Long table of held-out test absolute errors: id, split, model, abs_error."""
    preds = pd.read_csv(RESULTS / name / "ml_results" / "predictions.csv", dtype={"Index": str})
    test = preds[preds["Set"] == "Test"]
    cols = [c for c in test.columns if c.endswith(f" Predicted {target}")]
    long = test.melt(
        id_vars=["Index", "bootstrap_iteration", f"True {target}"], value_vars=cols, var_name="model", value_name="pred"
    ).dropna(subset=["pred"])
    long["model"] = long["model"].str.removesuffix(f" Predicted {target}")
    long["abs_error"] = (long["pred"] - long[f"True {target}"]).abs()
    return long.rename(columns={"Index": "id", "bootstrap_iteration": "split"})[["id", "split", "model", "abs_error"]]


def available(*names: str) -> bool:
    return all((RESULTS / n / "ml_results" / "metrics.json").exists() for n in names)


# --- Figure 1: splitting strategies ----------------------------------------------


def fig1_splitting(sims: dict[str, pd.DataFrame]) -> None:
    samplers = [s for s in ("random", "kmeans") if available(f"tg_{s}")]
    fig = plt.figure(figsize=(7.2, 6.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.62)
    top = outer[0].subgridspec(1, 2, width_ratios=[2.3, 1], wspace=0.3)
    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.35, 1], wspace=0.3)
    ax_a, ax_b = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])

    maes = {s: per_split(f"tg_{s}") for s in samplers}
    models = sorted(maes["random"], key=lambda m: np.mean(maes["random"][m]))
    width = 0.8 / len(samplers)
    for j, s in enumerate(samplers):
        for i, m in enumerate(models):
            x = i + (j - (len(samplers) - 1) / 2) * width
            vals = np.asarray(maes[s][m])
            ax_a.scatter(np.full(len(vals), x) + np.random.default_rng(i).uniform(-0.04, 0.04, len(vals)),
                         vals, s=4, color=SAMPLER_COLOURS[s], alpha=0.35, lw=0, zorder=2)
            ax_a.errorbar(x, vals.mean(), yerr=vals.std(), fmt="o", ms=4.5, color=SAMPLER_COLOURS[s],
                          mec="white", mew=0.6, elinewidth=1, capsize=0, zorder=3)
    # Pairwise tests within each sampler (Nadeau–Bengio on test MAE, Holm) as letters
    for j, s in enumerate(samplers):
        p, names = corrected_pvalues(maes[s], f"tg_{s}")
        letters = dict(zip(names, letter_display(p, [np.mean(maes[s][n]) for n in names])))
        for i, m in enumerate(models):
            vals = np.asarray(maes[s][m])
            x = i + (j - (len(samplers) - 1) / 2) * width
            ax_a.text(x, max(vals.max(), vals.mean() + vals.std()) + 0.25, letters[m], ha="center", va="bottom",
                      fontsize=6, color=SAMPLER_COLOURS[s], fontweight="bold")
    lo, hi = ax_a.get_ylim()
    ax_a.set_ylim(lo, hi + 1.2)
    ax_a.set_xticks(range(len(models)), [model_label(m) for m in models], rotation=35, ha="right")
    ax_a.set_ylabel("Test MAE (K)")
    ax_a.yaxis.grid(True)
    ax_a.set_axisbelow(True)
    ax_a.legend(
        handles=[Line2D([], [], marker="o", ls="", color=SAMPLER_COLOURS[s], label=SAMPLER_LABELS[s]) for s in samplers],
        title="Test-set sampler", frameon=False, loc="lower right", ncols=len(samplers),
    )
    ax_a.set_title("Tg: test error over 10 repeated splits (mean ± s.d.)", loc="left")
    panel(ax_a, "a")

    # Panel b also shows the target-property split (3 repeats) when it has been run.
    novelty = {s: sims[s] for s in samplers}
    if available("tg_target_property"):
        novelty["target_property"] = test_similarity("tg_target_property")
    kinds = list(novelty)
    data = pd.concat([novelty[s].assign(sampler=SAMPLER_LABELS[s]) for s in kinds])
    order = [SAMPLER_LABELS[s] for s in kinds]
    sns.violinplot(data=data, x="sampler", y="similarity", order=order, hue="sampler", hue_order=order,
                   palette=[SAMPLER_COLOURS[s] for s in kinds], inner="quartile", cut=0, linewidth=0.6,
                   ax=ax_b, legend=False)
    # Quartile lines: white on the dark (k-means) violin so they stay visible.
    for line in ax_b.lines:
        x = np.mean(line.get_xdata())
        idx = int(round(x))
        if 0 <= idx < len(kinds) and kinds[idx] == "kmeans":
            line.set_color("white")
    for i, s in enumerate(kinds):
        ax_b.text(i, 1.0, f"{novelty[s]['in_domain'].mean():.0%}\nin domain", ha="center", va="bottom", fontsize=6, color=MUTED)
    ax_b.set_ylim(0, 1.12)
    ax_b.set_xlabel("")
    ax_b.set_xticks(range(len(kinds)), [SAMPLER_LABELS[s].replace("Target property", "Target\nproperty") for s in kinds])
    ax_b.set_ylabel("Similarity of test polymers\nto their training set")
    ax_b.set_title("Test-set novelty", loc="left")
    panel(ax_b, "b")

    if available("tg_target_property"):
        property_panels(fig.add_subplot(bottom[0, 0]), fig.add_subplot(bottom[0, 1]))
    save(fig, "fig8_splitting")


def property_panels(ax_c, ax_d) -> None:
    """(c) test MAE, random vs target-property split; (d) parity plot of one target-property split."""
    rows, inside = [], {}
    for name in ("tg_random", "tg_target_property"):
        mae = per_split(name)
        inside[name] = test_similarity(name)["in_domain"].mean()
        for m, v in mae.items():
            if "-" in m:
                rows.append({"split": name, "model": m, "mean": np.mean(v), "sd": np.std(v)})
    t = pd.DataFrame(rows)
    models = sorted(t["model"].unique(), key=lambda m: t[(t["split"] == "tg_random") & (t["model"] == m)]["mean"].iloc[0])
    for j, (name, label) in enumerate([("tg_random", "Random"), ("tg_target_property", "Target property")]):
        v = t[t["split"] == name].set_index("model").loc[models]
        colour = SAMPLER_COLOURS[name.removeprefix("tg_")]
        ax_c.bar(np.arange(len(models)) + (j - 0.5) * 0.38, v["mean"], yerr=v["sd"], width=0.36,
                 color=colour, label=f"{label} ({inside[name]:.0%} of test in domain)",
                 error_kw={"elinewidth": 0.6, "ecolor": INK})
    ax_c.set_xticks(range(len(models)), [model_label(m) for m in models], rotation=35, ha="right")
    ax_c.set_ylabel("Test MAE (K)")
    ax_c.set_ylim(0, t["mean"].max() * 1.3)
    ax_c.yaxis.grid(True)
    ax_c.set_axisbelow(True)
    ax_c.legend(frameon=False, loc="upper left")
    ax_c.set_title("Random vs target-property split", loc="left")
    panel(ax_c, "c")

    model = "xgboost-morgan"
    p = pd.read_csv(RESULTS / "tg_target_property" / "ml_results" / "predictions.csv", dtype={"Index": str})
    p = p[p["bootstrap_iteration"] == 1]
    sets = [("Training", "#2a78d6", 0.35), ("Validation", "#1baf7a", 0.7), ("Test", "#eb6834", 0.8)]
    for set_, colour, alpha in sets:
        d = p[p["Set"] == set_]
        ax_d.scatter(d["True Tg"], d[f"{model} Predicted Tg"], s=6, color=colour, alpha=alpha, lw=0,
                     label=f"{set_.replace('Training', 'Train')} (n = {len(d)})")
    lo = min(p["True Tg"].min(), p[f"{model} Predicted Tg"].min()) - 20
    hi = max(p["True Tg"].max(), p[f"{model} Predicted Tg"].max()) + 20
    ax_d.plot([lo, hi], [lo, hi], color=INK, ls="--", lw=0.8)
    ax_d.set_xlim(lo, hi)
    ax_d.set_ylim(lo, hi)
    ax_d.set_aspect("equal")
    ax_d.set_xlabel("True Tg (K)")
    ax_d.set_ylabel("Predicted Tg (K)")
    ax_d.legend(frameon=False, loc="upper left", markerscale=2, handletextpad=0.2)
    ax_d.set_title(f"Target-property split · {model_label(model)}", loc="left")
    panel(ax_d, "d")


# --- Shared similarity binning ---------------------------------------------------


def binned(df: pd.DataFrame, n_bins: int = 6) -> pd.DataFrame:
    df = df.assign(bin=pd.qcut(df["similarity"], n_bins))
    g = df.groupby("bin", observed=True).agg(
        sim=("similarity", "median"), lo=("similarity", "min"), hi=("similarity", "max"),
        mae=("abs_error", "mean"), sd=("abs_error", "std"), n=("abs_error", "size"),
    )
    g["se"] = g["sd"] / np.sqrt(g["n"])
    return g


# --- Figure 3: applicability domain on new data -----------------------------------


def new_data(name: str, new_file: str) -> tuple[pd.DataFrame, str]:
    data_cfg, _ = configs(RESULTS / name)
    target = data_cfg.target_variable_name
    stem = Path(new_file).stem
    groups = pd.read_csv(ROOT / "datasets" / new_file, dtype={data_cfg.id_col: str}).set_index(data_cfg.id_col)["Group"]
    preds = pd.read_csv(RESULTS / name / "unseen_predictions" / stem / "predictions.csv", dtype={"Index": str})
    return preds.set_index("Index").join(groups), target


def ad_scores(preds: pd.DataFrame, target: str, new_group: str) -> pd.DataFrame:
    suffix = f" Ensemble Predicted {target}"
    rows = []
    for col in [c for c in preds.columns if c.endswith(suffix) and c != f"GNN{suffix}"]:
        name = col.removesuffix(suffix)
        err = (preds[col] - preds[f"True {target}"]).abs()
        large = err >= err.quantile(0.75)
        algo, rep = model_parts(name)
        domains = {"Ruzicka · count Morgan": "GNN" if rep == "graph" else "TML"}
        if rep != "graph":
            domains["Euclidean · model inputs"] = f"TML {rep}"
        for label, scope in domains.items():
            metric = label.split(" ")[0]
            score = preds[f"{scope} AD {metric} Score"]
            rows.append({"model": name, "domain": label, "AUROC": roc_auc_score(large, score),
                         "spearman": spearmanr(score, err).statistic})
    return pd.DataFrame(rows)


def ad_figure(experiment: str, new_file: str, new_group: str, dataset: str, unit: str,
              digits: int, n_bins: int, out_name: str) -> None:
    """
    Applicability domain on the external (held-out) data of one dataset.

    (a, b) |error| of the random forest · RDKit ensemble (mean of the 10 split
    models) vs its domain score, Ruzicka on count Morgan and Euclidean on the
    RDKit model inputs; (c) MAE in score bins for both distances (for SNR, the
    five estimate-eligible bins and separate no-estimate group match figS);
    (d) for every model, AUROC with which the domain score picks out the 25 %
    largest errors.
    """
    if not (RESULTS / experiment / "unseen_predictions").exists():
        return
    preds, target = new_data(experiment, new_file)
    model = "random forest-rdkit"
    err = (preds[f"{model} Ensemble Predicted {target}"] - preds[f"True {target}"]).abs()
    is_new = (preds["Group"] == new_group).to_numpy()
    u = f" {unit}" if unit else ""
    fmt = f".{digits}f"

    large_text = out_name in {"fig9_applicability_domain_tg", "fig12_applicability_domain_snr"}
    is_snr = out_name == "fig12_applicability_domain_snr"
    if large_text:
        fig = plt.figure(figsize=(8.4, 6.6 if is_snr else 7.2))
        outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.08 if is_snr else 1.35], hspace=0.63,
                                 left=0.17, right=0.98, top=0.93, bottom=0.12)
        top = outer[0].subgridspec(1, 3, wspace=0.45)
        bottom = outer[1].subgridspec(1, 3, wspace=0.45)
    else:
        fig = plt.figure(figsize=(7.2, 5.6))
        outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.55)
        top = outer[0].subgridspec(1, 3, wspace=0.42)
        bottom = outer[1].subgridspec(1, 3, wspace=0.42)
    scatter_axes = [fig.add_subplot(top[0, k]) for k in range(2)]
    bin_ax = fig.add_subplot(top[0, 2])
    model_ax = fig.add_subplot(bottom[0, :2])
    legend_ax = fig.add_subplot(bottom[0, 2])
    for k, (label, col) in enumerate([("Ruzicka · count Morgan", "TML AD Ruzicka"),
                                      ("Euclidean · RDKit model inputs", "TML rdkit AD Euclidean")]):
        ax = scatter_axes[k]
        score, inside = preds[f"{col} Score"], preds[f"{col} In Domain"].astype(bool)
        hi = max(score.quantile(0.98), 1.2)
        ax.axvspan(1, hi * 1.05, color=NEW, alpha=0.07, lw=0)
        ax.scatter(score[~is_new], err[~is_new], s=(20 if is_snr else 12) if large_text else 9, color=FAMILIAR, lw=0, alpha=0.8)
        ax.scatter(score[is_new], err[is_new], s=(20 if is_snr else 12) if large_text else 9, color=NEW, lw=0, alpha=0.65)
        ax.axvline(1, color=MUTED, ls="--", lw=0.8)
        ax.set_xlim(0, hi * 1.05)
        rho = spearmanr(score, err).statistic
        ax.text(0.03, 0.97, f"ρ = {rho:.2f}\nMAE in {err[inside].mean():{fmt}}{u} · out {err[~inside].mean():{fmt}}{u}",
                transform=ax.transAxes, va="top", fontsize=10.5 if large_text else 6.5,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": GRID, "lw": 0.5})
        ax.set_xlabel("Domain score" if large_text else "Domain score (distance / cutoff)",
                      fontsize=12 if large_text else None)
        ax.set_ylabel(f"|error|{f' ({unit})' if unit else ''}" if k == 0 else "", fontsize=12 if large_text else None)
        ax.set_title(label.replace("RDKit model inputs", "RDKit inputs") if large_text else label,
                     loc="left", fontsize=11.5 if large_text else 8)
        if large_text:
            ax.tick_params(labelsize=11)
        panel(ax, "ab"[k], size=15 if large_text else 10)

    ax = bin_ax
    ticks = [str(i + 1) for i in range(n_bins)]
    ticks[0], ticks[-1] = f"1\nclosest", f"{n_bins}\nfarthest"
    if is_snr:
        ticks = [str(i + 1) for i in range(n_bins)] + ["No\nestimate"]
        ax.axvspan(n_bins + 0.5, n_bins + 1.5, color="#f3f4f6", zorder=0)
    for col, label in [("TML AD Ruzicka", "Ruzicka"), ("TML rdkit AD Euclidean", "Euclidean")]:
        colour, marker = DIST_STYLE[label]
        score = preds[f"{col} Score"]
        if is_snr:
            estimated = preds[f"random forest-rdkit AD {label} Expected Abs Error {target}"]
            eligible = estimated.notna()
            groups = pd.qcut(score.loc[eligible], n_bins, labels=False, duplicates="drop")
            g = pd.DataFrame({"bin": groups, "abs_error": err.loc[eligible]}).groupby("bin").agg(
                mae=("abs_error", "mean"), sd=("abs_error", "std"), n=("abs_error", "size"))
            g["se"] = g["sd"] / np.sqrt(g["n"])
            x = g.index.to_numpy() + 1
        else:
            g = binned(pd.DataFrame({"similarity": score, "abs_error": err}), n_bins)
            x = np.arange(len(g))
        ax.errorbar(x, g["mae"], yerr=g["se"], marker=marker, ms=7 if large_text else 4.5,
                    color=colour, lw=1.8 if large_text else 1.4, mec="white", mew=0.5, capsize=0, label=label)
        if is_snr and (~eligible).any():
            missing_error = err.loc[~eligible]
            ax.errorbar([n_bins + 1], [missing_error.mean()],
                        yerr=[missing_error.std() / np.sqrt(len(missing_error))], marker=marker, ms=7,
                        color=colour, mec="white", mew=0.5, capsize=0, linestyle="none")
    ax.set_xticks(range(1, n_bins + 2) if is_snr else range(n_bins), ticks)
    if is_snr:
        ax.set_xlim(0.65, n_bins + 1.35)
    ax.set_xlabel("Domain-score bin" if large_text else
                  f"Domain-score bin (equal count, n ≈ {len(preds) // n_bins})",
                  fontsize=12 if large_text else None)
    ax.set_ylabel(f"MAE{f' ({unit})' if unit else ''}", fontsize=12 if large_text else None)
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=10.5 if large_text else None)
    ax.set_title(f"{model_label('random_forest-rdkit')}, n = {len(preds)}", loc="left", fontsize=11.5 if large_text else 8)
    if large_text:
        ax.tick_params(labelsize=9.5 if is_snr else 11)
    panel(ax, "c", size=15 if large_text else 10)

    ax = model_ax
    s = ad_scores(preds, target, new_group)
    models = sorted(s["model"].unique(), key=lambda m: s.loc[(s["model"] == m), "AUROC"].max())
    for i, m in enumerate(models):
        r = s[(s["model"] == m) & (s["domain"].str.startswith("Ruzicka"))]["AUROC"].iloc[0]
        e = s[(s["model"] == m) & (s["domain"].str.startswith("Euclidean"))]["AUROC"]
        if len(e):
            ax.plot([e.iloc[0], r], [i, i], color=GRID, lw=2, zorder=1)
            ax.scatter(e.iloc[0], i, color=DIST_STYLE["Euclidean"][0], marker=DIST_STYLE["Euclidean"][1],
                       s=30, zorder=2, ec="white", lw=0.5)
        ax.scatter(r, i, color=DIST_STYLE["Ruzicka"][0], marker=DIST_STYLE["Ruzicka"][1], s=26, zorder=3,
                   ec="white", lw=0.5)
    ax.axvline(0.5, color=MUTED, ls=":", lw=0.8)
    ax.set_yticks(range(len(models)), [model_label(m.replace(" ", "_", 1) if "-" in m else m).replace(" (count)", "")
                                       if large_text else model_label(m.replace(" ", "_", 1) if "-" in m else m)
                                       for m in models])
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUROC for the 25 % largest errors" if large_text else
                  "AUROC: domain score → 25 % largest errors (ensemble predictions)",
                  fontsize=12 if large_text else None)
    ax.set_title(f"All models, n = {len(preds)}", loc="left", fontsize=11.5 if large_text else 8)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    if large_text:
        ax.tick_params(labelsize=11)
    panel(ax, "d", size=15 if large_text else 10)

    ax = legend_ax
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=FAMILIAR, label=f"familiar (n = {(~is_new).sum()})"),
                       Line2D([], [], marker="o", ls="", color=NEW, label=f"{new_group} (n = {is_new.sum()})"),
                       Line2D([], [], color=MUTED, ls="--", label="boundary (score = 1)" if large_text else "domain boundary (score = 1)"),
                       Line2D([], [], marker=DIST_STYLE["Ruzicka"][1], ls="-", lw=1.2, color=DIST_STYLE["Ruzicka"][0],
                              label="Ruzicka · Morgan" if large_text else "Ruzicka · count Morgan"),
                       Line2D([], [], marker=DIST_STYLE["Euclidean"][1], ls="-", lw=1.2, color=DIST_STYLE["Euclidean"][0],
                              label="Euclidean · inputs" if large_text else "Euclidean · model inputs")],
              loc="center left", frameon=False,
              title=f"{dataset} · ratio-weighted inputs\nexternal data" if is_snr else
                    f"{dataset} · external data", alignment="left",
              fontsize=11 if large_text else None,
              title_fontsize=11 if large_text else None)
    save(fig, out_name)


def fig3_applicability_domain() -> None:
    ad_figure("tg_random", "tg_new.csv", "new scaffold", "Tg", "K", 0, 6, "fig9_applicability_domain_tg")
    ad_figure("snr_random", "snr_new.csv", "new formulation", "SNR", "", 3, 5, "fig12_applicability_domain_snr")


def figS_estimated_vs_observed_error() -> None:
    """Compare PolyNet's internal-test error estimate with measured external error.

    Both series use the same external polymers in each equal-count domain-score
    group. The observed error is for the ten-model RF–RDKit ensemble, matching
    figures 9 and 12; missing estimates beyond the calibrated range are shown
    separately rather than extrapolated. Stars mark paired Wilcoxon comparisons
    after Holm correction across the ten domain-score groups in each figure.
    """
    for dataset, target in (("tg", "Tg"), ("snr", "SNR")):
        if not available(f"{dataset}_random"):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.8))
        fig.subplots_adjust(left=0.11, right=0.98, top=0.83, bottom=0.25, wspace=0.25)
        preds, _ = new_data(f"{dataset}_random", f"{dataset}_new.csv")
        observed = (preds[f"random forest-rdkit Ensemble Predicted {target}"] - preds[f"True {target}"]).abs()
        tests = []
        for col, (distance, score_col) in enumerate((("Ruzicka", "TML AD Ruzicka Score"),
                                                      ("Euclidean", "TML rdkit AD Euclidean Score"))):
            ax = axes[col]
            estimated = preds[f"random forest-rdkit AD {distance} Expected Abs Error {target}"]
            valid = estimated.notna()
            groups = pd.qcut(preds.loc[valid, score_col], 5, labels=False, duplicates="drop")
            frame = pd.DataFrame({"group": groups, "estimated": estimated.loc[valid],
                                  "observed": observed.loc[valid]})
            summary = frame.groupby("group").agg(estimated=("estimated", "mean"),
                                                  observed=("observed", "mean"),
                                                  sd=("observed", "std"), n=("observed", "size"))
            x = summary.index.to_numpy() + 1
            se = summary["sd"].fillna(0) / np.sqrt(summary["n"])
            for group, values in frame.groupby("group"):
                differences = values["observed"] - values["estimated"]
                p = wilcoxon(differences, alternative="two-sided", zero_method="pratt").pvalue
                y = max(summary.loc[group, "estimated"], summary.loc[group, "observed"] + se.loc[group])
                tests.append((ax, int(group) + 1, float(p), float(y)))
            estimate_line, = ax.plot(x, summary["estimated"], color="#2a78d6", marker="s",
                                     markersize=6, linewidth=2, label="Estimated from internal tests")
            observed_line = ax.errorbar(x, summary["observed"], yerr=se, color="#eb6834", marker="o",
                                        markersize=6, linewidth=2, capsize=3, label="Observed external MAE ± SE")
            labels = ["1\nclosest", "2", "3", "4", "5\nfarthest"]
            if (~valid).any():
                beyond = observed.loc[~valid]
                ax.axvspan(5.5, 6.5, color="#f3f4f6", zorder=0)
                ax.errorbar([6], [beyond.mean()], yerr=[beyond.std() / np.sqrt(len(beyond))],
                            color="#eb6834", marker="o", markersize=6, capsize=3, linestyle="none")
                labels.append(f"No estimate\n(n={len(beyond)})")
            ax.set_xticks(np.arange(1, len(labels) + 1), labels)
            ax.set_xlim(0.65, len(labels) + 0.35)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color=GRID, linewidth=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=10)
            ax.set_title(f"{distance} (n={len(preds)})", fontsize=12, loc="left")
            if col == 0:
                ax.set_ylabel("Mean absolute error (K)" if dataset == "tg" else "Mean absolute error (SNR)", fontsize=11)
            ax.set_xlabel("External polymers grouped by domain score", fontsize=11)
            panel(ax, "ab"[col], size=14)

        adjusted = multipletests([p for _, _, p, _ in tests], method="holm")[1]
        for (ax, group, _, height), p in zip(tests, adjusted):
            if p >= 0.05:
                continue
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*"
            y = height + ax.get_ylim()[1] * 0.025
            ax.text(group, y, stars, ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color=INK)
            ax.set_ylim(top=max(ax.get_ylim()[1], y * 1.12))

        fig.legend([estimate_line, observed_line], ["Estimated from internal tests", "Observed external MAE ± SE"],
                   loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False, fontsize=11)
        number = 11 if dataset == "tg" else 16
        save(fig, f"figS{number}_estimated_vs_observed_error_{dataset}")


# --- Figure 4: explainability ---------------------------------------------------

def _collect(node, key: str, out: dict) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and isinstance(v, dict):
                for frag, vals in v.items():
                    out.setdefault(frag, []).extend(vals if isinstance(vals, list) else [vals])
            else:
                _collect(v, key, out)


def fig4_explainability() -> None:
    path = RESULTS / "tg_random"
    shap_file, mask_file = path / "explanations" / "shap_rdkit.csv", path / "explanations" / "explanation.json"
    if not (shap_file.exists() and mask_file.exists()):
        return
    shap = pd.read_csv(shap_file, dtype={"sample_id": str})
    meta = {"model_type", "iteration", "sample_id", "class_idx", "shap_cache_version"}
    feats = [c for c in shap.columns if c not in meta]
    values = pd.read_csv(path / "representation" / "Descriptors" / "rdkit.csv", index_col=0)
    values.index = values.index.astype(str)
    x = values.loc[shap["sample_id"], feats].reset_index(drop=True)
    s = pd.DataFrame({
        "feature": feats,
        "importance": [shap[f].abs().mean() for f in feats],
        "direction": [spearmanr(x[f], shap[f]).statistic if x[f].nunique() > 1 else 0 for f in feats],
    }).sort_values("importance", ascending=False).head(12)

    attrs: dict[str, list[float]] = {}
    _collect(json.loads(mask_file.read_text()).get("GCN", {}), "brics", attrs)
    rows = []
    for frag, vals in attrs.items():
        mol = Chem.MolFromSmiles(frag)
        if mol is None or mol.GetNumHeavyAtoms() == 0 or len(vals) < 10:
            continue
        rows.append({"fragment": frag, "n": len(vals), "attr": float(np.mean(vals)),
                     "se": float(np.std(vals) / np.sqrt(len(vals))),
                     "aliphatic_ring": any(not a.GetIsAromatic() and a.IsInRing() for a in mol.GetAtoms())})
    f = pd.DataFrame(rows).sort_values("attr")

    # Fragments with >= 2 heavy atoms: flexibility (rotatable bonds) and polarity (heteroatoms)
    f = f[[Chem.MolFromSmiles(fr).GetNumHeavyAtoms() >= 2 for fr in f["fragment"]]].copy()
    f["rot"] = f["fragment"].map(rotatable_bonds)
    f["rot_per"] = f["rot"] / [Chem.MolFromSmiles(fr).GetNumHeavyAtoms() for fr in f["fragment"]]
    f["aromatic"] = [any(a.GetIsAromatic() for a in Chem.MolFromSmiles(fr).GetAtoms()) for fr in f["fragment"]]

    big = {"font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "xtick.labelsize": 8.5,
           "ytick.labelsize": 8.5, "legend.fontsize": 8.5}
    with plt.rc_context(big):
        fig = plt.figure(figsize=(7.2, 9.8))
        outer = fig.add_gridspec(3, 1, height_ratios=[1.1, 0.5, 1.0], hspace=0.26, top=0.925, bottom=0.065)
        top_row = outer[0].subgridspec(1, 2, width_ratios=[1, 1.1], wspace=0.62)
        bottom = outer[2].subgridspec(1, 2, wspace=0.3)

        # (a) SHAP
        ax = fig.add_subplot(top_row[0, 0])
        ys = np.arange(len(s))[::-1]
        ax.barh(ys, s["importance"], color=[POS if d > 0 else NEG for d in s["direction"]], height=0.65)
        ax.set_yticks(ys, s["feature"])
        ax.set_xlabel("mean |SHAP| (scaled Tg)")
        ax.set_xlim(0, s["importance"].max() * 1.08)
        ax.set_title("RF · RDKit: SHAP (top 12)", loc="left")
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=POS, label="raises Tg"),
                            plt.Rectangle((0, 0), 1, 1, color=NEG, label="lowers Tg")],
                   frameon=False, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 1.0))
        panel(ax, "a", 12)

        # (b) fragments F1 (highest) … F12 (lowest)
        ax = fig.add_subplot(top_row[0, 1])
        top = pd.concat([f.tail(6), f.head(6)]).sort_values("attr", ascending=False).reset_index(drop=True)
        top["tag"] = [f"F{i + 1}" for i in range(len(top))]
        ys = np.arange(len(top))[::-1]
        ax.barh(ys, top["attr"], xerr=top["se"], color=[POS if a > 0 else NEG for a in top["attr"]], height=0.65,
                error_kw={"elinewidth": 0.6, "ecolor": MUTED})
        ax.set_yticks(ys, [f"{t}  (n = {n})" for t, n in zip(top["tag"], top["n"])])
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_xlabel("mean masking attribution (scaled Tg)")
        ax.set_title("GCN: 6 highest and 6 lowest\nBRICS fragments", loc="left")
        panel(ax, "b", 12)

        # Structures (RDKit); the F tags are written by matplotlib below each cell
        opts = Draw.MolDrawOptions()
        opts.legendFontSize = 34
        opts.legendFraction = 0.3
        opts.bondLineWidth = 3
        opts.fixedBondLength = 48
        opts.minFontSize = 26
        opts.padding = 0.08
        img = Draw.MolsToGridImage([Chem.MolFromSmiles(fr) for fr in top["fragment"]], molsPerRow=6,
                                   subImgSize=(330, 250), returnPNG=False, drawOptions=opts,
                                   legends=[" "] * len(top))  # reserve space for the labels
        ax = fig.add_subplot(outer[1])
        ax.imshow(np.asarray(img), interpolation="lanczos")
        ax.axis("off")
        for i, r in top.iterrows():
            x, y0 = (i % 6 + 0.5) / 6, 1 - (i // 6 + 1) * 0.5
            ax.text(x, y0 + 0.06, r["tag"], transform=ax.transAxes, ha="center", fontsize=10, fontweight="bold")
        for y, label, colour in [(0.75, "raise Tg", POS), (0.25, "lower Tg", NEG)]:
            ax.text(-0.012, y, label, transform=ax.transAxes, rotation=90, ha="right", va="center",
                    fontsize=9, color=colour, fontweight="bold")

        # (c) all fragments: attribution vs rotatable bonds; (d) aromatic fragments: vs heteroatom fraction
        styles = {"acyclic": (REP_COLOURS["graph"], "o"), "aliphatic ring": (DIST_STYLE["Euclidean"][0], "D"),
                  "aromatic": (DIST_STYLE["Ruzicka"][0], "^")}
        f["kind"] = np.where(f["aromatic"], "aromatic", np.where(f["aliphatic_ring"], "aliphatic ring", "acyclic"))
        rng = np.random.default_rng(5)
        size = lambda n: np.clip(16 + 6 * np.sqrt(n), 16, 150)  # noqa: E731
        adamantane = top.iloc[0]  # F1

        ax = fig.add_subplot(bottom[0, 0])
        for kind, (colour, marker) in styles.items():
            d = f[f["kind"] == kind]
            ax.scatter(d["rot_per"] + rng.normal(0, 0.008, len(d)), d["attr"], s=size(d["n"]), color=colour, marker=marker,
                       ec="white", lw=0.5, alpha=0.9, label=kind, zorder=3)
        fit = np.polyfit(f["rot_per"], f["attr"], 1)
        xs = np.linspace(0, f["rot_per"].max(), 50)
        ax.plot(xs, np.polyval(fit, xs), color=MUTED, ls="--", lw=1, zorder=2)
        ax.annotate(adamantane["tag"], (f.loc[f["fragment"] == adamantane["fragment"], "rot_per"].iloc[0], adamantane["attr"]),
                    xytext=(7, 0), textcoords="offset points", fontsize=9, fontweight="bold", va="center", color=INK)
        res = spearmanr(f["rot_per"], f["attr"])
        ax.text(0.97, 0.97, f"ρ = {res.statistic:+.2f}\np = {res.pvalue:.0e}\nn = {len(f)}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.set_xlabel("rotatable bonds per heavy atom\nof the fragment")
        ax.set_ylabel("mean attribution (scaled Tg)")
        ax.legend(frameon=False, loc="lower left", fontsize=8.5, handletextpad=0.3, borderaxespad=0.2)
        panel(ax, "c", 12)

        # (d) measured Tg of the training polymers vs the same descriptor, on the repeat unit
        polymers = pd.read_csv(ROOT / "datasets" / "tg_train.csv")
        smiles = polymers["PSMILES"]
        polymers["rot_per"] = smiles.map(rotatable_bonds) / smiles.map(heavy_atoms)
        ax = fig.add_subplot(bottom[0, 1])
        x, y = polymers["rot_per"], polymers["Tg(K)"]
        xmax = np.quantile(x, 0.995)  # display range leaves out the 0.5 % most extreme polymers
        hb = ax.hexbin(x, y, gridsize=32, extent=(x.min(), xmax, y.min(), y.max()), cmap="Blues", bins="log", mincnt=1,
                       linewidths=0.1, edgecolors="white", zorder=2)
        cut = pd.cut(x, np.unique(np.quantile(x, np.linspace(0, 1, 11))), include_lowest=True)
        median = pd.DataFrame({"x": x, "y": y, "bin": cut}).groupby("bin", observed=True).agg(x=("x", "median"), y=("y", "median"))
        ax.plot(median["x"], median["y"], color=NEW, lw=1.8, marker="o", ms=4, zorder=4, label="median per decile")
        ax.set_xlim(x.min() - 0.02 * (xmax - x.min()), xmax)
        res = spearmanr(x, y)
        p_text = "p < 1e-100" if res.pvalue < 1e-100 else f"p = {res.pvalue:.0e}"
        ax.text(0.97, 0.97, f"ρ = {res.statistic:+.2f}\n{p_text}\nn = {len(polymers)}", transform=ax.transAxes, ha="right", va="top", fontsize=9)
        ax.set_xlabel("rotatable bonds per heavy atom\nof the repeat unit")
        ax.set_ylabel("measured Tg (K)")
        ax.legend(frameon=False, loc="lower right", fontsize=8.5, borderaxespad=0.2)
        cax = ax.inset_axes([1.03, 0.05, 0.035, 0.6])  # colour bar outside the axes, without resizing them
        cb = fig.colorbar(hb, cax=cax)
        cb.set_label("polymers per bin", fontsize=8.5)
        panel(ax, "d", 12)
    save(fig, "fig10_explainability")

    img.save(OUT / "fig10_fragment_structures.png")
    top[["tag", "fragment", "n", "attr", "se"]].to_csv(OUT / "fig10_fragment_tags.csv", index=False)
    s.to_csv(OUT / "fig10_shap_top12.csv", index=False)
    print("  fig10_fragment_structures")


# --- Figure 6: molar-ratio ablation -----------------------------------------------

ENCODINGS = {"snr_random": "ratio-weighted\ndescriptors", "snr_ratio_features": "ratios as\ncolumns", "snr_ratio_none": "no ratios"}
WEIGHTINGS = {"per_monomer_pooling": "per-monomer\npooling", "before_pooling": "before\npooling", "before_mpp": "before\nMP", "no_weighting": "no\nweighting"}


def fig6_ratio_ablation() -> None:
    enc = {k: v for k, v in ENCODINGS.items() if available(k)}
    gnn = {k: v for k, v in WEIGHTINGS.items() if available(f"snr_gnn_{k}")}
    if not enc and not gnn:
        return
    previous = plt.rcParams.copy()
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12.5, "axes.titlesize": 14})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [2, 1.5], "wspace": 0.28})
    models = ["random_forest-morgan", "xgboost-morgan", "linear_regression-morgan",
              "random_forest-rdkit", "xgboost-rdkit", "linear_regression-rdkit"]
    shades = ["#0d366b", "#5598e7", "#cde2fb"]
    width = 0.8 / len(enc)
    for j, (name, label) in enumerate(enc.items()):
        r2 = per_split(name, "r2")
        for i, m in enumerate(models):
            v = np.asarray(r2[m])
            x = i + (j - (len(enc) - 1) / 2) * width
            ax_a.bar(x, v.mean(), width=width * 0.92, color=shades[j], label=label.replace("\n", " ") if i == 0 else None)
            ax_a.errorbar(x, v.mean(), yerr=v.std(), color=INK, elinewidth=1.1, capsize=0)
    # Significance of each encoding vs ratio-weighted on test R², per model (paired, same splits);
    # the star sits directly above the bar it refers to.
    if "snr_random" in enc:
        for i, m in enumerate(models):
            series = {lab: per_split(name, "r2")[m] for name, lab in enc.items()}
            p, names = corrected_pvalues(series, "snr_random")
            base = names.index(ENCODINGS["snr_random"])
            for j, lab in enumerate(names):
                if j != base and p[base, j] < ALPHA:
                    v = np.asarray(series[lab])
                    x = i + (j - (len(enc) - 1) / 2) * width
                    ax_a.text(x, max(v.mean() + v.std(), 0) + 0.015, "*", ha="center", va="bottom", fontsize=20)
    ax_a.axhline(0, color=INK, lw=0.6)
    ax_a.set_xticks(range(len(models)), [model_label(m) for m in models], rotation=30, ha="right")
    ax_a.set_ylabel("Test R² (mean ± s.d., 10 splits)")
    ax_a.set_ylim(-0.1, 1.08)
    ax_a.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), columnspacing=1.2, handlelength=1.3)
    panel(ax_a, "a", size=17)

    if gnn:
        r2 = {lab: per_split(f"snr_gnn_{k}", "r2")["GCN"] for k, lab in gnn.items()}
        for i, (lab, v) in enumerate(r2.items()):
            v = np.asarray(v)
            ax_b.bar(i, v.mean(), color=REP_COLOURS["graph"], width=0.65)
            ax_b.errorbar(i, v.mean(), yerr=v.std(), color=INK, elinewidth=1.1, capsize=0)
            ax_b.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=10, color=INK, alpha=0.4, lw=0, zorder=3)
        # Compact letter display: strategies sharing a letter do not differ (Nadeau–Bengio, Holm, R²)
        p, names = corrected_pvalues(dict(r2), f"snr_gnn_{next(iter(gnn))}")
        order = sorted(range(len(names)), key=lambda i: -np.mean(r2[names[i]]))
        groups: list[list[int]] = []
        for i in order:
            joined = False
            for g in groups:
                if all(p[i, j] >= ALPHA for j in g):
                    g.append(i)
                    joined = True
            if not joined:
                groups.append([i])
        for i, lab in enumerate(names):
            v = np.asarray(r2[lab])
            letters = "".join("abcdefgh"[k] for k, g in enumerate(groups) if i in g)
            ax_b.text(i, max(v.max(), v.mean() + v.std()) + 0.03, letters, ha="center", va="bottom", fontsize=15)
        ax_b.set_xticks(range(len(r2)), list(r2))
        ax_b.axhline(0, color=INK, lw=0.6)
        ax_b.set_ylim(-0.1, 1.12)
        ax_b.set_title("GCN monomer weighting", loc="left")
        panel(ax_b, "b", size=17)
    fig.tight_layout()
    save(fig, "fig11_ratio_ablation")
    plt.rcParams.update(previous)  # do not leak the larger fonts into the following figures


# --- Evaluation outputs: PolyNet's Analyse Results plots ----------------------------


class _Canvas:
    """Stands in for the figure of a PolyNet plot function drawn on a shared canvas."""

    def __init__(self, fig: plt.Figure):
        self._fig = fig

    def tight_layout(self, *args, **kwargs) -> None:  # the shared layout is set by the caller
        pass

    def __getattr__(self, name: str):
        return getattr(self._fig, name)


@contextmanager
def drawn_on(fig: plt.Figure, ax):
    """Make PolyNet's plot functions draw on ``ax`` of ``fig`` instead of opening a new figure."""
    with patch.object(plt, "subplots", lambda *a, **k: (_Canvas(fig), ax)):
        yield


def fig_evaluation_outputs() -> None:
    """PolyNet's evaluation plots (Analyse Results page) for the Tg random splits."""
    name = "tg_random"
    if not available(name):
        return
    path = RESULTS / name
    preds = pd.read_csv(path / "ml_results" / "predictions.csv", dtype={"Index": str})
    test = preds[preds["Set"] == "Test"]  # all 10 test sets

    # Two-row layout, with enough room for the model labels under the lower panels.
    fig = plt.figure(figsize=(9.0, 8.3))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.58, wspace=0.48,
                            left=0.10, right=0.98, top=0.96, bottom=0.18)
    ax_a, ax_c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_b, ax_d = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    ax_d.set_box_aspect(1)  # square cells

    # a) parity plot of the 10 test sets, two representations of the same algorithm
    models = ["random_forest-morgan", "random_forest-rdkit"]
    labels = {m: prettify_label(m, abbreviate=True) for m in models}
    frame = pd.concat(
        [pd.DataFrame({"true": test["True Tg"], "pred": test[f"{m} Predicted Tg"], "model": labels[m]}) for m in models]
    )
    palette = {labels[m]: REP_COLOURS[model_parts(m)[1]] for m in models}
    with drawn_on(fig, ax_a):
        plot_parity(frame["true"], frame["pred"], hue=frame["model"], palette=palette, point_size=6,
                    border_color="white", x_label="True Tg (K)", y_label="Predicted Tg (K)",
                    x_label_fontsize=11, y_label_fontsize=11, tick_size=10, legend_fontsize=9.5)
    for points in ax_a.collections:
        points.set_alpha(0.6)
        points.set_linewidth(0.2)
    ax_a.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor="white", edgecolor="#d0d0d0",
                framealpha=1.0, labelcolor="#444444")

    # c) box plot of the test MAE of every model over the 10 splits (best model first)
    mae = per_split(name)
    order = sorted(mae, key=lambda m: np.mean(mae[m]))
    mae = {m: mae[m] for m in order}
    display = [prettify_label(m, abbreviate=True) for m in order]
    with drawn_on(fig, ax_b):
        plot_bootstrap_boxplots({d: mae[m] for d, m in zip(display, order)}, metric_name="MAE (K)",
                                title="", x_label_fontsize=10, y_label_fontsize=11, tick_size=10)
    ax_b.tick_params(axis="x", labelsize=9.5)

    # b) GCN learning curve from the first Tg random split. The checkpoint retains
    # the exact losses used in PolyNet's own learning-curve PNG.
    model_path = path / "ml_results" / "models" / "GCN_1.pt"
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    epochs = np.arange(1, len(model.losses[0]) + 1)
    for losses, label, colour in zip(
        model.losses, ("Training", "Validation", "Test"),
        (REP_COLOURS["morgan"], REP_COLOURS["rdkit"], REP_COLOURS["polymetrix"]),
    ):
        ax_c.plot(epochs, losses, color=colour, linewidth=1.8, label=label)
    ax_c.set(xlim=(1, len(epochs)), xlabel="Epoch", ylabel="Loss (standardised Tg)")
    ax_c.tick_params(labelsize=10)
    ax_c.xaxis.label.set_size(11)
    ax_c.yaxis.label.set_size(11)
    ax_c.grid(alpha=0.55)
    ax_c.legend(title="GCN, split 1", ncol=1, loc="upper right", fontsize=10, title_fontsize=10,
                frameon=True, facecolor="white", edgecolor="#d0d0d0")

    # d) pairwise p-values of the same MAE distributions (Nadeau-Bengio, Holm correction)
    p, names = corrected_pvalues(mae, name)
    with drawn_on(fig, ax_d):
        plot_pvalue_matrix(p, display, decimals=3, title="", x_label_fontsize=10, y_label_fontsize=10, tick_size=10)
    # The upper triangle and diagonal are masked, so the first row and last column are empty: crop them
    n = len(display)
    ax_d.set_xlim(0, n - 1)
    ax_d.set_ylim(n, 1)
    ax_d.set_xticks(np.arange(n - 1) + 0.5, display[:-1], fontsize=10, rotation=45, ha="right")
    ax_d.set_yticks(np.arange(1, n) + 0.5, display[1:], fontsize=10, rotation=0)
    ax_d.tick_params(length=0)

    for ax, letter in ((ax_a, "a"), (ax_c, "b"), (ax_b, "c")):
        ax.text(-0.12, 1.04, letter, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")
    ax_d.text(-0.12, 1.04, "d", transform=ax_d.transAxes, fontsize=15, fontweight="bold", va="bottom")
    save(fig, "fig4_evaluation_outputs")


# --- Explainability outputs: PolyNet's explanation plots ---------------------------
# The explanations computed by `polynet run configs/snr_explain.yaml` are re-drawn from
# PolyNet's saved results (the same re-rendering the GUI offers on the Analyse Results page),
# at the size they have in the figure.

EXPLAIN_EXPERIMENT = "snr_explain"
EXPLAIN_SAMPLE = "365"  # polymer explained locally (local_explain_* in the config)
EXPLAIN_NEG, EXPLAIN_POS = "#40bcde", "#e64747"  # PolyNet's default attribution colours
DPI = 300


def rasterise(fig: plt.Figure, width: float | None = None, height: float | None = None, font_scale: float = 1.0,
              tight: bool = True) -> np.ndarray:
    """Draw a PolyNet figure at a given size (optionally scaling its text) and return it as an image."""
    from io import BytesIO

    if width is not None:
        fig.set_size_inches(width, height)
    for text in fig.findobj(matplotlib.text.Text):
        text.set_fontsize(text.get_fontsize() * font_scale)
    if tight:
        try:
            fig.tight_layout()
        except Exception:  # noqa: BLE001 - some native plots (colour bars) are not tight-layout friendly
            pass
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return plt.imread(buffer, format="png")[..., :3]


def trimmed(img: np.ndarray, pad: int = 8) -> np.ndarray:
    """Image without its white margins."""
    ink = np.where((img < 0.98).any(axis=2))
    top, bottom, left, right = ink[0].min(), ink[0].max(), ink[1].min(), ink[1].max()
    return img[max(top - pad, 0): bottom + pad, max(left - pad, 0): right + pad]


class Canvas:
    """Figure laid out in inches: images are placed at their physical size."""

    def __init__(self, width: float, height: float):
        self.fig = plt.figure(figsize=(width, height))
        self.width, self.height = width, height

    def axes(self, x: float, y: float, w: float, h: float):
        """Axes with its lower-left corner at (x, y) inches from the figure's lower-left."""
        return self.fig.add_axes([x / self.width, y / self.height, w / self.width, h / self.height])

    def image(self, img: np.ndarray, x: float, y: float, w: float | None = None):
        """Place an image with its top-left corner at (x, top - y); width ``w`` or its native size."""
        w = w if w is not None else img.shape[1] / DPI
        h = w * img.shape[0] / img.shape[1]
        ax = self.axes(x, self.height - y - h, w, h)
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")
        return ax, h

    def letter(self, letter: str, x: float, y: float) -> None:
        self.fig.text(x / self.width, 1 - y / self.height, letter, fontsize=13, fontweight="bold", va="top")


def set_fonts(fig: plt.Figure, tick: float, label: float, title: float, ytick: float | None = None) -> None:
    """Explicit text sizes (pt) on every axes of a PolyNet/shap figure, including colour bars."""
    for ax in fig.axes:
        ax.tick_params(axis="x", labelsize=tick)
        ax.tick_params(axis="y", labelsize=ytick or tick)
        ax.xaxis.label.set_size(label)
        ax.yaxis.label.set_size(label)
        ax.title.set_size(title)


def molecule_tiles(img: np.ndarray) -> list[np.ndarray]:
    """Per-monomer images of a PolyNet local-explanation heatmap (its colour bar is dropped)."""
    ink = (img < 0.98).any(axis=2)
    columns = np.where(ink.any(axis=0))[0]
    molecules = img[:, : columns[np.where(np.diff(columns) > 60)[0][-1]] + 1]  # left of the colour bar
    ink = (molecules < 0.98).any(axis=2)
    tiles = []
    rows = np.where(ink.any(axis=1))[0]
    for band in np.split(rows, np.where(np.diff(rows) > 40)[0] + 1):
        strip = molecules[band.min(): band.max() + 1]
        cols = np.where((strip < 0.98).any(axis=(0, 2)))[0]
        for group in np.split(cols, np.where(np.diff(cols) > 60)[0] + 1):
            tiles.append(trimmed(strip[:, group.min(): group.max() + 1], pad=6))
    return tiles


def fragment_structures(table: pd.DataFrame, tag_colors: dict) -> np.ndarray:
    """PolyNet's fragment structure figure (F tag under each structure), as the GUI exports it.

    Fragments are fragments of a polymer, so their open bonds are left open: atoms get no
    implicit hydrogens (the GUI fills them, drawing the fragment "O" as water).
    """
    from unittest.mock import patch

    from polynet.explainability import fragment_figures
    from polynet.explainability.fragment_figures import FragmentGridOptions, fragment_structure_png

    original = fragment_figures._fragment_molecule

    def open_valences(fragment):
        mol = original(fragment)
        for atom in mol.GetAtoms():
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
        return mol

    options = FragmentGridOptions(columns=5, mol_width_mm=34, mol_height_mm=21, horizontal_gap_mm=0.5,
                                  vertical_gap_mm=0.5, atom_font_pt=8, tag_font_pt=10, bond_length_mm=4.5)
    with patch.object(fragment_figures, "_fragment_molecule", open_valences):
        png = fragment_structure_png(table, options, DPI, tag_colors)
    from io import BytesIO

    return trimmed(plt.imread(BytesIO(png), format="png")[..., :3])


def figS_fragments() -> None:
    """The twelve fragments F1–F12 of fig10_explainability b: structure, tag, mean attribution ± s.e.m. and
    number of occurrences (the table written by fig4_explainability)."""
    file = OUT / "fig10_fragment_tags.csv"
    if not file.exists():
        return
    from io import BytesIO

    from rdkit.Chem.Draw import rdMolDraw2D

    table = pd.read_csv(file)
    columns = 4
    rows = int(np.ceil(len(table) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(7.2, 5.4), gridspec_kw={"hspace": 0.5, "wspace": 0.04})
    for ax in axes.ravel():
        ax.axis("off")
    for ax, row in zip(axes.ravel(), table.itertuples()):
        mol = Chem.MolFromSmiles(row.fragment)
        for atom in mol.GetAtoms():  # fragments of a chain: open valences stay open (no implicit hydrogens)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
        drawer = rdMolDraw2D.MolDraw2DCairo(1500, 800)  # same scale for every fragment: bond length is fixed
        options = drawer.drawOptions()
        options.fixedBondLength = 112
        options.bondLineWidth = 8
        options.baseFontSize = 1.5
        options.padding = 0.02
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        ax.imshow(plt.imread(BytesIO(drawer.GetDrawingText()), format="png")[..., :3], interpolation="lanczos")
        colour = POS if row.attr > 0 else NEG
        ax.set_title(row.tag, fontsize=16, fontweight="bold", color=colour, pad=2)
        ax.text(0.5, 0.0, f"{row.attr:+.2f} ± {row.se:.2f}\nn = {row.n}", transform=ax.transAxes, ha="center", va="top",
                fontsize=11, color=INK, linespacing=1.2)
    save(fig, "figS_fragments")


def fig_explain_gnn() -> None:
    """GNN explanations of PolyNet (chemistry masking on BRICS fragments): global and local."""
    from polynet.explainability.explain import render_cached_global_attribution
    from polynet.explainability.fragment_figures import fragment_label_table
    from polynet.explainability.visualization import (
        attribution_fragment_colors,
        get_cmap,
        ordered_attribution_fragments,
        plot_attribution_distribution,
    )

    folder = RESULTS / EXPLAIN_EXPERIMENT / "explanations"
    if not (folder / "explanation.json").exists():
        return
    cache = json.loads((folder / "explanation.json").read_text())
    cache.pop("_masking_cache_version", None)
    model = "GCN_1"  # the explained model: GCN of split 1
    test_ids = list(cache["GCN"]["1"])
    top_n = 10
    attributions = render_cached_global_attribution(cache, [model], test_ids, top_n=top_n).attribution_dict
    plt.close("all")

    # Global explanation, rows tagged F1... (PolyNet's stable tags); structures go in panel c
    labels = fragment_label_table(attributions)
    ridge_fig = plot_attribution_distribution(
        attributions, figsize=(4.3, 4.8), neg_color=EXPLAIN_NEG, pos_color=EXPLAIN_POS, top_n=top_n,
        fragment_labels=dict(zip(labels["Fragment"], labels["Tag"])))
    for text in ridge_fig.findobj(matplotlib.text.Text):
        if text.get_fontweight() == "bold":  # fragment tags
            text.set_fontsize(10)
    ridge = trimmed(rasterise(ridge_fig, font_scale=0.9))

    # Structure key, in the order of the distributions and with their colours
    shown = ordered_attribution_fragments(attributions, top_n)
    key = labels.set_index("Fragment").loc[shown].reset_index()[["Tag", "SMARTS", "Fragment"]]
    colours = attribution_fragment_colors(attributions, "ridge", top_n, EXPLAIN_NEG, EXPLAIN_POS)
    structures = fragment_structures(key, colours)

    # Local explanation of one copolymer: a tile per monomer with its molar fraction
    tiles = molecule_tiles(plt.imread(folder / f"{EXPLAIN_SAMPLE}_heatmap.png")[..., :3])
    data = pd.read_csv(ROOT / "datasets" / "snr_train.csv", dtype={"ID": str}).set_index("ID").loc[EXPLAIN_SAMPLE]
    fractions = [data[f"ratio_{i}"] for i in range(1, 7) if data[f"ratio_{i}"] > 0]

    canvas = Canvas(7.2, 7.3)
    canvas.letter("a", 0.05, 0.1)
    canvas.image(ridge, 0.05, 0.3, w=ridge.shape[1] / DPI)
    canvas.letter("b", 4.35, 0.1)
    top, tile_w, gap, bottom = 0.3, 2.0, 0.05, 5.0
    tile_h = (bottom - top - gap * (len(tiles) - 1)) / len(tiles)
    for tile, fraction in zip(tiles, fractions):
        w = min(tile_w, tile_h * tile.shape[1] / tile.shape[0])
        ax, h = canvas.image(tile, 4.5 + (tile_w - w) / 2, top + (tile_h - w * tile.shape[0] / tile.shape[1]) / 2, w=w)
        ax.text(-0.02, 0.95, f"{fraction:.0%}", transform=ax.transAxes, fontsize=9, va="top", ha="right", color=INK)
        top += tile_h + gap
    colour = canvas.axes(6.75, 1.4, 0.14, 2.3)
    colour.imshow(np.linspace(1, -1, 256)[:, None], aspect="auto", cmap=get_cmap(EXPLAIN_NEG, EXPLAIN_POS),
                  extent=[0, 1, -1, 1], vmin=-1, vmax=1)
    colour.set_xticks([])
    colour.yaxis.tick_right()
    colour.set_yticks([-1, -0.5, 0, 0.5, 1])
    colour.set_ylabel("Attribution", fontsize=9)
    colour.yaxis.set_label_position("left")
    colour.tick_params(labelsize=8)

    canvas.letter("c", 0.05, 5.15)
    canvas.image(structures, 0.1, 5.4, w=min(7.0, structures.shape[1] / DPI))
    save(canvas.fig, "fig5_explain_gnn")


def tml_cache() -> tuple[dict, dict, list[str]]:
    root = RESULTS / EXPLAIN_EXPERIMENT
    shap_values = pd.read_csv(root / "explanations" / "shap_rdkit.csv", dtype={"sample_id": str})
    cache = {"rdkit": shap_values.drop(columns="shap_cache_version", errors="ignore")}
    descriptors = pd.read_csv(root / "representation" / "Descriptors" / "rdkit.csv", index_col=0)
    descriptors.index = descriptors.index.astype(str)
    return cache, {"rdkit": descriptors}, sorted(cache["rdkit"]["sample_id"].unique())


def fig_explain_tml() -> None:
    """SHAP explanations of PolyNet for a traditional ML model: global and local."""
    from polynet.config.enums import ProblemType, ShapGlobalPlotType
    from polynet.explainability.shap_explain import (
        render_cached_global_shap_attribution,
        render_cached_local_shap_attribution,
    )

    if not (RESULTS / EXPLAIN_EXPERIMENT / "explanations" / "shap_rdkit.csv").exists():
        return
    cache, descriptors, test_ids = tml_cache()
    model = ["random_forest-rdkit_1"]  # the explained model: random forest on RDKit descriptors, split 1
    global_fig = render_cached_global_shap_attribution(
        cache, model, descriptors, test_ids, ProblemType.Regression, neg_color=EXPLAIN_NEG, pos_color=EXPLAIN_POS,
        top_n=8, plot_type=ShapGlobalPlotType.Beeswarm)["rdkit"].figure
    local_fig = render_cached_local_shap_attribution(
        cache, model, descriptors, [EXPLAIN_SAMPLE], ProblemType.Regression, neg_color=EXPLAIN_NEG,
        pos_color=EXPLAIN_POS, max_display=9)["rdkit"][0].figure  # eight features plus the aggregate remainder
    glob = trimmed(rasterise(global_fig, 3.9, 4.1, font_scale=0.65))
    local = trimmed(rasterise(local_fig, 3.9, 4.1, font_scale=0.65))

    canvas = Canvas(7.2, 4.2)
    canvas.letter("a", 0.05, 0.05)
    canvas.image(glob, 0.05, 0.3)
    canvas.letter("b", 3.7, 0.05)
    canvas.image(local, 3.75, 0.3)
    save(canvas.fig, "fig6_explain_tml")


def figS_tg_vs_size_fsp3() -> None:
    """Measured Tg of the Tg training polymers vs the total number of atoms and the fraction of sp3
    carbons (Fsp3) of the repeat unit, and how the two flexibility descriptors relate (rotatable
    bonds per heavy atom vs Fsp3). Hexagonal-bin densities on a log scale; the orange line is the
    median of the y variable per decile of the x variable."""
    file = ROOT / "datasets" / "tg_train.csv"
    if not file.exists():
        return
    data = pd.read_csv(file)
    smiles = data["PSMILES"]
    data["atoms"] = smiles.map(total_atoms)
    data["fsp3"] = smiles.map(fraction_csp3)
    data["rot_per"] = smiles.map(rotatable_bonds) / smiles.map(heavy_atoms)
    tg = "Tg(K)"

    def decile_curve(x, y):
        cut = pd.cut(x, np.unique(np.quantile(x, np.linspace(0, 1, 11))), include_lowest=True)
        m = pd.DataFrame({"x": x, "y": y, "bin": cut}).groupby("bin", observed=True).agg(x=("x", "median"), y=("y", "median"))
        return m["x"].to_numpy(), m["y"].to_numpy()

    def robust_sd(v):
        return 1.4826 * np.median(np.abs(v - np.median(v)))

    # Polymers rich in sp3 carbon (Fsp3 >= 0.7) that are off the median line in both b and c: a higher
    # Tg than expected for their Fsp3 (b) and fewer rotatable bonds than expected (c), i.e. rigid
    # saturated units such as bicyclic and cage rings. Off the line = beyond 1.5 robust SD (MAD).
    residual_tg = data[tg] - np.interp(data["fsp3"], *decile_curve(data["fsp3"], data[tg]))
    residual_rot = data["rot_per"] - np.interp(data["fsp3"], *decile_curve(data["fsp3"], data["rot_per"]))
    rich = data["fsp3"] >= 0.7
    data["shared"] = rich & (residual_tg > 1.5 * robust_sd(residual_tg[rich])) & (residual_rot < -1.5 * robust_sd(residual_rot[rich]))
    shared_table = data.loc[data["shared"], ["ID", "PSMILES", tg, "fsp3", "rot_per"]].assign(
        tg_above_median_line=residual_tg[data["shared"]], rot_per_below_median_line=-residual_rot[data["shared"]],
        aliphatic_rings=[rdMolDescriptors.CalcNumAliphaticRings(Chem.MolFromSmiles(m)) for m in data.loc[data["shared"], "PSMILES"]],
    ).sort_values("tg_above_median_line", ascending=False)
    shared_table.to_csv(ROOT / "analysis" / "tg_high_fsp3_shared_outliers.csv", index=False)  # the purple points
    panels = [("atoms", tg, "total atoms in the repeat unit\n(including hydrogens)", "measured Tg (K)"),
              ("fsp3", tg, "fraction of sp3 carbons (Fsp3)\nof the repeat unit", "measured Tg (K)"),
              ("fsp3", "rot_per", "fraction of sp3 carbons (Fsp3)\nof the repeat unit", "rotatable bonds per heavy atom\nof the repeat unit")]
    with plt.rc_context({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12.5}):
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.2), gridspec_kw={"wspace": 0.62, "bottom": 0.27, "top": 0.95, "left": 0.065, "right": 0.985})
        for ax, (xcol, ycol, xlabel, ylabel), letter in zip(axes, panels, "abc"):
            d = data.dropna(subset=[xcol, ycol])
            x, y = d[xcol], d[ycol]
            xmax = np.quantile(x, 0.995)  # the display range leaves out the 0.5 % most extreme polymers
            ymax = np.quantile(y, 0.995) if ycol == "rot_per" else y.max()  # Tg is shown in full
            hb = ax.hexbin(x, y, gridsize=34, extent=(x.min(), xmax, y.min(), ymax), cmap="Blues", bins="log", mincnt=1,
                           linewidths=0.1, edgecolors="white", zorder=2)
            cut = pd.cut(x, np.unique(np.quantile(x, np.linspace(0, 1, 11))), include_lowest=True)
            median = pd.DataFrame({"x": x, "y": y, "bin": cut}).groupby("bin", observed=True).agg(x=("x", "median"), y=("y", "median"))
            ax.plot(median["x"], median["y"], color=NEW, lw=1.8, marker="o", ms=4, zorder=4, label="median per decile")
            ax.set_xlim(x.min() - 0.02 * (xmax - x.min()), xmax)
            ax.set_ylim(y.min() - 0.02 * (ymax - y.min()), ymax)
            if letter != "a":
                shared = d[d["shared"]]
                ax.scatter(shared[xcol], shared[ycol], s=26, color=DIST_STYLE["Euclidean"][0], ec="white", lw=0.4, zorder=5,
                           label=f"off the line in b, c (n = {int(data['shared'].sum())})")
            res = spearmanr(x, y)
            p_text = "p < 1e-100" if res.pvalue < 1e-100 else f"p = {res.pvalue:.0e}"
            right = letter != "c"  # in c the dense band runs to the top right
            ax.text(0.97 if right else 0.03, 0.97, f"ρ = {res.statistic:+.2f}\n{p_text}\nn = {len(d)} polymers", transform=ax.transAxes,
                    ha="right" if right else "left", va="top", fontsize=13,
                    bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.85}, zorder=6)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=17, fontweight="bold", va="bottom")
            cb = fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.02, aspect=22)
            cb.set_label("polymers per bin", fontsize=13)
            cb.ax.tick_params(labelsize=12)
        handles = [h for h, _ in zip(*axes[2].get_legend_handles_labels())]
        labels = axes[2].get_legend_handles_labels()[1]
        fig.legend(handles, labels, frameon=False, loc="lower center", ncols=2, bbox_to_anchor=(0.5, 0.0))
    save(fig, "figS13_tg_vs_size_fsp3")


def figS_shared_outlier_structures(n_sample: int = 15, seed: int = 0) -> None:
    """Repeat units of a random sample of the polymers coloured purple in ``figS13_tg_vs_size_fsp3``
    (Fsp3 >= 0.7 and off the median line in both b and c; list in ``analysis/tg_high_fsp3_shared_outliers.csv``).

    ACS style: structures drawn with RDKit's ACS 1996 settings (the same bond length in every tile),
    double-column width (7 in) and 8 pt Arial text.
    """
    from rdkit.Chem import Draw, rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    file = ROOT / "analysis" / "tg_high_fsp3_shared_outliers.csv"
    if not file.exists():
        return  # written by figS_tg_vs_size_fsp3
    shared = pd.read_csv(file)
    # Keep the original ten examples in the first two rows; append one new row
    # sampled from the remaining outliers without duplicating a repeat unit.
    first = shared.sample(min(10, n_sample), random_state=seed)
    additional = (shared.drop(first.index).sample(min(10, len(shared) - len(first)), random_state=seed + 1)
                  .sort_values("Tg(K)", ascending=False).head(n_sample - len(first)))
    sample = pd.concat([first.sort_values("Tg(K)", ascending=False),
                        additional], ignore_index=True)
    sample.to_csv(ROOT / "analysis" / "tg_high_fsp3_shared_outliers_sample.csv", index=False)

    dpi = 300
    tile_w, tile_h = 1.4, 1.4  # inches; 5 columns = 7 in, the ACS double-column width
    text_pt = 8

    def draw(psmiles: str) -> np.ndarray:
        """ACS 1996 drawing at ``dpi``: atom labels are ``text_pt`` and bonds 14.4 pt long; the bond length is
        reduced only when the structure would not fit its tile, so the labels are the same size everywhere."""
        mol = Chem.MolFromSmiles(psmiles)
        rdDepictor.Compute2DCoords(mol)
        mean_bond = Draw.MeanBondLength(mol)
        xy = mol.GetConformer().GetPositions()
        extent = xy.max(axis=0) - xy.min(axis=0)  # in bond-length units of the depiction
        acs_bond_px = 14.4 / 72 * dpi
        fit = min((tile_w * dpi * 0.92) / max(extent[0], 1e-6), (tile_h * dpi * 0.92) / max(extent[1], 1e-6))
        scaling = min(acs_bond_px / mean_bond, fit)
        drawer = rdMolDraw2D.MolDraw2DCairo(-1, -1)  # canvas sized to the molecule
        opts = drawer.drawOptions()
        rdMolDraw2D.SetACS1996Mode(opts, mean_bond)
        opts.scalingFactor = scaling
        opts.fixedBondLength = scaling * mean_bond  # pixels per bond
        opts.fixedFontSize = int(round(text_pt / 72 * dpi))
        opts.bondLineWidth = 0.6 / 72 * dpi
        opts.setBackgroundColour((1, 1, 1))
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return plt.imread(io.BytesIO(drawer.GetDrawingText()))

    images = [draw(m) for m in sample["PSMILES"]]
    ncols, nrows = 5, -(-n_sample // 5)
    with plt.rc_context({"font.size": 8, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(tile_w * ncols, (tile_h + 0.62) * nrows))
        for ax, img, (_, row), k in zip(axes.ravel(), images, sample.iterrows(), range(n_sample)):
            w, h = img.shape[1] / dpi, img.shape[0] / dpi  # inches: every image is shown at its drawn size
            ax.imshow(img, extent=(-w / 2, w / 2, -h / 2, h / 2), interpolation="lanczos")
            ax.set_xlim(-tile_w / 2, tile_w / 2)
            ax.set_ylim(-tile_h / 2, tile_h / 2)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.text(0.5, 0.0, f"ID {row['ID']}, Tg = {row['Tg(K)']:.0f} K\nFsp3 = {row['fsp3']:.2f}\nRot./heavy = {row['rot_per']:.2f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8, linespacing=1.3)
            ax.text(0.0, 1.0, str(k + 1), transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold")
        for ax in axes.ravel()[n_sample:]:
            ax.axis("off")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.14, hspace=0.5, wspace=0.0)
        save(fig, "figS14_shared_outlier_structures")


def figS_attribution_vs_flexibility() -> None:
    """Mean GCN attribution of the Tg fragments against several descriptors related to flexibility,
    in the style of fig10_explainability c. Descriptors: ``fragment_descriptors.flexibility_descriptors``
    plus the number of rings and the rotatable bonds (raw and per heavy atom). Uncorrected p-values."""
    table_file = ROOT / "analysis" / "tg_random_fragment_descriptors.csv"  # written by analyse_results.py
    if not table_file.exists():
        return
    f = pd.read_csv(table_file)
    if "kier_flexibility" not in f:
        return  # table from an older run: rerun analyse_results.py
    styles = {"acyclic": (REP_COLOURS["graph"], "o"), "aliphatic ring": (DIST_STYLE["Euclidean"][0], "D"),
              "aromatic": (DIST_STYLE["Ruzicka"][0], "^")}  # as in fig10_explainability c
    f["kind"] = np.where(f["aromatic"], "aromatic", np.where(f["rings"] > 0, "aliphatic ring", "acyclic"))
    panels = [("fsp3", "fraction of sp3 carbons (Fsp3)"), ("rings", "rings in the fragment"),
              ("ring_atom_frac", "fraction of heavy atoms in rings"), ("rigid_bond_frac", "fraction of bonds that cannot rotate\n(ring, double, triple, aromatic)"),
              ("sp3_atom_frac", "fraction of sp3 heavy atoms\n(any element)"), ("conjugated_bond_frac", "fraction of conjugated bonds"),
              ("kier_flexibility", "Kier flexibility index"), ("rot", "rotatable bonds"),
              ("rot_per_heavy", "rotatable bonds per heavy atom\n(as in Figure 10c)")]
    top = f.loc[f["attribution"].idxmax()]  # F1
    rng = np.random.default_rng(5)

    def free_corner(ax, x, y):
        """Corner of the axes with the fewest points, for the statistics text."""
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        fx, fy = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
        boxes = {"tl": (fx < 0.4) & (fy > 0.72), "tr": (fx > 0.6) & (fy > 0.72), "bl": (fx < 0.4) & (fy < 0.28), "br": (fx > 0.6) & (fy < 0.28)}
        return min(boxes, key=lambda k: boxes[k].sum())

    with plt.rc_context({"font.size": 13, "axes.labelsize": 13.5, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 14}):
        fig, axes = plt.subplots(3, 3, figsize=(13.6, 13.2), gridspec_kw={"wspace": 0.3, "hspace": 0.5})
        for ax, (col, label), letter in zip(axes.ravel(), panels, "abcdefghi"):
            spread = 0.012 * (f[col].max() - f[col].min())
            for kind, (colour, marker) in styles.items():
                d = f[f["kind"] == kind]
                ax.scatter(d[col] + rng.normal(0, spread, len(d)), d["attribution"], s=np.clip(30 + 10 * np.sqrt(d["n"]), 30, 260), color=colour,
                           marker=marker, ec="white", lw=0.5, alpha=0.9, label=kind, zorder=3)
            fit = np.polyfit(f[col], f["attribution"], 1)
            xs = np.linspace(f[col].min(), f[col].max(), 50)
            ax.plot(xs, np.polyval(fit, xs), color=MUTED, ls="--", lw=1, zorder=2)
            ax.axhline(0, color=GRID, lw=0.8, zorder=0)
            ax.annotate("F1", (top[col], top["attribution"]), xytext=(-7 if top[col] > f[col].median() else 7, 0), textcoords="offset points",
                        fontsize=13, fontweight="bold", va="center", ha="right" if top[col] > f[col].median() else "left", color=INK)
            res = spearmanr(f[col], f["attribution"])
            corner = free_corner(ax, f[col].to_numpy(), f["attribution"].to_numpy())
            ax.text(0.04 if corner[1] == "l" else 0.96, 0.96 if corner[0] == "t" else 0.04, f"ρ = {res.statistic:+.2f}\np = {res.pvalue:.0e}",
                    transform=ax.transAxes, ha="left" if corner[1] == "l" else "right", va="top" if corner[0] == "t" else "bottom", fontsize=13)
            ax.set_xlabel(label)
            ax.set_ylabel("mean attribution (scaled Tg)" if letter in "adg" else "")
            ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=18, fontweight="bold")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles[:3], labels[:3], frameon=False, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 0.955), markerscale=1.4, handletextpad=0.3)
    save(fig, "figS12_attribution_vs_flexibility")


def FigS1_GNNGlobalExplanations() -> None:
    """The global GNN explanation of fig5_explain_gnn a (ridge) with the other two plot types of the
    PolyNet GUI, bar (mean ± 95 % CI) and strip (individual scores and mean), plus a key of the
    corresponding BRICS fragment substructures.

    Both plots are made the way the Analyse Results page makes them: ``render_cached_global_attribution``
    on the saved explanation, "F tags" labels taken from the whole saved analysis, the default colours,
    per-model normalisation, 10 + 10 fragments and black tags (the GUI's default "Custom colour").
    Changes for the paper: the plots are drawn side by side at the size they have on a page of width
    7.2 in (text 11-13.5 pt), both share the x-axis label (they show the same quantity) and the long
    title of the strip plot is shortened.
    """
    from polynet.config.enums import AttributionPlotType, FragmentationMethod, ImportanceNormalisationMethod
    from polynet.explainability.explain import render_cached_global_attribution
    from polynet.explainability.fragment_figures import fragment_label_table
    from polynet.explainability.masking import fragment_attributions_to_distribution
    from polynet.explainability.visualization import ordered_attribution_fragments

    file = RESULTS / EXPLAIN_EXPERIMENT / "explanations" / "explanation.json"
    if not file.exists():
        return
    cache = json.loads(file.read_text())
    cache.pop("_masking_cache_version", None)
    model = ["GCN_1"]  # the explained model: GCN of split 1, as in fig5_explain_gnn
    test_ids = list(cache["GCN"]["1"])
    scores = fragment_attributions_to_distribution(cache, model, None, FragmentationMethod.BRICS, ImportanceNormalisationMethod.NoNormalisation)
    tags = fragment_label_table(scores)
    labels = dict(zip(tags["Fragment"], tags["Tag"]))
    images = []
    plotted_scores = None
    for plot_type in (AttributionPlotType.Bar, AttributionPlotType.Strip):
        result = render_cached_global_attribution(
            cache, model, test_ids, neg_color="#40bcde", pos_color="#e64747",
            normalisation_type=ImportanceNormalisationMethod.PerModel, fragmentation_approach=FragmentationMethod.BRICS,
            target_class=None, top_n=10, plot_type=plot_type, fragment_labels=labels, fragment_label_color="#000000",
            match_fragment_label_colors=False, observation_count_position=None)
        plotted_scores = result.attribution_dict
        axis = result.figure.axes[0]
        axis.set_xlabel("Attribution (Y − Y$_{masked}$)")
        if plot_type == AttributionPlotType.Strip:  # the GUI title is wider than the plot at this size
            axis.set_title("Scores and mean (diamond)", pad=10)
        else:
            axis.set_title("Fragment Mean Attribution", pad=10)
        set_fonts(result.figure, tick=11, label=12.5, title=13.5, ytick=12.5)  # text sizes on the page, in pt
        with plt.rc_context({"mathtext.default": "regular"}):  # subscript in the text font
            images.append(trimmed(rasterise(result.figure, width=3.45 if plot_type == AttributionPlotType.Bar else 4.0,
                                            height=4.6, font_scale=1.0)))
    shown = ordered_attribution_fragments(plotted_scores, top_n=10)
    key = tags.set_index("Fragment").loc[shown].reset_index()[["Tag", "SMARTS", "Fragment"]]
    structures = fragment_structures(key, {})
    gap, left = 0.15, 0.1
    width = left + images[0].shape[1] / DPI + gap + images[1].shape[1] / DPI + 0.05
    chart_height = max(i.shape[0] for i in images) / DPI + 0.4
    canvas = Canvas(width, chart_height + 2.45)
    x = left
    for letter, img in zip("ab", images):
        canvas.letter(letter, x - 0.05, 0.05)
        canvas.image(img, x, 0.35)
        x += img.shape[1] / DPI + gap
    canvas.letter("c", 0.05, chart_height + 0.05)
    canvas.image(structures, (width - structures.shape[1] / DPI) / 2, chart_height + 0.35)
    save(canvas.fig, "FigS1_GNNGlobalExplanations")


def FigS2_TMLGlobalExplanations() -> None:
    """The global SHAP explanation of fig6_explain_tml a (beeswarm) with the other two plot types of
    the PolyNet GUI, bar (mean |SHAP|) and violin (per-feature distribution).

    Made as the Explain page makes them: ``render_cached_global_shap_attribution`` on the saved SHAP
    values of the random forest on RDKit descriptors (split 1, test polymers), default colours,
    per-model normalisation and the 5 most important features. For the paper the plots are drawn at the
    size they have on the page (text 11-13 pt) and the long x label of the bar plot is shortened.
    """
    from polynet.config.enums import ProblemType, ShapGlobalPlotType
    from polynet.explainability.shap_explain import render_cached_global_shap_attribution

    if not (RESULTS / EXPLAIN_EXPERIMENT / "explanations" / "shap_rdkit.csv").exists():
        return
    cache, descriptors, test_ids = tml_cache()
    model = ["random_forest-rdkit_1"]
    images = []
    for plot_type, width in ((ShapGlobalPlotType.Bar, 3.2), (ShapGlobalPlotType.Violin, 4.0)):
        figure = render_cached_global_shap_attribution(
            cache, model, descriptors, test_ids, ProblemType.Regression, neg_color=EXPLAIN_NEG, pos_color=EXPLAIN_POS,
            top_n=5, plot_type=plot_type)["rdkit"].figure
        figure.axes[0].set_xlabel("Mean |SHAP value|" if plot_type == ShapGlobalPlotType.Bar else "SHAP value")
        if plot_type == ShapGlobalPlotType.Bar:
            figure.axes[0].set_title("Feature importance", pad=10)
        else:
            figure.axes[0].set_title("SHAP value distribution", pad=10)
            figure.axes[1].set_ylabel("Feature value")
        set_fonts(figure, tick=11, label=12.5, title=13.5, ytick=11)
        images.append(trimmed(rasterise(figure, width=width, height=3.5, font_scale=1.0)))
    gap, left = 0.1, 0.1
    canvas = Canvas(left + images[0].shape[1] / DPI + gap + images[1].shape[1] / DPI + 0.05, max(i.shape[0] for i in images) / DPI + 0.4)
    x = left
    for letter, img in zip("ab", images):
        canvas.letter(letter, x - 0.05, 0.05)
        canvas.image(img, x, 0.35)
        x += img.shape[1] / DPI + gap
    save(canvas.fig, "FigS2_TMLGlobalExplanations")


def FigS3_TMLLocalExplanations() -> None:
    """The local SHAP explanation of fig6_explain_tml b (waterfall) with the other two plot types of the
    PolyNet GUI, force and bar, for the same polymer (365) and model.

    Made as the Explain page makes them: ``render_cached_local_shap_attribution`` with
    ``local_plot_type`` "force" and "bar", default colours, per-model normalisation and 5 features
    (the force plot labels all the features that matter, whatever the limit). For the paper the plots are drawn at their page size (text 10-13 pt);
    in the force plot, the feature values are rounded to three decimals (as in the bar plot) and the
    feature labels are rotated by 90 degrees (the ``text_rotation`` option of ``shap.plots.force``),
    because at the width of a page the horizontal labels overlap.
    """
    import re

    from polynet.config.enums import ProblemType
    from polynet.explainability.shap_explain import render_cached_local_shap_attribution

    if not (RESULTS / EXPLAIN_EXPERIMENT / "explanations" / "shap_rdkit.csv").exists():
        return
    cache, descriptors, _ = tml_cache()
    model = ["random_forest-rdkit_1"]

    def local(plot_type: str) -> plt.Figure:
        return render_cached_local_shap_attribution(
            cache, model, descriptors, [EXPLAIN_SAMPLE], ProblemType.Regression, neg_color=EXPLAIN_NEG,
            pos_color=EXPLAIN_POS, local_plot_type=plot_type, max_display=5)["rdkit"][0].figure

    force = local("force")
    axis = force.axes[0]
    for text in axis.texts:
        if " = " in text.get_text():  # feature label: 17-digit value -> three decimals, rotated
            text.set_text(re.sub(r"-?\d+\.\d{4,}", lambda m: f"{float(m.group(0)):.3f}", text.get_text()))
            text.set_rotation(90)
            text.set_ha("center")
            text.set_va("top")
            text.set_clip_on(False)
            if text.get_color() == axis.texts[0].get_color():  # the label of the first, "lowering" feature (right of the bar)
                text.set_x(text.get_position()[0] + 0.06)
            elif text.get_position()[0] > 1.0:  # the large red label next to it, on the left
                text.set_x(text.get_position()[0] - 0.04)
        elif text.get_text() in ("higher", "lower"):  # keep the arrow between the two words
            text.set_x(text.get_position()[0] + (-0.07 if text.get_text() == "higher" else 0.07))
    axis.set_ylim(-1.05, 0.15)  # room under the bar for the rotated labels (the labels above it are outside the axes)
    axis.set_position([0.055, 0.02, 0.905, 0.72])  # taller axes: the strip above them (bar, f(x), title) stays as is
    force_image = trimmed(rasterise(force, width=7.2, height=3.6, font_scale=0.85, tight=False))
    bar = local("bar")
    bar_image = trimmed(rasterise(bar, width=6.6, height=3.3, font_scale=0.85))
    canvas = Canvas(7.3, force_image.shape[0] / DPI + bar_image.shape[0] / DPI + 0.95)
    canvas.letter("a", 0.05, 0.05)
    canvas.image(force_image, 0.1, 0.35)
    y = 0.35 + force_image.shape[0] / DPI + 0.3
    canvas.letter("b", 0.05, y - 0.3)
    canvas.image(bar_image, 0.3, y)
    save(canvas.fig, "FigS3_TMLLocalExplanations")


# --- Supplementary: p-value matrices (PolyNet's plot) ------------------------------


def pvalue_axes(ax, p: np.ndarray, labels: list[str], tick: float, annot: float) -> None:
    """PolyNet's p-value matrix drawn on ``ax`` with square cells; the masked first row and last column are cropped."""
    n = len(labels)
    with drawn_on(ax.figure, ax):
        plot_pvalue_matrix(p, labels, decimals=3, title="", x_label_fontsize=tick, y_label_fontsize=tick, tick_size=annot)
    ax.set_xlim(0, n - 1)
    ax.set_ylim(n, 1)
    ax.set_xticks(np.arange(n - 1) + 0.5, labels[:-1], fontsize=tick, rotation=45, ha="right")
    ax.set_yticks(np.arange(1, n) + 0.5, labels[1:], fontsize=tick, rotation=0)
    ax.set_aspect("equal")
    ax.tick_params(length=0)


def figS_pvalues() -> None:
    """Tg: a) random split, b) k-means split (Nadeau–Bengio on test MAE, Holm). SNR: see ``figS_pvalues_snr``."""
    for problem, title, size in (("tg", "Tg", (12.0, 6.6)),):
        names = [f"{problem}_random", f"{problem}_kmeans"]
        if not available(*names):
            continue
        fig, axes = plt.subplots(1, 2, figsize=size)
        for ax, name, letter, split in zip(axes, names, "ab", ("random", "k-means")):
            p, models = corrected_pvalues(per_split(name), name)
            pvalue_axes(ax, p, [model_label(m).replace(" (count)", "") for m in models], tick=12, annot=10.5)
        for ax, letter in zip(axes, "ab"):
            ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=17, fontweight="bold", va="bottom", ha="right")
        fig.tight_layout()
        save(fig, "figS10_pvalues_tg")


def figS_pvalues_snr() -> None:
    """The significance reported in fig11_ratio_ablation: Nadeau–Bengio on the test R² of the 10 random splits, Holm-corrected.
    a) the three molar-ratio encodings compared within each tree/linear model (the Holm family is the 3 pairs of a model);
    b) the four monomer-weighting strategies of the GCN (the family is the 6 pairs)."""
    enc = {k: v for k, v in ENCODINGS.items() if available(k)}
    gnn = {k: v for k, v in WEIGHTINGS.items() if available(f"snr_gnn_{k}")}
    if len(enc) < 3 or not gnn:
        return
    models = ["random_forest-morgan", "xgboost-morgan", "linear_regression-morgan",
              "random_forest-rdkit", "xgboost-rdkit", "linear_regression-rdkit"]
    comparisons = [("ratio-weighted vs\nratios as columns", "snr_random", "snr_ratio_features"),
                   ("ratio-weighted vs\nno ratios", "snr_random", "snr_ratio_none"),
                   ("ratios as columns vs\nno ratios", "snr_ratio_features", "snr_ratio_none")]
    r2 = {k: per_split(k, "r2") for k in enc}
    grid = np.empty((len(comparisons), len(models)))
    for j, m in enumerate(models):
        p, names = corrected_pvalues({k: r2[k][m] for k in enc}, "snr_random")
        for i, (_, a, b) in enumerate(comparisons):
            grid[i, j] = p[names.index(a), names.index(b)]
    notes = np.array([[("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "") + ("\n<0.001" if p < 0.001 else f"\n{p:.3f}")
                       for p in row] for row in grid], dtype=object).astype(str)
    labels = [model_label(m).replace(" (count)", "") for m in models]

    # Stack the matrices at manuscript width; six annotated columns cannot carry
    # paper-sized type when both matrices are squeezed into one row.
    fig = plt.figure(figsize=(7.5, 9.0))
    ax_a = fig.add_axes([0.26, 0.65, 0.70, 0.28])
    ax_b = fig.add_axes([0.43, 0.17, 0.38, 0.28])
    sns.heatmap(grid, ax=ax_a, annot=notes, fmt="", cmap=sns.color_palette(["#D73027", "#4575B4"]), vmin=0, vmax=1, center=0.05,
                cbar=False, linewidths=0.5, annot_kws={"fontsize": 13}, xticklabels=False, yticklabels=False)
    ax_a.set_xticks(np.arange(len(models)) + 0.5, labels, fontsize=14, rotation=45, ha="right")
    ax_a.set_yticks(np.arange(len(comparisons)) + 0.5, [c[0] for c in comparisons], fontsize=14, rotation=0)
    ax_a.set_aspect("equal")
    ax_a.tick_params(length=0)

    r2_gnn = {lab: per_split(f"snr_gnn_{k}", "r2")["GCN"] for k, lab in gnn.items()}
    p, names = corrected_pvalues(dict(r2_gnn), f"snr_gnn_{next(iter(gnn))}")
    pvalue_axes(ax_b, p, [n.replace("\n", " ") for n in names], tick=14, annot=13)
    for ax, letter in zip((ax_a, ax_b), "ab"):
        ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=18, fontweight="bold", va="bottom", ha="right")
    save(fig, "figS15_pvalues_snr")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Computing test-set similarities…")
    sims = {s: test_similarity(f"tg_{s}") for s in ("random", "kmeans") if available(f"tg_{s}")}
    print("Figures:")
    fig1_splitting(sims)
    fig3_applicability_domain()
    figS_estimated_vs_observed_error()
    fig4_explainability()
    figS_fragments()
    fig6_ratio_ablation()
    fig_evaluation_outputs()
    fig_explain_gnn()
    fig_explain_tml()
    figS_tg_vs_size_fsp3()
    figS_shared_outlier_structures()
    figS_attribution_vs_flexibility()
    FigS1_GNNGlobalExplanations()
    FigS2_TMLGlobalExplanations()
    FigS3_TMLLocalExplanations()
    figS_pvalues()
    figS_pvalues_snr()
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
