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

1. ``fig1_splitting`` — test MAE per model and sampler; test-set similarity to
   training per sampler; random vs target-property splits.
2. ``fig2_error_vs_similarity`` — MAE in equal-count similarity bins (Tg, SNR).
3. ``fig3_applicability_domain`` — new-data error vs domain score (Ruzicka vs
   Euclidean) and per-model AUROC for the largest errors (Tg, SNR).
4. ``fig4_explainability`` — SHAP directions (random forest, RDKit) and GNN
   BRICS-fragment attributions vs fragment chemistry.
6. ``fig6_ratio_ablation`` — molar-ratio encodings (TML) and GNN weighting.
S. ``figS_pvalues_*`` — pairwise p-value matrices (PolyNet's own plot).

Needs ``results/`` (from the experiments) and ``datasets/``. From the
repository root::

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, Draw, rdMolDescriptors  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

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
from polynet.visualization import plot_parity, plot_pvalue_matrix, save_plot  # noqa: E402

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


def panel(ax, letter: str) -> None:
    ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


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

    data = pd.concat([sims[s].assign(sampler=SAMPLER_LABELS[s]) for s in samplers])
    order = [SAMPLER_LABELS[s] for s in samplers]
    sns.violinplot(data=data, x="sampler", y="similarity", order=order, hue="sampler", hue_order=order,
                   palette=[SAMPLER_COLOURS[s] for s in samplers], inner="quartile", cut=0, linewidth=0.6,
                   ax=ax_b, legend=False)
    # Quartile lines: white on the dark (k-means) violin so they stay visible.
    for line in ax_b.lines:
        x = np.mean(line.get_xdata())
        idx = int(round(x))
        if 0 <= idx < len(samplers) and samplers[idx] == "kmeans":
            line.set_color("white")
    for i, s in enumerate(samplers):
        ax_b.text(i, 1.0, f"{sims[s]['in_domain'].mean():.0%}\nin domain", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax_b.set_ylim(0, 1.12)
    ax_b.set_xlabel("")
    ax_b.set_ylabel("Similarity of test polymers\nto their training set")
    ax_b.set_title("Test-set novelty", loc="left")
    panel(ax_b, "b")

    if available("tg_target_property"):
        property_panels(fig.add_subplot(bottom[0, 0]), fig.add_subplot(bottom[0, 1]))
    save(fig, "fig1_splitting")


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


# --- Figure 2: error vs similarity ---------------------------------------------


def binned(df: pd.DataFrame, n_bins: int = 6) -> pd.DataFrame:
    df = df.assign(bin=pd.qcut(df["similarity"], n_bins))
    g = df.groupby("bin", observed=True).agg(
        sim=("similarity", "median"), lo=("similarity", "min"), hi=("similarity", "max"),
        mae=("abs_error", "mean"), sd=("abs_error", "std"), n=("abs_error", "size"),
    )
    g["se"] = g["sd"] / np.sqrt(g["n"])
    return g


def fig2_error_vs_similarity(sims: dict[str, pd.DataFrame]) -> None:
    panels = []
    tg = [s for s in ("random", "kmeans") if available(f"tg_{s}")]
    if tg:
        rows = []
        for s in tg:
            err = test_errors(f"tg_{s}", "Tg").assign(sampler=s)
            rows.append(err.merge(sims[s], on=["id", "split"]))
        panels.append(("Tg (K)", "Tg · test sets of " + ", ".join(SAMPLER_LABELS[s] for s in tg), pd.concat(rows),
                       ["xgboost-morgan", "random_forest-rdkit", "GAT"]))
    snr = [s for s in ("random", "kmeans") if available(f"snr_{s}")]
    if snr:
        rows = []
        for s in snr:
            sim = test_similarity(f"snr_{s}")
            rows.append(test_errors(f"snr_{s}", "SNR").merge(sim, on=["id", "split"]))
        panels.append(("SNR", "SNR · test sets of " + ", ".join(SAMPLER_LABELS[s] for s in snr), pd.concat(rows),
                       ["xgboost-morgan", "random_forest-rdkit", "linear_regression-morgan"]))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 2.9), squeeze=False)
    for k, (ax, (unit, title, df, models)) in enumerate(zip(axes[0], panels)):
        edges = np.quantile(df["similarity"], np.linspace(0, 1, 7))
        for model in models:
            d = df[df["model"] == model]
            if d.empty:
                continue
            algo, rep = model_parts(model)
            d = d.assign(bin=pd.cut(d["similarity"], edges, include_lowest=True))
            g = d.groupby("bin", observed=True).agg(sim=("similarity", "median"), mae=("abs_error", "mean"),
                                                    sd=("abs_error", "std"), n=("abs_error", "size"))
            ax.errorbar(g["sim"], g["mae"], yerr=g["sd"] / np.sqrt(g["n"]), marker=ALGO_MARKERS[algo], ms=4,
                        color=REP_COLOURS[rep], mec="white", mew=0.5, lw=1.4, capsize=0, label=model_label(model))
        for e in edges:
            ax.axvline(e, color=GRID, lw=0.6, zorder=0)
        n_bin = int(len(df[df["model"] == models[0]]) / 6)
        ax.set_xlabel("Similarity to the training set\n(mean Ruzicka, 5 nearest; count Morgan)")
        ax.set_ylabel(f"Test MAE ({unit.split(' ')[1].strip('()')})" if "(" in unit else "Test MAE")
        ax.set_ylim(0, None)
        ax.set_title(title, loc="left")
        ax.text(0.98, 0.97, f"6 equal-count bins\n≈{n_bin} predictions / bin / model", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color=MUTED)
        ax.legend(frameon=False, loc="lower left")
        panel(ax, "ab"[k])
    fig.tight_layout()
    save(fig, "fig2_error_vs_similarity")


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
    RDKit model inputs; (c) MAE in equal-count score bins for both distances;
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

    fig = plt.figure(figsize=(7.2, 5.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.55)
    top = outer[0].subgridspec(1, 3, wspace=0.42)
    bottom = outer[1].subgridspec(1, 3, wspace=0.42)
    for k, (label, col) in enumerate([("Ruzicka · count Morgan", "TML AD Ruzicka"),
                                      ("Euclidean · RDKit model inputs", "TML rdkit AD Euclidean")]):
        ax = fig.add_subplot(top[0, k])
        score, inside = preds[f"{col} Score"], preds[f"{col} In Domain"].astype(bool)
        hi = max(score.quantile(0.98), 1.2)
        beyond = int((score > hi * 1.05).sum())
        ax.axvspan(1, hi * 1.05, color=NEW, alpha=0.07, lw=0)
        ax.scatter(score[~is_new], err[~is_new], s=9, color=FAMILIAR, lw=0, alpha=0.8)
        ax.scatter(score[is_new], err[is_new], s=9, color=NEW, lw=0, alpha=0.65)
        ax.axvline(1, color=MUTED, ls="--", lw=0.8)
        ax.set_xlim(0, hi * 1.05)
        rho = spearmanr(score, err).statistic
        ax.text(0.03, 0.97, f"ρ = {rho:.2f}\nMAE in {err[inside].mean():{fmt}}{u} · out {err[~inside].mean():{fmt}}{u}",
                transform=ax.transAxes, va="top", fontsize=6.5,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": GRID, "lw": 0.5})
        if beyond:
            ax.text(0.98, 0.03, f"{beyond} with score > {hi * 1.05:.1f} not shown",
                    transform=ax.transAxes, ha="right", fontsize=5.5, color=MUTED)
        ax.set_xlabel("Domain score (distance / cutoff)")
        ax.set_ylabel(f"|error|{f' ({unit})' if unit else ''}" if k == 0 else "")
        ax.set_title(label, loc="left", fontsize=8)
        panel(ax, "ab"[k])

    ax = fig.add_subplot(top[0, 2])
    ticks = [str(i + 1) for i in range(n_bins)]
    ticks[0], ticks[-1] = f"1\nclosest", f"{n_bins}\nfarthest"
    for col, label in [("TML AD Ruzicka", "Ruzicka"), ("TML rdkit AD Euclidean", "Euclidean")]:
        colour, marker = DIST_STYLE[label]
        g = binned(pd.DataFrame({"similarity": preds[f"{col} Score"], "abs_error": err}), n_bins)
        ax.errorbar(np.arange(len(g)), g["mae"], yerr=g["se"], marker=marker, ms=4.5, color=colour, lw=1.4,
                    mec="white", mew=0.5, capsize=0, label=label)
    ax.set_xticks(range(n_bins), ticks)
    ax.set_xlabel(f"Domain-score bin (equal count, n ≈ {len(preds) // n_bins})")
    ax.set_ylabel(f"MAE{f' ({unit})' if unit else ''}")
    ax.set_ylim(0, None)
    ax.legend(frameon=False)
    ax.set_title(f"{model_label('random_forest-rdkit')}, n = {len(preds)}", loc="left", fontsize=8)
    panel(ax, "c")

    ax = fig.add_subplot(bottom[0, :2])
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
    ax.set_yticks(range(len(models)), [model_label(m.replace(" ", "_", 1) if "-" in m else m) for m in models])
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUROC: domain score → 25 % largest errors (ensemble predictions)")
    ax.set_title(f"All models, n = {len(preds)}", loc="left", fontsize=8)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    panel(ax, "d")

    ax = fig.add_subplot(bottom[0, 2])
    ax.axis("off")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=FAMILIAR, label=f"familiar (n = {(~is_new).sum()})"),
                       Line2D([], [], marker="o", ls="", color=NEW, label=f"{new_group} (n = {is_new.sum()})"),
                       Line2D([], [], color=MUTED, ls="--", label="domain boundary (score = 1)"),
                       Line2D([], [], marker=DIST_STYLE["Ruzicka"][1], ls="-", lw=1.2, color=DIST_STYLE["Ruzicka"][0],
                              label="Ruzicka · count Morgan"),
                       Line2D([], [], marker=DIST_STYLE["Euclidean"][1], ls="-", lw=1.2, color=DIST_STYLE["Euclidean"][0],
                              label="Euclidean · model inputs")],
              loc="center left", frameon=False, title=f"{dataset} · external data", alignment="left")
    save(fig, out_name)


def fig3_applicability_domain() -> None:
    ad_figure("tg_random", "tg_new.csv", "new scaffold", "Tg", "K", 0, 6, "fig3_applicability_domain_tg")
    ad_figure("snr_random", "snr_new.csv", "new formulation", "SNR", "", 3, 4, "fig3_applicability_domain_snr")


# --- Figure 4: explainability ---------------------------------------------------

# Effective mobility (Xie et al., Nat. Commun. 2020, 11, 893): heavy-atom average of atomic
# mobilities — 1 for flexible single-bonded atoms, a = 0.6 for aromatic ring atoms (1.2a in
# 5-membered aromatic rings) and for double/triple-bonded atoms. Low ζ → high Tg.
MOBILITY_A = 0.6
ZETA_RELATED = 0.7  # |Spearman ρ| with ζ above which a descriptor is marked as mobility-related


def effective_mobility(smiles: str, constrain_aliphatic_rings: bool = False) -> float:
    """
    Effective mobility ζ of a repeat unit or fragment (Xie et al. 2020).

    ``constrain_aliphatic_rings`` is our extension (not in the paper): atoms of
    non-aromatic rings are also given the constrained mobility ``a``.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.nan
    rings = mol.GetRingInfo().AtomRings()
    values = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:  # [*] attachment points
            continue
        if atom.GetIsAromatic():
            five = any(len(r) == 5 and atom.GetIdx() in r for r in rings)
            values.append(1.2 * MOBILITY_A if five else MOBILITY_A)
        elif any(b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE) for b in atom.GetBonds()):
            values.append(MOBILITY_A)
        elif constrain_aliphatic_rings and atom.IsInRing():
            values.append(MOBILITY_A)
        else:
            values.append(1.0)
    return float(np.mean(values)) if values else np.nan


def _collect(node, key: str, out: dict) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and isinstance(v, dict):
                for frag, vals in v.items():
                    out.setdefault(frag, []).extend(vals if isinstance(vals, list) else [vals])
            else:
                _collect(v, key, out)


def _training_polymers() -> pd.DataFrame:
    """Tg training polymers with both ζ variants."""
    data_cfg, _ = configs(RESULTS / "tg_random")
    data = load_training_dataset(RESULTS / "tg_random", data_cfg)
    smiles = data[data_cfg.smiles_cols[0]]
    return pd.DataFrame({
        "Tg": data[data_cfg.target_variable_col],
        "zeta": smiles.map(effective_mobility),
        "zeta_rings": smiles.map(lambda m: effective_mobility(m, True)),
    }, index=data.index)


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
    # How closely each descriptor tracks ζ across the training polymers
    polymers = _training_polymers()
    s["rho_zeta"] = [spearmanr(values.loc[polymers.index, f], polymers["zeta"]).statistic for f in s["feature"]]

    attrs: dict[str, list[float]] = {}
    _collect(json.loads(mask_file.read_text()).get("GCN", {}), "brics", attrs)
    rows = []
    for frag, vals in attrs.items():
        mol = Chem.MolFromSmiles(frag)
        if mol is None or mol.GetNumHeavyAtoms() == 0 or len(vals) < 10:
            continue
        rows.append({"fragment": frag, "n": len(vals), "attr": float(np.mean(vals)),
                     "se": float(np.std(vals) / np.sqrt(len(vals))),
                     "zeta": effective_mobility(frag), "zeta_rings": effective_mobility(frag, True),
                     "aliphatic_ring": any(not a.GetIsAromatic() and a.IsInRing() for a in mol.GetAtoms())})
    f = pd.DataFrame(rows).sort_values("attr")

    fig = plt.figure(figsize=(7.2, 9.0))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.15, 0.7, 1], hspace=0.32, top=0.94)
    top_row = outer[0].subgridspec(1, 2, width_ratios=[1, 1.1], wspace=0.55)
    bottom = outer[2].subgridspec(1, 2, wspace=0.3)

    # (a) SHAP
    ax = fig.add_subplot(top_row[0, 0])
    ys = np.arange(len(s))[::-1]
    ax.barh(ys, s["importance"], color=[POS if d > 0 else NEG for d in s["direction"]], height=0.65)
    for y, (_, r) in zip(ys, s.iterrows()):
        related = abs(r["rho_zeta"]) > ZETA_RELATED
        ax.text(r["importance"], y, f" {r['direction']:+.2f}" + ("  ζ" if related else ""), va="center",
                fontsize=6, color=INK if related else MUTED, fontweight="bold" if related else "normal")
    ax.set_yticks(ys, s["feature"])
    ax.set_xlabel("mean |SHAP| (scaled Tg)")
    ax.set_xlim(0, s["importance"].max() * 1.6)
    ax.set_title("RF · RDKit: SHAP (top 12)", loc="left")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=POS, label="raises Tg"),
                        plt.Rectangle((0, 0), 1, 1, color=NEG, label="lowers Tg")],
               frameon=False, loc="upper center", ncols=2, bbox_to_anchor=(0.5, 0.995))
    panel(ax, "a")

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
    ax.set_title("GCN: BRICS fragments, 6 highest / 6 lowest", loc="left")
    panel(ax, "b")

    # Structures (RDKit); tags and ζ are written by matplotlib below each cell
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
        zeta = f"ζ = {r['zeta']:.2f}" + (f" ({r['zeta_rings']:.2f})" if abs(r["zeta"] - r["zeta_rings"]) > 1e-9 else "")
        ax.text(x, y0 + 0.1, r["tag"], transform=ax.transAxes, ha="center", fontsize=7, fontweight="bold")
        ax.text(x, y0 + 0.02, zeta, transform=ax.transAxes, ha="center", fontsize=6, color=MUTED)
    for y, label, colour in [(0.75, "raise Tg", POS), (0.25, "lower Tg", NEG)]:
        ax.text(-0.012, y, label, transform=ax.transAxes, rotation=90, ha="right", va="center",
                fontsize=7, color=colour, fontweight="bold")

    # (c, d) attribution vs effective mobility, paper's rules and our extension
    tagged = dict(zip(top["fragment"], top["tag"]))
    for k, (col, title) in enumerate([("zeta", "ζ, Xie et al. rules"),
                                      ("zeta_rings", "ζ, aliphatic ring atoms constrained")]):
        ax = fig.add_subplot(bottom[0, k])
        for ring, colour, marker, label in [(False, REP_COLOURS["graph"], "o", "no aliphatic ring"),
                                            (True, DIST_STYLE["Euclidean"][0], "D", "contains aliphatic ring")]:
            d = f[f["aliphatic_ring"] == ring]
            ax.scatter(d[col], d["attr"], s=np.clip(d["n"] / 3, 8, 70), color=colour, marker=marker,
                       ec=INK, lw=0.3, alpha=0.85, label=label, zorder=3)
        for _, r in f[f["fragment"].isin(tagged) & f["aliphatic_ring"]].iterrows():
            dy = {"F2": 4, "F4": -4}.get(tagged[r["fragment"]], 0)
            ax.annotate(tagged[r["fragment"]], (r[col], r["attr"]), xytext=(5, dy), textcoords="offset points",
                        fontsize=6, color=INK, va="center")
        res = spearmanr(f[col], f["attr"])
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.set_xlabel("fragment effective mobility ζ")
        ax.set_ylabel("mean attribution (scaled Tg)" if k == 0 else "")
        ax.set_title(f"{title}: ρ = {res.statistic:+.2f}, p = {res.pvalue:.0e}", loc="left", fontsize=7.5)
        if k == 0:
            ax.legend(frameon=False, loc="lower left", fontsize=6)
        panel(ax, "cd"[k])
    save(fig, "fig4_explainability")

    img.save(OUT / "fig4_fragment_structures.png")
    top[["tag", "fragment", "n", "attr", "se", "zeta", "zeta_rings"]].to_csv(OUT / "fig4_fragment_tags.csv", index=False)
    s.to_csv(OUT / "fig4_shap_top12.csv", index=False)
    print("  fig4_fragment_structures")
    figS_tg_vs_mobility(polymers)


def figS_tg_vs_mobility(polymers: pd.DataFrame) -> None:
    """SI: measured Tg of the training polymers vs ζ, with Xie et al.'s equation and a refit."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for k, (ax, (col, title)) in enumerate(zip(axes, [("zeta", "ζ, Xie et al. rules"),
                                                       ("zeta_rings", "ζ, aliphatic ring atoms constrained")])):
        hb = ax.hexbin(polymers[col], polymers["Tg"], gridsize=35, cmap="Blues", mincnt=1, linewidths=0)
        z = np.linspace(polymers[col].min(), polymers[col].max(), 50)
        ax.plot(z, 979 - 1102 * z + 273.15, color=NEW, lw=1.2, ls="--", label="Xie et al. (fit on 32 conjugated polymers)")
        slope, icpt = np.polyfit(polymers[col], polymers["Tg"], 1)
        ax.plot(z, icpt + slope * z, color=INK, lw=1.2, label=f"refit: Tg = {icpt:.0f} − {abs(slope):.0f}·ζ (K)")
        rho = spearmanr(polymers[col], polymers["Tg"]).statistic
        ax.set_title(f"{title}: ρ = {rho:+.2f}", loc="left", fontsize=8)
        ax.set_xlabel("repeat-unit effective mobility ζ")
        ax.set_ylim(100, 760)
        ax.legend(frameon=False, loc="upper right", fontsize=6)
        panel(ax, "ab"[k])
    axes[0].set_ylabel("measured Tg (K)")
    fig.colorbar(hb, ax=axes, label="polymers", shrink=0.8)
    save(fig, "figS_tg_vs_mobility")


# --- Figure 6: molar-ratio ablation -----------------------------------------------

ENCODINGS = {"snr_random": "ratio-weighted\ndescriptors", "snr_ratio_features": "ratios as\ncolumns", "snr_ratio_none": "no ratios"}
WEIGHTINGS = {"per_monomer_pooling": "per-monomer\npooling", "before_pooling": "before\npooling", "before_mpp": "before\nMP", "no_weighting": "no\nweighting"}


def fig6_ratio_ablation() -> None:
    enc = {k: v for k, v in ENCODINGS.items() if available(k)}
    gnn = {k: v for k, v in WEIGHTINGS.items() if available(f"snr_gnn_{k}")}
    if not enc and not gnn:
        return
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [2, 1.1]})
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
            ax_a.errorbar(x, v.mean(), yerr=v.std(), color=INK, elinewidth=0.6, capsize=0)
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
                    ax_a.text(x, max(v.mean() + v.std(), 0) + 0.02, "*", ha="center", va="bottom", fontsize=8)
    ax_a.axhline(0, color=INK, lw=0.6)
    ax_a.set_xticks(range(len(models)), [model_label(m) for m in models], rotation=30, ha="right")
    ax_a.set_ylabel("Test R² (mean ± s.d., 10 splits)")
    ax_a.set_ylim(-0.1, 1.08)
    ax_a.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax_a.text(1.0, -0.42, "* lower R² than ratio-weighted (Nadeau–Bengio, Holm, p < 0.05)", transform=ax_a.transAxes,
              ha="right", fontsize=6, color=MUTED)
    panel(ax_a, "a")

    if gnn:
        r2 = {lab: per_split(f"snr_gnn_{k}", "r2")["GCN"] for k, lab in gnn.items()}
        for i, (lab, v) in enumerate(r2.items()):
            v = np.asarray(v)
            ax_b.bar(i, v.mean(), color=REP_COLOURS["graph"], width=0.65)
            ax_b.errorbar(i, v.mean(), yerr=v.std(), color=INK, elinewidth=0.6, capsize=0)
            ax_b.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=4, color=INK, alpha=0.4, lw=0, zorder=3)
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
            ax_b.text(i, max(v.max(), v.mean() + v.std()) + 0.03, letters, ha="center", va="bottom", fontsize=7)
        ax_b.set_xticks(range(len(r2)), list(r2))
        ax_b.axhline(0, color=INK, lw=0.6)
        ax_b.set_ylim(-0.1, 1.12)
        ax_b.text(1.0, -0.42, "same letter: no significant difference", transform=ax_b.transAxes,
                  ha="right", fontsize=6, color=MUTED)
        ax_b.set_title("GCN monomer weighting", loc="left")
        panel(ax_b, "b")
    fig.tight_layout()
    save(fig, "fig6_ratio_ablation")


# --- Supplementary: p-value matrices (PolyNet's plot) ------------------------------


def figS_pvalues() -> None:
    for name in ("tg_random", "tg_kmeans", "snr_random", "snr_kmeans"):
        if not available(name):
            continue
        p, names = corrected_pvalues(per_split(name), name)
        fig = plot_pvalue_matrix(p, [model_label(n) for n in names], height=5.5, width=6.5, decimals=2,
                                 title=f"{name}: Nadeau–Bengio on test MAE (Holm)", title_fontsize=11,
                                 x_label_fontsize=9, y_label_fontsize=9, tick_size=8)
        save(fig, f"figS_pvalues_{name}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Computing test-set similarities…")
    sims = {s: test_similarity(f"tg_{s}") for s in ("random", "kmeans") if available(f"tg_{s}")}
    print("Figures:")
    fig1_splitting(sims)
    fig2_error_vs_similarity(sims)
    fig3_applicability_domain()
    fig4_explainability()
    fig6_ratio_ablation()
    figS_pvalues()
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
