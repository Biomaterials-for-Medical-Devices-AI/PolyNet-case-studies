"""
scripts/analyse_results.py
==========================
Turn the experiments (``configs/``) into tables, figures and a written
summary of the five findings, in ``analysis/``.

1. **Interpolation vs extrapolation.** Per dataset and sampler (random vs
   k-means), test MAE / R² of every model over the repeated splits, and
   pairwise Nadeau–Bengio corrected resampled t-tests (Holm-corrected). On
   the Tg new-scaffold set, pairwise Wilcoxon tests on the absolute errors of
   the ensembles, separately for familiar and new-scaffold polymers.
2. **Applicability domain: Ruzicka on count Morgan vs Euclidean on model
   inputs.** How well each domain score ranks errors and separates the new
   polymers, compared with the ensemble spread.
3. **Explainability vs known Tg chemistry.** SHAP directions of RDKit
   descriptors (random forest) and GNN fragment attributions (BRICS masking)
   against established structure–Tg relationships.
4. **Property extrapolation.** The target_property split: errors when the test
   Tg lies outside the training range, and whether the (structure-based)
   domain notices.
5. **Molar-ratio ablation (SNR).** Same splits, different ways of giving the
   models the molar ratios: ratio-weighted descriptors, ratios as plain
   columns, none; and the four GNN monomer-weighting strategies. Paired
   Nadeau–Bengio tests across the configs.

Only experiments that exist in ``results/`` are analysed. From the
repository root, after the experiments::

    python scripts/analyse_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, rdMolDescriptors  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from fragment_descriptors import (  # noqa: E402
    bootstrap_partial_spearman,
    fraction_csp3,
    fragment_table,
    heavy_atoms,
    partial_spearman,
    rotatable_bonds,
    scan,
)
from polynet.applicability import KNNApplicabilityDomain  # noqa: E402
from polynet.applicability.reference import (  # noqa: E402
    TML,
    load_split_ids,
    load_training_dataset,
    reference_ids,
)
from polynet.config.io import load_options  # noqa: E402
from polynet.config.paths import data_options_path, representation_options_path  # noqa: E402
from polynet.config.schemas import DataConfig, RepresentationConfig  # noqa: E402
from polynet.featurizer.descriptors import polymer_count_fingerprints  # noqa: E402
from polynet.utils.statistical_analysis import (  # noqa: E402
    correct_pvalue_matrix,
    mean_split_sizes,
    metrics_pvalue_matrix,
    regression_pvalue_matrix,
)

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "analysis"
ALPHA = 0.05
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8f98"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

summary: list[str] = []


def say(line: str = "") -> None:
    print(line)
    summary.append(line)


def exists(name: str) -> bool:
    ok = (RESULTS / name / "ml_results" / "metrics.json").exists()
    if not ok:
        say(f"_(skipped: {name} has no results)_")
    return ok


def configs(path: Path) -> tuple[DataConfig, RepresentationConfig]:
    return (
        load_options(data_options_path(path), DataConfig),
        load_options(representation_options_path(path), RepresentationConfig),
    )


def pvalue_heatmap(ax, p: np.ndarray, names: list[str], title: str) -> None:
    shown = np.where(np.eye(len(names), dtype=bool), np.nan, p)
    ax.imshow(-np.log10(np.clip(shown, 1e-6, 1)), cmap="Blues", vmin=0, vmax=4)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and np.isfinite(p[i, j]):
                mark = "*" if p[i, j] < ALPHA else ""
                ax.text(j, i, f"{p[i, j]:.2g}{mark}", ha="center", va="center", fontsize=6)
    ax.set_title(title, fontsize=9, loc="left")


# ---------------------------------------------------------------------------
# 1. Interpolation vs extrapolation
# ---------------------------------------------------------------------------


def split_comparison(dataset: str) -> None:
    samplers = [
        s
        for s in ("random", "kmeans")
        if (RESULTS / f"{dataset}_{s}" / "ml_results" / "metrics.json").exists()
    ]
    if not samplers:
        return
    say(f"\n### {dataset.upper()}: test performance over repeated splits\n")
    fig, axes = plt.subplots(1, len(samplers), figsize=(6.5 * len(samplers), 5.5))
    axes = np.atleast_1d(axes)
    rows = []
    for ax, sampler in zip(axes, samplers):
        path = RESULTS / f"{dataset}_{sampler}"
        metrics = json.loads((path / "ml_results" / "metrics.json").read_text())
        models = list(metrics["1"])
        mae = {m: [metrics[s][m]["Test"]["mae"] for s in metrics] for m in models}
        r2 = {m: [metrics[s][m]["Test"]["r2"] for s in metrics] for m in models}
        sizes = mean_split_sizes(json.loads((path / "split_indices.json").read_text()))
        ratio = sizes["Test"] / sizes["Training"]
        p, names = metrics_pvalue_matrix(mae, test="corrected_ttest", test_train_ratio=ratio)
        p = correct_pvalue_matrix(p, "holm")
        pd.DataFrame(p, index=names, columns=names).to_csv(OUT / f"{dataset}_{sampler}_pvalues.csv")
        pvalue_heatmap(ax, p, names, f"{dataset} · {sampler}: Nadeau–Bengio on test MAE (Holm)")
        best = min(models, key=lambda m: np.mean(mae[m]))
        worse = [m for m in models if m != best and p[names.index(best), names.index(m)] < ALPHA]
        n_pairs = len(models) * (len(models) - 1) // 2
        n_sig = int((p[np.triu_indices(len(names), 1)] < ALPHA).sum())
        say(
            f"- **{sampler}** ({len(metrics)} splits): best {best} (MAE {np.mean(mae[best]):.3g}); "
            f"{n_sig}/{n_pairs} model pairs differ significantly; significantly worse than the "
            f"best: {', '.join(worse) or 'none'}."
        )
        for m in models:
            rows.append(
                {
                    "dataset": dataset,
                    "sampler": sampler,
                    "model": m,
                    "test_mae_mean": np.mean(mae[m]),
                    "test_mae_sd": np.std(mae[m]),
                    "test_r2_mean": np.mean(r2[m]),
                    "test_r2_sd": np.std(r2[m]),
                }
            )
    fig.tight_layout()
    fig.savefig(OUT / f"{dataset}_split_pvalues.png", dpi=150)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{dataset}_split_performance.csv", index=False)
    if "random" in samplers and len(samplers) > 1:
        wide = table.pivot(index="model", columns="sampler", values="test_mae_mean")
        for sampler in samplers[1:]:
            wide[f"MAE increase ({sampler} / random)"] = wide[sampler] / wide["random"]
        say("\n" + wide.sort_values(samplers[1]).round(3).to_markdown() + "\n")


def new_data_frame(experiment: str, new_file: str) -> tuple[pd.DataFrame, DataConfig]:
    path = RESULTS / experiment
    data_cfg, _ = configs(path)
    stem = Path(new_file).stem
    new = pd.read_csv(ROOT / "datasets" / new_file, dtype={data_cfg.id_col: str})
    preds = pd.read_csv(
        path / "unseen_predictions" / stem / "predictions.csv", dtype={"Index": str}
    )
    preds = preds.set_index("Index").join(new.set_index(data_cfg.id_col)["Group"])
    return preds, data_cfg


def ensembles(preds: pd.DataFrame, target: str) -> dict[str, str]:
    """Ensemble name → its predicted-value column."""
    suffix = f" Ensemble Predicted {target}"
    return {c.removesuffix(suffix): c for c in preds.columns if c.endswith(suffix)}


def new_data_comparison(experiment: str, new_file: str) -> None:
    if not (RESULTS / experiment / "unseen_predictions").exists():
        return
    preds, data_cfg = new_data_frame(experiment, new_file)
    target = data_cfg.target_variable_name
    ens = ensembles(preds, target)
    say(f"\n### {experiment}: ensembles on the held-out new data\n")
    groups = list(preds["Group"].dropna().unique())
    fig, axes = plt.subplots(1, len(groups), figsize=(6.5 * len(groups), 5.5))
    rows = {}
    for ax, group in zip(np.atleast_1d(axes), groups):
        g = preds[preds["Group"] == group]
        y = g[f"True {target}"].to_numpy()
        names = list(ens)
        p = regression_pvalue_matrix(y, np.vstack([g[ens[n]].to_numpy() for n in names]))
        p = correct_pvalue_matrix(p, "holm")
        pvalue_heatmap(ax, p, names, f"{group} (n={len(g)}): Wilcoxon on |error| (Holm)")
        maes = {n: float(np.mean(np.abs(g[ens[n]] - y))) for n in names}
        rows[group] = maes
        best = min(maes, key=maes.get)
        worse = [n for n in names if n != best and p[names.index(best), names.index(n)] < ALPHA]
        say(
            f"- **{group}**: best {best} (MAE {maes[best]:.3g}); significantly worse: "
            f"{len(worse)}/{len(names) - 1} ({', '.join(worse) or 'none'})."
        )
    fig.tight_layout()
    fig.savefig(OUT / f"{experiment}_new_data_pvalues.png", dpi=150)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{experiment}_new_data_mae.csv")
    say("\n" + table.sort_values(groups[-1]).round(3).to_markdown() + "\n")


# ---------------------------------------------------------------------------
# 2. Applicability domain: Ruzicka vs Euclidean
# ---------------------------------------------------------------------------


def ad_comparison(experiment: str, new_file: str, new_group: str) -> None:
    if not (RESULTS / experiment / "unseen_predictions").exists():
        return
    preds, data_cfg = new_data_frame(experiment, new_file)
    target = data_cfg.target_variable_name
    is_new = (preds["Group"] == new_group).to_numpy()
    say(f"\n### {experiment}: applicability domain on the new data\n")
    rows, plots = [], []
    for name, col in ensembles(preds, target).items():
        error = (preds[col] - preds[f"True {target}"]).abs().to_numpy()
        large = error >= np.quantile(error, 0.75)
        rep = name.rsplit("-", 1)[1] if "-" in name else None
        scores = {"Ruzicka · count Morgan": "GNN" if rep is None else "TML"}
        if rep is not None:
            scores["Euclidean · model inputs"] = f"TML {rep}"
        std_col = f"{name} Ensemble Std {target}"
        for label, scope in scores.items():
            metric = label.split(" ")[0]
            score = preds[f"{scope} AD {metric} Score"].to_numpy()
            inside = preds[f"{scope} AD {metric} In Domain"].astype(bool).to_numpy()
            rows.append(
                {
                    "model": name,
                    "domain": label,
                    "spearman(score, |error|)": spearmanr(score, error).statistic,
                    "AUROC top-25% errors": roc_auc_score(large, score),
                    "AUROC new vs familiar": roc_auc_score(is_new, score),
                    "in domain: familiar": inside[~is_new].mean(),
                    "in domain: new": inside[is_new].mean(),
                    "MAE in": error[inside].mean() if inside.any() else np.nan,
                    "MAE out": error[~inside].mean() if (~inside).any() else np.nan,
                    "spearman(ensemble std, |error|)": (
                        spearmanr(preds[std_col], error).statistic if std_col in preds else np.nan
                    ),
                }
            )
            if name in ("random forest-rdkit", "GCN"):
                plots.append((f"{name} · {label}", score, error, is_new))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{experiment}_ad_comparison.csv", index=False)
    say(table.round(3).to_markdown(index=False) + "\n")
    means = table.groupby("domain")[["spearman(score, |error|)", "AUROC top-25% errors"]].mean()
    say("Mean over models:\n\n" + means.round(3).to_markdown() + "\n")

    if plots:
        fig, axes = plt.subplots(2, len(plots), figsize=(4.4 * len(plots), 7.5), squeeze=False)
        for k, (title, score, error, new) in enumerate(plots):
            df = pd.DataFrame({"s": score, "e": error}).assign(bin=lambda d: pd.qcut(d["s"], 6))
            g = df.groupby("bin", observed=True).agg(
                s=("s", "median"), mae=("e", "mean"), sd=("e", "std"), n=("e", "size")
            )
            ax = axes[0, k]
            ax.errorbar(g["s"], g["mae"], yerr=g["sd"] / np.sqrt(g["n"]), marker="o", color=BLUE)
            ax.axvline(1, color=GREY, ls="--")
            ax.set_ylim(0, None)
            ax.set_title(f"{title}\nMAE by score bin (n≈{int(g['n'].mean())}/bin)", fontsize=8)
            ax = axes[1, k]
            ax.axvspan(1, max(score.max(), 1) * 1.05, color=ORANGE, alpha=0.07, lw=0)
            ax.scatter(score[~new], error[~new], s=10, color=BLUE, label="familiar")
            ax.scatter(score[new], error[new], s=10, color=ORANGE, label=new_group)
            ax.axvline(1, color=GREY, ls="--")
            ax.set_xlabel("distance / domain cutoff")
            ax.legend(fontsize=7, frameon=False)
        axes[0, 0].set_ylabel(f"MAE ({target})")
        axes[1, 0].set_ylabel(f"|error| ({target})")
        fig.tight_layout()
        fig.savefig(OUT / f"{experiment}_ad_comparison.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Explainability vs known structure–Tg relationships
# ---------------------------------------------------------------------------

# Established trends: rigidity, aromaticity and polarity / H-bonding raise Tg;
# backbone flexibility (rotatable bonds, sp3 chains) lowers it.
EXPECTED_SIGN = {
    "NumAromaticRings": +1,
    "NumAromaticCarbocycles": +1,
    "RingCount": +1,
    "FractionCSP3": -1,
    "NumRotatableBonds": -1,
    "TPSA": +1,
    "NumHDonors": +1,
    "NHOHCount": +1,
    "BertzCT": +1,
}


def shap_check(experiment: str) -> None:
    path = RESULTS / experiment
    shap_file = path / "explanations" / "shap_rdkit.csv"
    if not shap_file.exists():
        return
    shap = pd.read_csv(shap_file, dtype={"sample_id": str})
    meta = {"model_type", "iteration", "sample_id", "class_idx", "shap_cache_version"}
    features = [c for c in shap.columns if c not in meta]
    values = pd.read_csv(path / "representation" / "Descriptors" / "rdkit.csv", index_col=0)
    values.index = values.index.astype(str)
    x = values.loc[shap["sample_id"], features].reset_index(drop=True)
    rows = []
    for f in features:
        s = shap[f].to_numpy()
        rho = spearmanr(x[f], s).statistic if x[f].nunique() > 1 else np.nan
        rows.append(
            {"feature": f, "mean |SHAP|": np.abs(s).mean(), "direction (rho value~SHAP)": rho}
        )
    table = pd.DataFrame(rows).sort_values("mean |SHAP|", ascending=False)
    table["expected"] = table["feature"].map(EXPECTED_SIGN)
    table.to_csv(OUT / f"{experiment}_shap_directions.csv", index=False)
    say(f"\n### {experiment}: SHAP of the random forest on RDKit descriptors\n")
    say(table.head(15).round(3).to_markdown(index=False) + "\n")
    known = table.dropna(subset=["expected", "direction (rho value~SHAP)"])
    agree = (np.sign(known["direction (rho value~SHAP)"]) == known["expected"]).sum()
    say(
        f"Descriptors with an established relationship to Tg kept after feature selection: "
        f"{len(known)}; SHAP direction agrees with it for {agree}/{len(known)} "
        f"({', '.join(known['feature'])})."
    )


def _fragment_attributions(node, fragmentation: str, out: dict) -> None:
    """Collect {fragment: [attributions]} from the nested masking cache."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == fragmentation and isinstance(value, dict):
                for frag, attrs in value.items():
                    out.setdefault(frag, []).extend(attrs if isinstance(attrs, list) else [attrs])
            else:
                _fragment_attributions(value, fragmentation, out)


def masking_check(experiment: str, fragmentation: str = "brics") -> None:
    path = RESULTS / experiment / "explanations" / "explanation.json"
    if not path.exists():
        return
    raw = json.loads(path.read_text())
    rows = []
    for arch, per_split in raw.items():
        attrs: dict[str, list[float]] = {}
        _fragment_attributions(per_split, fragmentation, attrs)
        for frag, values in attrs.items():
            mol = Chem.MolFromSmiles(frag)
            if mol is None or mol.GetNumHeavyAtoms() == 0:
                continue
            heavy = mol.GetNumHeavyAtoms()
            rows.append(
                {
                    "model": arch,
                    "fragment": frag,
                    "n": len(values),
                    "mean attribution": float(np.mean(values)),
                    "aromatic atom fraction": sum(a.GetIsAromatic() for a in mol.GetAtoms())
                    / heavy,
                    "rotatable bonds / heavy atom": rdMolDescriptors.CalcNumRotatableBonds(mol)
                    / heavy,
                    "H-bond donors": rdMolDescriptors.CalcNumHBD(mol),
                    "sp3 carbon fraction": Descriptors.FractionCSP3(mol),
                }
            )
    table = pd.DataFrame(rows)
    table = table[table["n"] >= 10]
    table.to_csv(OUT / f"{experiment}_fragment_attributions.csv", index=False)
    say(f"\n### {experiment}: GNN fragment attributions ({fragmentation.upper()} masking)\n")
    for arch, t in table.groupby("model"):
        checks = {
            "aromatic atom fraction": +1,
            "sp3 carbon fraction": -1,
            "rotatable bonds / heavy atom": -1,
            "H-bond donors": +1,
        }
        res = ", ".join(
            f"{k} ρ={spearmanr(t[k], t['mean attribution']).statistic:+.2f} (expected {'+' if s > 0 else '−'})"
            for k, s in checks.items()
        )
        say(f"- **{arch}** ({len(t)} fragments seen ≥ 10 times): {res}")
        top = t.sort_values("mean attribution")
        n = min(5, len(top) // 2)
        say(
            "  - raise Tg most: "
            + ", ".join(f"`{f}`" for f in top.tail(n)["fragment"][::-1])
            + "\n  - lower Tg most: "
            + ", ".join(f"`{f}`" for f in top.head(n)["fragment"])
        )


def fragment_scan(experiment: str = "tg_random") -> None:
    """What drives the GNN fragment attributions: flexibility, ring content and polarity.

    Fragments with two or more heavy atoms (seen ≥ 10 times) are described by the corrected
    rotatable-bond count, ring count and polarity descriptors (``fragment_descriptors.py``).
    Every descriptor is correlated with the attribution in several subsets; ``p_family`` corrects
    for having looked at all of these combinations (permutation test).
    """
    source = OUT / f"{experiment}_fragment_attributions.csv"
    if not source.exists():
        return
    fragments = pd.read_csv(source).rename(columns={"mean attribution": "attribution"})
    table = fragment_table(fragments)
    table.to_csv(OUT / f"{experiment}_fragment_descriptors.csv", index=False)
    results = scan(table)
    results.to_csv(OUT / f"{experiment}_fragment_scan.csv", index=False)
    say(f"\n### {experiment}: what drives the fragment attributions ({len(table)} fragments with ≥ 2 heavy atoms)\n")
    for descriptor in ("rot", "rot_per_heavy", "rings", "het_frac", "n_het"):
        r = spearmanr(table[descriptor], table["attribution"])
        say(f"- all fragments, {descriptor}: ρ = {r.statistic:+.2f} (p = {r.pvalue:.1e})")
    aromatic = results[(results["subset"] == "aromatic") & (results["descriptor"] == "het_frac")].iloc[0]
    say(
        f"- aromatic fragments (n = {int(aromatic['n'])}), heteroatom fraction: ρ = {aromatic['rho']:+.2f} "
        f"(p = {aromatic['p']:.3f}; p = {aromatic['p_family']:.3f} corrected for the {len(results)} "
        "descriptor × subset combinations scanned)"
    )
    say("- strongest combinations after correction:")
    for _, r in results.sort_values("p_family").head(5).iterrows():
        say(f"  - {r['subset']} (n = {int(r['n'])}), {r['descriptor']}: ρ = {r['rho']:+.2f}, corrected p = {r['p_family']:.3f}")
    fsp3_vs_flexibility(table, experiment)


def format_p(p: float) -> str:
    return "< 1e-100" if p < 1e-100 else f"{p:.1e}" if p < 0.001 else f"{p:.3f}"


def fsp3_vs_flexibility(table: pd.DataFrame, experiment: str) -> None:
    """Is the association of the fragment attributions with Fsp3 due to the rotatable bonds?

    Fsp3 (fraction of sp3 carbons) and the rotatable bonds per heavy atom are correlated; their
    partial correlations with the attribution show which one carries the association.
    """
    f = table.assign(fsp3=table["fragment"].map(fraction_csp3)).dropna(subset=["fsp3"])
    n = len(f)
    say(f"\n#### {experiment}: Fsp3 or rotatable bonds? ({n} fragments)\n")
    say(f"- Fsp3 vs rotatable bonds per heavy atom: ρ = {spearmanr(f['fsp3'], f['rot_per_heavy']).statistic:+.2f}")
    for name, column in (("Fsp3", "fsp3"), ("rotatable bonds per heavy atom", "rot_per_heavy")):
        r = spearmanr(f[column], f["attribution"])
        say(f"- attribution vs {name}: ρ = {r.statistic:+.2f} (p = {r.pvalue:.1e})")
    for name, column, control in (("Fsp3", "fsp3", "rot_per_heavy"), ("rotatable bonds per heavy atom", "rot_per_heavy", "fsp3")):
        rho, p = partial_spearman(f, column, [control], "attribution")
        low, high = bootstrap_partial_spearman(f, column, [control], "attribution")
        say(f"- attribution vs {name}, controlling for the other: partial ρ = {rho:+.2f} (p = {format_p(p)}; 95 % bootstrap interval {low:+.2f} to {high:+.2f})")
    saturated = f[f["fsp3"] == 1]
    r = spearmanr(saturated["rot_per_heavy"], saturated["attribution"])
    rigid, flexible = saturated[saturated["rot_per_heavy"] < 0.3], saturated[saturated["rot_per_heavy"] >= 0.3]
    say(
        f"- fully saturated fragments (Fsp3 = 1, n = {len(saturated)}): attribution from {saturated['attribution'].min():+.2f} to "
        f"{saturated['attribution'].max():+.2f}, ρ with rotatable bonds per heavy atom = {r.statistic:+.2f}; mean attribution "
        f"{flexible['attribution'].mean():+.2f} for the {len(flexible)} flexible (>= 0.3 rotatable bonds per heavy atom) and "
        f"{rigid['attribution'].mean():+.2f} for the {len(rigid)} rigid ones"
    )


def polymer_flexibility(experiment: str = "tg_random") -> None:
    """The same question on the measured Tg of the training polymers (repeat units as PSMILES)."""
    file = ROOT / "datasets" / "tg_train.csv"
    if not file.exists():
        return
    data = pd.read_csv(file)
    smiles = data["PSMILES"]
    data["rot_per"] = smiles.map(rotatable_bonds) / smiles.map(heavy_atoms)
    data["fsp3"] = smiles.map(fraction_csp3)
    data = data.dropna(subset=["fsp3"])
    say(f"\n#### {experiment}: Tg, Fsp3 and rotatable bonds of the {len(data)} training polymers\n")
    for name, column in (("Fsp3", "fsp3"), ("rotatable bonds per heavy atom", "rot_per")):
        r = spearmanr(data[column], data["Tg(K)"])
        say(f"- Tg vs {name}: ρ = {r.statistic:+.2f} (p {'' if r.pvalue < 1e-100 else '= '}{format_p(r.pvalue)})")
    say(f"- rotatable bonds per heavy atom vs Fsp3: ρ = {spearmanr(data['rot_per'], data['fsp3']).statistic:+.2f}")
    for name, column, control in (("Fsp3", "fsp3", "rot_per"), ("rotatable bonds per heavy atom", "rot_per", "fsp3")):
        rho, p = partial_spearman(data, column, [control], "Tg(K)")
        say(f"- Tg vs {name}, controlling for the other: partial ρ = {rho:+.2f} (p {'' if p < 1e-100 else '= '}{format_p(p)})")


# ---------------------------------------------------------------------------
# 4. Property extrapolation
# ---------------------------------------------------------------------------


def property_extrapolation() -> None:
    if not (exists("tg_target_property") and exists("tg_random")):
        return
    say("\n### Property extrapolation: target_property vs random split\n")
    rows = []
    for name in ("tg_random", "tg_target_property"):
        path = RESULTS / name
        data_cfg, repr_cfg = configs(path)
        data = load_training_dataset(path, data_cfg)
        split = load_split_ids(path)["1"]
        y = data[data_cfg.target_variable_col]
        # What the TML models were trained on (validation only if included).
        ref = reference_ids(split, TML, path)
        test = split["test"]
        fp = AD_FP(data, data_cfg, repr_cfg)
        domain = KNNApplicabilityDomain().fit(fp.loc[ref].to_numpy())
        inside = domain.score(fp.loc[test].to_numpy())["in_domain"].mean()
        metrics = json.loads((path / "ml_results" / "metrics.json").read_text())
        for model in metrics["1"]:
            mae = np.mean([metrics[s][model]["Test"]["mae"] for s in metrics])
            r2 = np.mean([metrics[s][model]["Test"]["r2"] for s in metrics])
            rows.append(
                {
                    "split": name.removeprefix("tg_"),
                    "model": model,
                    "test MAE": mae,
                    "test R²": r2,
                    "test Tg outside training range": float(
                        ((y.loc[test] > y.loc[ref].max()) | (y.loc[test] < y.loc[ref].min())).mean()
                    ),
                    "test polymers in AD (Ruzicka)": inside,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tg_property_extrapolation.csv", index=False)
    common = sorted(set.intersection(*(set(g["model"]) for _, g in table.groupby("split"))))
    say(table[table["model"].isin(common)].round(3).to_markdown(index=False) + "\n")


RATIO_ENCODINGS = {
    "snr_random": "ratio-weighted descriptors",
    "snr_ratio_features": "ratios as columns",
    "snr_ratio_none": "no ratios",
}
GNN_WEIGHTINGS = ["per_monomer_pooling", "before_pooling", "before_mpp", "no_weighting"]


def ratio_ablation() -> None:
    runs = {
        **{label: name for name, label in RATIO_ENCODINGS.items()},
        **{f"GCN · {w}": f"snr_gnn_{w}" for w in GNN_WEIGHTINGS},
    }
    runs = {
        label: name
        for label, name in runs.items()
        if (RESULTS / name / "ml_results" / "metrics.json").exists()
    }
    if not runs:
        say("_(skipped: no ablation results)_")
        return
    splits = {
        n: json.loads((RESULTS / n / "split_indices.json").read_text()) for n in runs.values()
    }
    first = next(iter(splits.values()))
    if any(s["test"] != first["test"] or s["train"] != first["train"] for s in splits.values()):
        say("_(ablation runs do not share their splits; paired tests skipped)_")
        return
    sizes = mean_split_sizes(first)
    ratio = sizes["Test"] / sizes["Training"]

    series: dict[str, dict[str, list[float]]] = {}  # model → {encoding: MAE per split}
    rows = []
    for label, name in runs.items():
        metrics = json.loads((RESULTS / name / "ml_results" / "metrics.json").read_text())
        for model in metrics["1"]:
            mae = [metrics[s][model]["Test"]["mae"] for s in metrics]
            r2 = [metrics[s][model]["Test"]["r2"] for s in metrics]
            group = "GCN" if label.startswith("GCN") else model
            series.setdefault(group, {})[label] = mae
            rows.append(
                {
                    "model": group,
                    "ratio encoding": label,
                    "test MAE": np.mean(mae),
                    "MAE sd": np.std(mae),
                    "test R²": np.mean(r2),
                    "R² sd": np.std(r2),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "snr_ratio_ablation.csv", index=False)
    say("\n### SNR: how the molar ratios are given to the models\n")
    say(table.round(4).to_markdown(index=False) + "\n")

    groups = [g for g, enc in series.items() if len(enc) > 1]
    fig, axes = plt.subplots(1, len(groups), figsize=(3.6 * len(groups), 3.6), squeeze=False)
    for ax, group in zip(axes[0], groups):
        p, names = metrics_pvalue_matrix(
            series[group], test="corrected_ttest", test_train_ratio=ratio
        )
        p = correct_pvalue_matrix(p, "holm")
        pvalue_heatmap(ax, p, names, group)
        best = min(names, key=lambda n: np.mean(series[group][n]))
        worse = [n for n in names if n != best and p[names.index(best), names.index(n)] < ALPHA]
        say(f"- **{group}**: best {best}; significantly worse: {', '.join(worse) or 'none'}.")
    fig.suptitle(
        "Nadeau–Bengio on test MAE across ratio encodings (Holm)", fontsize=9, x=0.01, ha="left"
    )
    fig.tight_layout()
    fig.savefig(OUT / "snr_ratio_ablation_pvalues.png", dpi=150)
    plt.close(fig)


def AD_FP(data: pd.DataFrame, data_cfg: DataConfig, repr_cfg: RepresentationConfig) -> pd.DataFrame:
    """Default count-Morgan fingerprints of the applicability domain."""
    from polynet.config.schemas import ApplicabilityDomainConfig

    fp = ApplicabilityDomainConfig().fingerprint
    return pd.DataFrame(
        polymer_count_fingerprints(
            data, data_cfg.smiles_cols, repr_cfg.weights_col, fp.fingerprint, fp.settings()
        ),
        index=data.index,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    say("# PolyNet case studies — results\n")
    say("## 1. Interpolation vs extrapolation")
    for dataset in ("tg", "snr"):
        split_comparison(dataset)
    new_data_comparison("tg_random", "tg_new.csv")
    say("\n## 2. Applicability domain: Ruzicka on count Morgan vs Euclidean on model inputs")
    ad_comparison("tg_random", "tg_new.csv", "new scaffold")
    ad_comparison("snr_random", "snr_new.csv", "new formulation")
    say("\n## 3. Explainability vs known structure–Tg relationships")
    shap_check("tg_random")
    masking_check("tg_random")
    fragment_scan("tg_random")
    polymer_flexibility("tg_random")
    say("\n## 4. Property extrapolation")
    property_extrapolation()
    say("\n## 5. Molar-ratio ablation")
    ratio_ablation()
    (OUT / "summary.md").write_text("\n".join(summary) + "\n")
    print(f"\nWrote {OUT / 'summary.md'} and the tables/figures next to it.")


if __name__ == "__main__":
    main()
