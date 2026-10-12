# PolyNet case studies

The experiments of the PolyNet paper, set up the way a user would run them: PolyNet
installed from PyPI, one YAML config per experiment, run with `polynet run`. Use this
repository to reproduce the paper's figures, or as a worked example of PolyNet on your
own data.

Two case studies:

- **Glass transition temperature (Tg) of homopolymers.** How the data split changes
  which model looks best, how the applicability domain flags unreliable
  predictions on new polymers, and what the model explanations show.
- **¹⁹F MRI signal-to-noise ratio (SNR) of copolymers.** How to give the models the
  molar ratios of the monomers, and the applicability domain on new formulations.

## Repository layout

```
configs/      one PolyNet YAML config per experiment
datasets/     training and held-out ("new") datasets, built by scripts/prepare_data.py
scripts/
  prepare_data.py       builds datasets/ from PolyNet's built-in benchmarks
  run_experiments.sh    runs every experiment, then the analysis and the figures
  analyse_results.py    tables and a written summary   -> analysis/
  make_figures.py       paper figures (PDF + PNG)      -> figures/
analysis/     summary.md and CSV tables of the results
figures/      paper figures
results/      raw experiment outputs (not in git, several GB)
```

## 1. Install

```bash
conda env create -f environment.yml
```

```bash
conda activate polynet-case-studies
```

The datasets are written as PSMILES, which PolyNet canonicalises with
`canonicalize-psmiles` (non-commercial licence, so it is installed separately):

```bash
polynet install-psmiles
```

`environment.yml` installs PolyNet 1.0.3 and lets pip choose its dependencies;
`requirements-lock.txt` lists the exact versions the results were checked with
(`pip install -r requirements-lock.txt` inside a Python 3.11 environment).

Check the installation:

```bash
polynet check
```

## 2. Datasets

`datasets/` is already included. To rebuild it from PolyNet's built-in benchmarks
(`curated_tg` is downloaded once, so internet is needed):

```bash
python scripts/prepare_data.py
```

Each benchmark is split once into a training pool, from which every experiment draws
its own repeated train/validation/test splits, and a new dataset that plays the
role of a user's unseen polymers:

| File | Polymers | Content |
|---|---|---|
| `tg_train.csv` | 3,000 | homopolymers sampled from the curated Tg benchmark |
| `tg_new.csv` | 739 | 589 with Bemis–Murcko scaffolds absent from training (same elements) + 150 familiar |
| `snr_train.csv` | 326 | copolymers of six acrylate monomers with < 30 % of the fluorinated monomer 1 |
| `snr_new.csv` | 92 | 52 formulations with ≥ 30 % of monomer 1 + 40 familiar |

The new datasets keep the measured target, to score the predictions, and a `Group`
column (`familiar`, `new scaffold`, `new formulation`) that PolyNet ignores.

## 3. Run the experiments

Each experiment is a single command, run from the repository root:

```bash
polynet run --config configs/snr_random.yaml
```

Or run all of them, followed by the analysis and the figures, with logs in
`results/logs/` (convenient inside `tmux`):

```bash
bash scripts/run_experiments.sh
```

| Config | Data | Split (repeats) | Models | Also |
|---|---|---|---|---|
| `tg_random.yaml` | Tg | random (10) | RF, XGBoost × RDKit, Morgan, PolyMetriX; GCN, GAT | SHAP and GNN fragment explanations; predicts `tg_new.csv` with the applicability domain |
| `tg_kmeans.yaml` | Tg | k-means clusters (10) | as `tg_random` | |
| `tg_target_property.yaml` | Tg | target property (3) | RF, XGBoost × RDKit, Morgan, PolyMetriX | |
| `snr_random.yaml` | SNR | random (10) | RF, XGBoost, linear × RDKit, Morgan (ratio-weighted) | predicts `snr_new.csv` with the applicability domain |
| `snr_kmeans.yaml` | SNR | k-means clusters (10) | as `snr_random` | |
| `snr_ratio_features.yaml` | SNR | as `snr_random` | as `snr_random` | molar ratios as plain columns |
| `snr_ratio_none.yaml` | SNR | as `snr_random` | as `snr_random` | no molar ratios |
| `snr_gnn_<weighting>.yaml` | SNR | as `snr_random` | GCN | one monomer-weighting strategy each: `per_monomer_pooling`, `before_pooling`, `before_mpp`, `no_weighting` |

All hyperparameters are fixed (no optimisation). Run times for the paper results:
about 1 min for each SNR experiment without GNNs and for `tg_target_property`,
2–5 h for each `snr_gnn_*` experiment, 2 h for `tg_random` and 17 h for `tg_kmeans`;
the experiments with GNNs dominate. A CUDA GPU is used automatically when available.
For a quick test of the whole pipeline, add `--epochs 3`.

Each experiment writes to `results/<experiment>/` with PolyNet's usual layout:
models, data splits, predictions, metrics, plots, explanations and, for `tg_random`
and `snr_random`, `unseen_predictions/` with the predictions on the new dataset and
their applicability domain. To browse an experiment in the GUI, copy its folder into
`~/PolyNetExperiments/` and run `polynet`.

## 4. Analysis and figures

```bash
python scripts/analyse_results.py
```

```bash
python scripts/make_figures.py
```

`analysis/summary.md` describes the results in words, with the tables in
`analysis/*.csv`. The figures use PolyNet's own tools (applicability domain,
statistical tests, parity and p-value plots) plus matplotlib, seaborn and RDKit:

| File | Paper figure |
|---|---|
| `figures/fig1_splitting` | Figure 9 |
| `figures/fig3_applicability_domain_tg` | Figure 10 |
| `figures/fig4_explainability` | Figure 11 |
| `figures/fig6_ratio_ablation` | Figure 12 |
| `figures/fig3_applicability_domain_snr` | Figure 13 |
| `figures/fig2_error_vs_similarity`, `figS_*` | not in the paper |

Both scripts only need `results/` and `datasets/`, and skip experiments that have
not been run. Test-set similarities are cached in `results/.cache/`; delete it after
re-running an experiment.

## Citation

If you use PolyNet, please cite it (see the
[PolyNet repository](https://github.com/Biomaterials-for-Medical-Devices-AI/PolyNet#citing-polynet)).
The SNR data come from:

- Reis, M. et al. Machine-Learning-Guided Discovery of ¹⁹F MRI Agents Enabled by
  Automated Copolymer Synthesis. *J. Am. Chem. Soc.* **143**, 17677–17689 (2021).
- Tao, L., Arbaugh, T., Byrnes, J., Varshney, V. & Li, Y. Unified machine learning
  protocol for copolymer structure-property predictions. *STAR Protocols* **3** (2022).

The Tg data are the curated Tg dataset distributed with
[PolyMetriX](https://github.com/lamalab-org/PolyMetriX).

## Licence

MIT, see [LICENSE](LICENSE).
