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
  fragment_descriptors.py  fragment descriptors (rotatable bonds, polarity) used by the two scripts below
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

`environment.yml` requests PolyNet 1.0.4 and lets pip choose its dependencies.
`requirements-lock.txt` is an older Python 3.11 dependency snapshot that still
pins PolyNet 1.0.3; it is not a lock file for the current environment.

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
| `snr_explain.yaml` | SNR | as `snr_random` | GCN (per-monomer pooling), random forest × RDKit | explains one model of each kind: GNN fragment masking and SHAP, global and for polymer 365 |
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
`analysis/*.csv`. For the Tg explanations it also tests what drives the GNN fragment
attributions (`analysis/tg_random_fragment_*.csv`): rotatable bonds, ring content and
polarity descriptors, with p-values corrected across the descriptor × subset
combinations scanned. The figures use PolyNet's own tools (applicability domain,
statistical tests, parity and p-value plots) plus matplotlib, seaborn and RDKit.
The table lists the generated figure stems; each has a PDF and PNG.

| File | Paper figure |
|---|---|
| `figures/fig4_evaluation_outputs` | Figure 4: Tg test-set parity, split-1 GCN learning curve, MAE across ten random splits, and corrected pairwise p-values |
| `figures/fig5_explain_gnn` | Figure 5: SNR GCN fragment attributions, global and for one polymer |
| `figures/fig6_explain_tml` | Figure 6: SNR random-forest/RDKit SHAP values, global top eight and local |
| `figures/fig8_splitting` | Figure 8: model performance and split comparisons |
| `figures/fig9_applicability_domain_tg` | Figure 9: Tg external-error and applicability-domain results |
| `figures/fig10_explainability` | Figure 10: Tg SHAP and GCN fragment attribution results |
| `figures/fig11_ratio_ablation` | Figure 11: SNR molar-ratio handling strategies |
| `figures/fig12_applicability_domain_snr` | Figure 12: SNR external-error and applicability-domain results; panel c has five estimate-eligible bins and a separate no-estimate group |
| `figures/FigS1_GNNGlobalExplanations` | Figure S1: bar and strip versions of Figure 5a, plus the ranked fragment structures |
| `figures/FigS2_TMLGlobalExplanations` | Figure S2: bar and violin versions of Figure 6a |
| `figures/FigS3_TMLLocalExplanations` | Figure S3: force and bar versions of Figure 6b |
| `figures/figS10_pvalues_tg` | Figure S10: Tg pairwise p-values |
| `figures/figS11_estimated_vs_observed_error_tg` | Figure S11: internal estimated versus observed external Tg error |
| `figures/figS12_attribution_vs_flexibility` | Figure S12: Tg fragment attribution versus flexibility descriptors |
| `figures/figS13_tg_vs_size_fsp3` | Figure S13: Tg, repeat-unit size, Fsp3 and rotatable-bond density |
| `figures/figS14_shared_outlier_structures` | Figure S14: example structures of the shared Fsp3/Tg outliers |
| `figures/figS15_pvalues_snr` | Figure S15: SNR pairwise p-values |
| `figures/figS16_estimated_vs_observed_error_snr` | Figure S16: internal estimated versus observed external SNR error |

The Fsp3 and rotatable-bond analysis behind Figures S13 and S14 is described in
`analysis/si_text_fsp3_vs_rotatable_bonds.md` (draft SI text and captions for S13 and S14).
Draft captions for the error-estimate comparisons are in
`analysis/figS11_estimated_vs_observed_error_tg.md` and
`analysis/figS16_estimated_vs_observed_error_snr.md`.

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
