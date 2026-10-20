# PolyNet case studies — results

## 1. Interpolation vs extrapolation

### TG: test performance over repeated splits

- **random** (10 splits): best xgboost-morgan (MAE 30.4); 7/28 model pairs differ significantly; significantly worse than the best: random_forest-rdkit, xgboost-rdkit, random_forest-polymetrix.
- **kmeans** (10 splits): best GAT (MAE 35.8); 0/28 model pairs differ significantly; significantly worse than the best: none.

| model                    |   kmeans |   random |   MAE increase (kmeans / random) |
|:-------------------------|---------:|---------:|---------------------------------:|
| GAT                      |   35.783 |   30.742 |                            1.164 |
| GCN                      |   36.631 |   31.453 |                            1.165 |
| xgboost-polymetrix       |   37.647 |   30.871 |                            1.219 |
| xgboost-morgan           |   37.679 |   30.378 |                            1.24  |
| random_forest-morgan     |   38.843 |   30.704 |                            1.265 |
| random_forest-polymetrix |   39.851 |   32.962 |                            1.209 |
| xgboost-rdkit            |   40.015 |   32.574 |                            1.228 |
| random_forest-rdkit      |   41.39  |   34.289 |                            1.207 |


### SNR: test performance over repeated splits

- **random** (10 splits): best xgboost-morgan (MAE 0.00639); 4/15 model pairs differ significantly; significantly worse than the best: linear_regression-rdkit, linear_regression-morgan.
- **kmeans** (10 splits): best linear_regression-rdkit (MAE 0.0146); 0/15 model pairs differ significantly; significantly worse than the best: none.

| model                    |   kmeans |   random |   MAE increase (kmeans / random) |
|:-------------------------|---------:|---------:|---------------------------------:|
| linear_regression-rdkit  |    0.015 |    0.011 |                            1.279 |
| linear_regression-morgan |    0.015 |    0.011 |                            1.279 |
| xgboost-morgan           |    0.016 |    0.006 |                            2.472 |
| xgboost-rdkit            |    0.018 |    0.009 |                            1.937 |
| random_forest-morgan     |    0.019 |    0.008 |                            2.431 |
| random_forest-rdkit      |    0.019 |    0.009 |                            2.107 |


### tg_random: ensembles on the held-out new data

- **familiar**: best xgboost-morgan (MAE 30.1); significantly worse: 2/8 (random forest-morgan, random forest-rdkit).
- **new scaffold**: best xgboost-polymetrix (MAE 28.3); significantly worse: 3/8 (random forest-polymetrix, random forest-rdkit, xgboost-rdkit).

|                          |   familiar |   new scaffold |
|:-------------------------|-----------:|---------------:|
| xgboost-polymetrix       |     31.549 |         28.26  |
| GNN                      |     30.342 |         29.014 |
| GAT                      |     30.315 |         29.193 |
| xgboost-morgan           |     30.114 |         29.393 |
| GCN                      |     31.201 |         29.902 |
| random forest-morgan     |     32.949 |         31.347 |
| random forest-polymetrix |     35.619 |         31.894 |
| xgboost-rdkit            |     32.247 |         34.698 |
| random forest-rdkit      |     37.022 |         38.196 |


## 2. Applicability domain: Ruzicka on count Morgan vs Euclidean on model inputs

### tg_random: applicability domain on the new data

| model                    | domain                   |   spearman(score, |error|) |   AUROC top-25% errors |   AUROC new vs familiar |   in domain: familiar |   in domain: new |   MAE in |   MAE out |   spearman(ensemble std, |error|) |
|:-------------------------|:-------------------------|---------------------------:|-----------------------:|------------------------:|----------------------:|-----------------:|---------:|----------:|----------------------------------:|
| random forest-morgan     | Ruzicka · count Morgan   |                      0.353 |                  0.717 |                   0.494 |                 0.687 |            0.705 |   25.011 |    47.286 |                             0.317 |
| random forest-morgan     | Euclidean · model inputs |                      0.277 |                  0.675 |                   0.611 |                 0.753 |            0.589 |   25.49  |    41.865 |                             0.317 |
| random forest-polymetrix | Ruzicka · count Morgan   |                      0.365 |                  0.726 |                   0.494 |                 0.687 |            0.705 |   26.953 |    46.002 |                             0.357 |
| random forest-polymetrix | Euclidean · model inputs |                      0.236 |                  0.657 |                   0.552 |                 0.793 |            0.733 |   30.003 |    40.408 |                             0.357 |
| random forest-rdkit      | Ruzicka · count Morgan   |                      0.416 |                  0.735 |                   0.494 |                 0.687 |            0.705 |   29.669 |    57.385 |                             0.368 |
| random forest-rdkit      | Euclidean · model inputs |                      0.214 |                  0.614 |                   0.579 |                 0.82  |            0.783 |   36.28  |    44.278 |                             0.368 |
| xgboost-morgan           | Ruzicka · count Morgan   |                      0.344 |                  0.715 |                   0.494 |                 0.687 |            0.705 |   24.084 |    42.328 |                             0.32  |
| xgboost-morgan           | Euclidean · model inputs |                      0.285 |                  0.685 |                   0.611 |                 0.753 |            0.589 |   23.638 |    39.271 |                             0.32  |
| xgboost-polymetrix       | Ruzicka · count Morgan   |                      0.335 |                  0.688 |                   0.494 |                 0.687 |            0.705 |   24.432 |    39.466 |                             0.333 |
| xgboost-polymetrix       | Euclidean · model inputs |                      0.191 |                  0.623 |                   0.552 |                 0.793 |            0.733 |   27.278 |    33.762 |                             0.333 |
| xgboost-rdkit            | Ruzicka · count Morgan   |                      0.395 |                  0.73  |                   0.494 |                 0.687 |            0.705 |   26.667 |    51.86  |                             0.402 |
| xgboost-rdkit            | Euclidean · model inputs |                      0.217 |                  0.604 |                   0.579 |                 0.82  |            0.783 |   32.725 |    39.763 |                             0.402 |
| GAT                      | Ruzicka · count Morgan   |                      0.305 |                  0.653 |                   0.494 |                 0.687 |            0.705 |   24.493 |    40.971 |                             0.335 |
| GCN                      | Ruzicka · count Morgan   |                      0.298 |                  0.68  |                   0.494 |                 0.687 |            0.705 |   24.637 |    43.124 |                             0.334 |
| GNN                      | Ruzicka · count Morgan   |                      0.299 |                  0.662 |                   0.494 |                 0.687 |            0.705 |   24.045 |    41.561 |                             0.356 |

Mean over models:

| domain                   |   spearman(score, |error|) |   AUROC top-25% errors |
|:-------------------------|---------------------------:|-----------------------:|
| Euclidean · model inputs |                      0.237 |                  0.643 |
| Ruzicka · count Morgan   |                      0.346 |                  0.701 |


### snr_random: applicability domain on the new data

| model                    | domain                   |   spearman(score, |error|) |   AUROC top-25% errors |   AUROC new vs familiar |   in domain: familiar |   in domain: new |   MAE in |   MAE out |   spearman(ensemble std, |error|) |
|:-------------------------|:-------------------------|---------------------------:|-----------------------:|------------------------:|----------------------:|-----------------:|---------:|----------:|----------------------------------:|
| linear regression-morgan | Ruzicka · count Morgan   |                      0.493 |                  0.844 |                   0.986 |                 0.775 |                0 |    0.006 |     0.016 |                             0.413 |
| linear regression-morgan | Euclidean · model inputs |                      0.528 |                  0.867 |                   0.995 |                 0.8   |                0 |    0.006 |     0.016 |                             0.413 |
| linear regression-rdkit  | Ruzicka · count Morgan   |                      0.493 |                  0.844 |                   0.986 |                 0.775 |                0 |    0.006 |     0.016 |                             0.413 |
| linear regression-rdkit  | Euclidean · model inputs |                      0.501 |                  0.855 |                   0.996 |                 0.775 |                0 |    0.006 |     0.016 |                             0.413 |
| random forest-morgan     | Ruzicka · count Morgan   |                      0.514 |                  0.744 |                   0.986 |                 0.775 |                0 |    0.003 |     0.017 |                             0.484 |
| random forest-morgan     | Euclidean · model inputs |                      0.501 |                  0.726 |                   0.995 |                 0.8   |                0 |    0.003 |     0.018 |                             0.484 |
| random forest-rdkit      | Ruzicka · count Morgan   |                      0.732 |                  0.795 |                   0.986 |                 0.775 |                0 |    0.004 |     0.018 |                             0.61  |
| random forest-rdkit      | Euclidean · model inputs |                      0.746 |                  0.802 |                   0.996 |                 0.775 |                0 |    0.004 |     0.018 |                             0.61  |
| xgboost-morgan           | Ruzicka · count Morgan   |                      0.778 |                  0.821 |                   0.986 |                 0.775 |                0 |    0.002 |     0.022 |                             0.768 |
| xgboost-morgan           | Euclidean · model inputs |                      0.749 |                  0.785 |                   0.995 |                 0.8   |                0 |    0.002 |     0.022 |                             0.768 |
| xgboost-rdkit            | Ruzicka · count Morgan   |                      0.715 |                  0.824 |                   0.986 |                 0.775 |                0 |    0.003 |     0.019 |                             0.691 |
| xgboost-rdkit            | Euclidean · model inputs |                      0.74  |                  0.834 |                   0.996 |                 0.775 |                0 |    0.003 |     0.019 |                             0.691 |

Mean over models:

| domain                   |   spearman(score, |error|) |   AUROC top-25% errors |
|:-------------------------|---------------------------:|-----------------------:|
| Euclidean · model inputs |                      0.627 |                  0.812 |
| Ruzicka · count Morgan   |                      0.621 |                  0.812 |


## 3. Explainability vs known structure–Tg relationships

### tg_random: SHAP of the random forest on RDKit descriptors

| feature           |   mean |SHAP| |   direction (rho value~SHAP) |   expected |
|:------------------|--------------:|-----------------------------:|-----------:|
| FractionCSP3      |         0.495 |                       -0.953 |         -1 |
| fr_bicyclic       |         0.146 |                        0.774 |        nan |
| NumAliphaticRings |         0.121 |                        0.832 |        nan |
| BertzCT           |         0.073 |                        0.85  |          1 |
| NumRotatableBonds |         0.044 |                       -0.856 |         -1 |
| Kappa3            |         0.019 |                       -0.942 |        nan |
| PEOE_VSA14        |         0.019 |                       -0.834 |        nan |
| SPS               |         0.019 |                        0.858 |        nan |
| VSA_EState4       |         0.018 |                        0.855 |        nan |
| MaxAbsEStateIndex |         0.017 |                        0.877 |        nan |
| fr_unbrch_alkane  |         0.016 |                       -0.778 |        nan |
| SlogP_VSA8        |         0.016 |                        0.568 |        nan |
| SMR_VSA6          |         0.014 |                       -0.699 |        nan |
| SlogP_VSA2        |         0.013 |                       -0.805 |        nan |
| NumAmideBonds     |         0.013 |                        0.821 |        nan |

Descriptors with an established relationship to Tg kept after feature selection: 5; SHAP direction agrees with it for 5/5 (FractionCSP3, BertzCT, NumRotatableBonds, TPSA, NHOHCount).

### tg_random: GNN fragment attributions (BRICS masking)

- **GCN** (50 fragments seen ≥ 10 times): aromatic atom fraction ρ=+0.51 (expected +), sp3 carbon fraction ρ=-0.54 (expected −), rotatable bonds / heavy atom ρ=-0.66 (expected −), H-bond donors ρ=+0.16 (expected +)
  - raise Tg most: `C1C2CC3CC1CC(C2)C3`, `O=C1CCC(=O)N1`, `c1ccc2ocnc2c1`, `C1CC2CCC1C2`, `O=C1NC(=O)c2ccccc21`
  - lower Tg most: `CCCCCCCCCCC`, `CCCCCCCCCCCC`, `CCCCCCCCCC`, `CCCCCCCCC=O`, `CCCCC=O`

### tg_random: what drives the fragment attributions (46 fragments with ≥ 2 heavy atoms)

- all fragments, rot: ρ = -0.78 (p = 2.3e-10)
- all fragments, rot_per_heavy: ρ = -0.80 (p = 3.7e-11)
- all fragments, rings: ρ = +0.74 (p = 4.6e-09)
- all fragments, het_frac: ρ = +0.31 (p = 3.4e-02)
- all fragments, n_het: ρ = +0.40 (p = 5.7e-03)
- aromatic fragments (n = 17), heteroatom fraction: ρ = +0.75 (p = 0.001; p = 0.020 corrected for the 177 descriptor × subset combinations scanned)
- strongest combinations after correction:
  - non-aromatic (n = 29), rot: ρ = -0.85, corrected p = 0.001
  - flexible (>= 1 rotatable bond) (n = 28), rot_per_heavy: ρ = -0.85, corrected p = 0.001
  - non-aromatic (n = 29), rot_per_heavy: ρ = -0.84, corrected p = 0.002
  - flexible (>= 1 rotatable bond) (n = 28), rot: ρ = -0.82, corrected p = 0.004
  - acyclic (n = 25), rot: ρ = -0.82, corrected p = 0.004

#### tg_random: Fsp3 or rotatable bonds? (46 fragments)

- Fsp3 vs rotatable bonds per heavy atom: ρ = +0.67
- attribution vs Fsp3: ρ = -0.55 (p = 8.3e-05)
- attribution vs rotatable bonds per heavy atom: ρ = -0.80 (p = 3.7e-11)
- attribution vs Fsp3, controlling for the other: partial ρ = +0.10 (p = 0.518; 95 % bootstrap interval -0.27 to +0.40)
- attribution vs rotatable bonds per heavy atom, controlling for the other: partial ρ = -0.64 (p = 1.4e-06; 95 % bootstrap interval -0.84 to -0.32)
- fully saturated fragments (Fsp3 = 1, n = 19): attribution from -0.63 to +0.75, ρ with rotatable bonds per heavy atom = -0.87; mean attribution -0.24 for the 14 flexible (>= 0.3 rotatable bonds per heavy atom) and +0.19 for the 5 rigid ones

#### tg_random: Tg, Fsp3 and rotatable bonds of the 3000 training polymers

- Tg vs Fsp3: ρ = -0.73 (p < 1e-100)
- Tg vs rotatable bonds per heavy atom: ρ = -0.80 (p < 1e-100)
- rotatable bonds per heavy atom vs Fsp3: ρ = +0.81
- Tg vs Fsp3, controlling for the other: partial ρ = -0.12 (p = 3.1e-11)
- Tg vs rotatable bonds per heavy atom, controlling for the other: partial ρ = -0.52 (p < 1e-100)

## 4. Property extrapolation

### Property extrapolation: target_property vs random split

| split           | model                    |   test MAE |   test R² |   test Tg outside training range |   test polymers in AD (Ruzicka) |
|:----------------|:-------------------------|-----------:|----------:|---------------------------------:|--------------------------------:|
| random          | random_forest-rdkit      |     34.289 |     0.82  |                                0 |                           0.642 |
| random          | xgboost-rdkit            |     32.574 |     0.836 |                                0 |                           0.642 |
| random          | random_forest-polymetrix |     32.962 |     0.833 |                                0 |                           0.642 |
| random          | xgboost-polymetrix       |     30.871 |     0.845 |                                0 |                           0.642 |
| random          | random_forest-morgan     |     30.704 |     0.849 |                                0 |                           0.642 |
| random          | xgboost-morgan           |     30.378 |     0.854 |                                0 |                           0.642 |
| target_property | random_forest-rdkit      |    143.263 |   -14.857 |                                1 |                           0.489 |
| target_property | xgboost-rdkit            |    136.963 |   -13.584 |                                1 |                           0.489 |
| target_property | random_forest-polymetrix |    138.413 |   -13.822 |                                1 |                           0.489 |
| target_property | xgboost-polymetrix       |    133.845 |   -13.009 |                                1 |                           0.489 |
| target_property | random_forest-morgan     |    136.916 |   -13.464 |                                1 |                           0.489 |
| target_property | xgboost-morgan           |    135.331 |   -13.178 |                                1 |                           0.489 |


## 5. Molar-ratio ablation

### SNR: how the molar ratios are given to the models

| model                    | ratio encoding             |   test MAE |   MAE sd |   test R² |   R² sd |
|:-------------------------|:---------------------------|-----------:|---------:|----------:|--------:|
| random_forest-rdkit      | ratio-weighted descriptors |     0.0091 |   0.0018 |    0.9565 |  0.0172 |
| xgboost-rdkit            | ratio-weighted descriptors |     0.0093 |   0.0025 |    0.9492 |  0.0298 |
| linear_regression-rdkit  | ratio-weighted descriptors |     0.0114 |   0.0008 |    0.9306 |  0.0076 |
| random_forest-morgan     | ratio-weighted descriptors |     0.0077 |   0.0017 |    0.9712 |  0.0064 |
| xgboost-morgan           | ratio-weighted descriptors |     0.0064 |   0.0012 |    0.9738 |  0.0127 |
| linear_regression-morgan | ratio-weighted descriptors |     0.0114 |   0.0008 |    0.9306 |  0.0076 |
| random_forest-rdkit      | ratios as columns          |     0.0152 |   0.0022 |    0.8858 |  0.039  |
| xgboost-rdkit            | ratios as columns          |     0.0125 |   0.0018 |    0.9164 |  0.0251 |
| linear_regression-rdkit  | ratios as columns          |     0.0114 |   0.0008 |    0.9306 |  0.0076 |
| random_forest-morgan     | ratios as columns          |     0.0152 |   0.0022 |    0.8858 |  0.039  |
| xgboost-morgan           | ratios as columns          |     0.0125 |   0.0018 |    0.9164 |  0.0251 |
| linear_regression-morgan | ratios as columns          |     0.0114 |   0.0008 |    0.9306 |  0.0076 |
| random_forest-rdkit      | no ratios                  |     0.0528 |   0.0068 |   -0.0308 |  0.0265 |
| xgboost-rdkit            | no ratios                  |     0.0528 |   0.0069 |   -0.0307 |  0.026  |
| linear_regression-rdkit  | no ratios                  |     0.0528 |   0.0069 |   -0.0307 |  0.026  |
| random_forest-morgan     | no ratios                  |     0.0528 |   0.0068 |   -0.0308 |  0.0265 |
| xgboost-morgan           | no ratios                  |     0.0528 |   0.0069 |   -0.0307 |  0.026  |
| linear_regression-morgan | no ratios                  |     0.0528 |   0.0069 |   -0.0307 |  0.026  |
| GCN                      | GCN · per_monomer_pooling  |     0.0057 |   0.0019 |    0.9844 |  0.0063 |
| GCN                      | GCN · before_pooling       |     0.0073 |   0.0033 |    0.9725 |  0.0137 |
| GCN                      | GCN · before_mpp           |     0.0075 |   0.0017 |    0.9639 |  0.021  |
| GCN                      | GCN · no_weighting         |     0.0499 |   0.0072 |    0.1745 |  0.1054 |

- **random_forest-rdkit**: best ratio-weighted descriptors; significantly worse: ratios as columns, no ratios.
- **xgboost-rdkit**: best ratio-weighted descriptors; significantly worse: ratios as columns, no ratios.
- **linear_regression-rdkit**: best ratio-weighted descriptors; significantly worse: no ratios.
- **random_forest-morgan**: best ratio-weighted descriptors; significantly worse: ratios as columns, no ratios.
- **xgboost-morgan**: best ratio-weighted descriptors; significantly worse: ratios as columns, no ratios.
- **linear_regression-morgan**: best ratio-weighted descriptors; significantly worse: no ratios.
- **GCN**: best GCN · per_monomer_pooling; significantly worse: GCN · no_weighting.
