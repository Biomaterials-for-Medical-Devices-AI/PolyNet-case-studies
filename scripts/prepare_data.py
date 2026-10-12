"""
scripts/prepare_data.py
=======================
Build the datasets of the PolyNet case studies from the two built-in
benchmarks (``curated_tg`` and ``fluorine_mri_snr``).

Each dataset is split once into a *training pool* (used by the experiments,
which draw their own repeated train/validation/test splits from it) and a
*new dataset* that plays the user's unseen data at deployment:

- **Tg — new scaffolds.** Polymers are grouped by the Bemis–Murcko scaffold of
  their repeat unit. Whole scaffold groups are held out, so none of their
  scaffolds occurs in training, and only polymers whose elements all occur in
  the training pool are kept (same atom types, new ring systems). A random
  batch of polymers whose scaffolds stay in training is held out too
  ("familiar"). The training pool is then subsampled to ``--n-train``
  polymers to keep the GNN runs short (``--n-train 0`` keeps all).
- **SNR — new formulations.** Every polymer is a copolymer of the same six
  monomers. Formulations with >= 30 % of the fluorinated monomer 1 are held
  out (training explored lower loadings only), plus a random familiar batch.

Outputs (in ``datasets/``): ``tg_train.csv``, ``tg_new.csv``,
``snr_train.csv``, ``snr_new.csv``. The new datasets keep the measured target
(to score predictions) and a ``Group`` column (``familiar`` / ``new scaffold``
/ ``new formulation``) that PolyNet ignores.

Usage (from the repository root)::

    python scripts/prepare_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from polynet.data.creator import DatasetCreator

RDLogger.DisableLog("rdApp.*")
OUT_DIR = Path(__file__).resolve().parents[1] / "datasets"
SEED = 0


def scaffold_and_elements(psmiles: str) -> tuple[str | None, frozenset[str]]:
    """Murcko scaffold of the repeat unit ("" if acyclic) and its elements (no [*])."""
    mol = Chem.MolFromSmiles(psmiles)
    if mol is None:
        return None, frozenset()
    elements = frozenset(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 0)
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:  # noqa: BLE001 - unusual valences: treat as unscaffolded
        scaffold = None
    return scaffold, elements


def split_tg(
    tg: pd.DataFrame, new_fraction: float, n_familiar: int, n_train: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    info = tg["PSMILES"].map(scaffold_and_elements)
    tg = tg.assign(scaffold=info.str[0], elements=info.str[1]).dropna(subset=["scaffold"])

    # Candidate scaffold groups: ring-containing, not among the 10 most common
    # (so training keeps the main chemistries), at most 40 polymers each.
    sizes = tg.loc[tg["scaffold"] != "", "scaffold"].value_counts()
    candidates = sizes.iloc[10:][sizes.iloc[10:] <= 40].index.to_numpy()
    rng.shuffle(candidates)
    held, n_held = [], 0
    for scaffold in candidates:
        if n_held >= new_fraction * len(tg):
            break
        held.append(scaffold)
        n_held += sizes[scaffold]

    new_scaffold = tg[tg["scaffold"].isin(held)]
    pool = tg[~tg["scaffold"].isin(held)]
    familiar = pool.sample(n_familiar, random_state=SEED)
    pool = pool.drop(familiar.index)
    if n_train and len(pool) > n_train:
        pool = pool.sample(n_train, random_state=SEED)

    # Same atom types as the final training set: drop new polymers with unseen elements.
    seen = frozenset().union(*pool["elements"])
    new_scaffold = new_scaffold[new_scaffold["elements"].map(lambda e: e <= seen)]
    familiar = familiar[familiar["elements"].map(lambda e: e <= seen)]

    new = pd.concat([familiar.assign(Group="familiar"), new_scaffold.assign(Group="new scaffold")])
    cols = ["ID", "PSMILES", "Tg(K)"]
    return pool[cols], new[cols + ["Group"]]


def split_snr(snr: pd.DataFrame, n_familiar: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    snr = snr.drop(columns=["MolWt", "Dispersity"])  # measured for few polymers only
    high = snr["ratio_1"] >= 0.3
    familiar = snr[~high].sample(n_familiar, random_state=SEED)
    train = snr[~high].drop(familiar.index)
    new = pd.concat([familiar.assign(Group="familiar"), snr[high].assign(Group="new formulation")])
    return train, new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--n-train", type=int, default=3000, help="Tg training pool size (0 = all)."
    )
    parser.add_argument(
        "--new-fraction", type=float, default=0.08, help="Share of Tg held out as new scaffolds."
    )
    parser.add_argument(
        "--n-familiar", type=int, default=150, help="Familiar Tg polymers held out."
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tg_train, tg_new = split_tg(
        DatasetCreator("curated_tg").create_dataset(),
        args.new_fraction,
        args.n_familiar,
        args.n_train,
    )
    snr_train, snr_new = split_snr(DatasetCreator("fluorine_mri_snr").create_dataset(), 40)

    for name, df in {
        "tg_train": tg_train,
        "tg_new": tg_new,
        "snr_train": snr_train,
        "snr_new": snr_new,
    }.items():
        df.to_csv(OUT_DIR / f"{name}.csv", index=False)
        groups = df["Group"].value_counts().to_dict() if "Group" in df else ""
        print(f"{name}: {len(df)} polymers {groups}")


if __name__ == "__main__":
    main()
