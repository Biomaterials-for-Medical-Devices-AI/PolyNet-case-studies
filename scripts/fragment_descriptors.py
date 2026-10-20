"""
scripts/fragment_descriptors.py
===============================
Descriptors of the BRICS fragments explained by the GCN (Tg case study), and the scan that
relates them to the fragments' mean masking attribution.

Fragments are pieces cut from a polymer chain, so RDKit's rotatable-bond count (which skips
every bond that touches a chain-end atom) under-counts them: ``CC`` has no rotatable bond
for RDKit, although in the polymer that C–C bond is a torsion. ``rotatable_bonds`` counts
every acyclic single bond between two heavy atoms, except bonds to a terminal halogen, whose
rotation creates no new conformation.

Used by ``analyse_results.py`` (tables, permutation-corrected p-values) and by
``make_figures.py`` (``fig10_explainability``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, GraphDescriptors, Lipinski, rdMolDescriptors, rdPartialCharges
from scipy.stats import rankdata, spearmanr

RDLogger.DisableLog("rdApp.*")
HALOGENS = ("F", "Cl", "Br", "I")
HETEROATOMS = ("N", "O", "S", "P")
DEBYE_PER_E_ANGSTROM = 4.803

#: Flexibility, polarity, size and lipophilicity descriptors tested against the attributions.
#: ``het_frac`` (heteroatoms per heavy atom) was chosen among several normalisations of the
#: heteroatom count (``n_het``, ``het_per_bond``, ``het_per_100Da``, ``n_NO``/``NO_per_heavy``),
#: which are therefore all part of the scan, so that the correction accounts for that choice.
SCANNED = [
    "rot", "rot_per_heavy",
    "tpsa", "tpsa_per_heavy", "n_het", "het_frac", "het_per_bond", "het_per_100Da", "n_NO", "NO_per_heavy",
    "hba", "hbd", "hba_hbd", "n_carbonyl", "n_arom_het", "n_halogen", "dipole", "dipole_per_heavy",
    "max_abs_q", "charge_span", "sum_abs_q", "sum_abs_q_per_heavy", "polar_asa_frac", "mr", "mr_per_heavy", "logp",
]


def rotatable_bonds(smiles: str) -> int:
    """Acyclic single bonds between heavy atoms, ignoring bonds to a terminal halogen.

    Also valid for repeat units written as PSMILES: bonds to the ``[*]`` attachment points are
    not counted (they are the cut bonds, as for the fragments).
    """
    count = 0
    for bond in Chem.MolFromSmiles(smiles).GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        atoms = (bond.GetBeginAtom(), bond.GetEndAtom())
        if any(a.GetAtomicNum() == 0 for a in atoms):  # [*] attachment point
            continue
        if any(a.GetSymbol() in HALOGENS and a.GetDegree() == 1 for a in atoms):
            continue
        count += 1
    return count


def heavy_atoms(smiles: str) -> int:
    """Heavy atoms, not counting ``[*]`` attachment points."""
    return Chem.MolFromSmiles(smiles).GetNumHeavyAtoms()


def total_atoms(smiles: str) -> int:
    """All atoms of the repeat unit including hydrogens, not counting ``[*]`` attachment points."""
    return sum(a.GetAtomicNum() > 0 for a in Chem.AddHs(Chem.MolFromSmiles(smiles)).GetAtoms())


def fraction_csp3(smiles: str) -> float:
    """Fraction of the carbon atoms that are sp3 (RDKit ``FractionCSP3``); NaN if there is no carbon."""
    mol = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcFractionCSP3(mol) if any(a.GetSymbol() == "C" for a in mol.GetAtoms()) else float("nan")


def has_aromatic_ring(smiles: str) -> bool:
    return any(a.GetIsAromatic() for a in Chem.MolFromSmiles(smiles).GetAtoms())


def heteroatom_fraction(smiles: str) -> float:
    """N, O, S and P atoms per heavy atom."""
    mol = Chem.MolFromSmiles(smiles)
    return sum(a.GetSymbol() in HETEROATOMS for a in mol.GetAtoms()) / mol.GetNumHeavyAtoms()


def _dipole(mol_h: Chem.Mol, charges: np.ndarray) -> float:
    """Dipole (Debye) of the MMFF-relaxed conformer with Gasteiger charges; NaN if no embedding."""
    if AllChem.EmbedMolecule(mol_h, randomSeed=7) != 0:
        return np.nan
    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
    positions = mol_h.GetConformer().GetPositions()
    return float(np.linalg.norm((charges[:, None] * (positions - positions.mean(0))).sum(0)) * DEBYE_PER_E_ANGSTROM)


def flexibility_descriptors(smiles: str) -> dict:
    """Descriptors related to the flexibility (or rigidity) of a fragment, not used in the polarity scan.

    - ``fsp3``: fraction of sp3 carbons.
    - ``ring_atom_frac``: share of the heavy atoms that are in a ring.
    - ``rigid_bond_frac``: share of the bonds that cannot rotate freely (in a ring, double, triple or aromatic).
    - ``sp3_atom_frac``: share of the heavy atoms (any element) that are sp3.
    - ``conjugated_bond_frac``: share of the bonds that are conjugated.
    - ``kier_flexibility``: Hall–Kier flexibility index, kappa1 * kappa2 / number of heavy atoms.
    """
    mol = Chem.MolFromSmiles(smiles)
    heavy = mol.GetNumHeavyAtoms()
    bonds = max(mol.GetNumBonds(), 1)
    rigid = sum(b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE for b in mol.GetBonds())
    return {
        "fsp3": fraction_csp3(smiles),
        "ring_atom_frac": sum(a.IsInRing() for a in mol.GetAtoms()) / heavy,
        "rigid_bond_frac": rigid / bonds,
        "sp3_atom_frac": sum(a.GetHybridization() == Chem.HybridizationType.SP3 for a in mol.GetAtoms()) / heavy,
        "conjugated_bond_frac": sum(b.GetIsConjugated() for b in mol.GetBonds()) / bonds,
        "kier_flexibility": GraphDescriptors.Kappa1(mol) * GraphDescriptors.Kappa2(mol) / heavy,
    }


def describe(smiles: str) -> dict:
    """Structural descriptors of one fragment (open valences are filled with hydrogens)."""
    mol = Chem.MolFromSmiles(smiles)
    heavy = mol.GetNumHeavyAtoms()
    mol_h = Chem.AddHs(mol)
    rdPartialCharges.ComputeGasteigerCharges(mol_h)
    charges = np.nan_to_num([a.GetDoubleProp("_GasteigerCharge") for a in mol_h.GetAtoms()])
    q = charges[: mol.GetNumAtoms()]
    dipole = _dipole(mol_h, charges)
    hetero = [a for a in mol.GetAtoms() if a.GetSymbol() in HETEROATOMS]
    asa = np.array(rdMolDescriptors._CalcLabuteASAContribs(mol)[0])
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    return {
        "heavy": heavy,
        "rot": rotatable_bonds(smiles), "rot_per_heavy": rotatable_bonds(smiles) / heavy,
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "aromatic": any(a.GetIsAromatic() for a in mol.GetAtoms()),
        "tpsa": tpsa, "tpsa_per_heavy": tpsa / heavy,
        "n_het": len(hetero), "het_frac": len(hetero) / heavy,
        "het_per_bond": len(hetero) / max(mol.GetNumBonds(), 1), "het_per_100Da": 100 * len(hetero) / Descriptors.MolWt(mol),
        "n_NO": sum(a.GetSymbol() in ("N", "O") for a in mol.GetAtoms()),
        "NO_per_heavy": sum(a.GetSymbol() in ("N", "O") for a in mol.GetAtoms()) / heavy,
        "hba": Lipinski.NumHAcceptors(mol), "hbd": Lipinski.NumHDonors(mol),
        "hba_hbd": Lipinski.NumHAcceptors(mol) + Lipinski.NumHDonors(mol),
        "n_carbonyl": len(mol.GetSubstructMatches(Chem.MolFromSmarts("[#6]=[#8]"))),
        "n_arom_het": sum(a.GetIsAromatic() and a.GetSymbol() != "C" for a in mol.GetAtoms()),
        "n_halogen": sum(a.GetSymbol() in HALOGENS for a in mol.GetAtoms()),
        "dipole": dipole, "dipole_per_heavy": dipole / heavy,
        "max_abs_q": np.abs(q).max(), "charge_span": q.max() - q.min(),
        "sum_abs_q": np.abs(q).sum(), "sum_abs_q_per_heavy": np.abs(q).sum() / heavy,
        "polar_asa_frac": asa[np.abs(q) > 0.10].sum() / asa.sum(),
        "mr": Crippen.MolMR(mol), "mr_per_heavy": Crippen.MolMR(mol) / heavy, "logp": Crippen.MolLogP(mol),
        **flexibility_descriptors(smiles),
    }


def fragment_table(fragments: pd.DataFrame) -> pd.DataFrame:
    """Fragments with two or more heavy atoms, with their descriptors.

    ``fragments`` needs the columns ``fragment`` (SMILES), ``n`` (occurrences) and ``attribution``
    (mean masking attribution). Single atoms carry too little structure to correlate.
    """
    rows = []
    for _, r in fragments.iterrows():
        if Chem.MolFromSmiles(r["fragment"]).GetNumHeavyAtoms() >= 2:
            rows.append({"fragment": r["fragment"], "n": int(r["n"]), "attribution": r["attribution"], **describe(r["fragment"])})
    return pd.DataFrame(rows)


def partial_spearman(frame: pd.DataFrame, x: str, controls: list[str], y: str) -> tuple[float, float]:
    """Spearman correlation of ``x`` and ``y`` after removing the (rank-)linear effect of ``controls``."""

    def residual(values: pd.Series) -> np.ndarray:
        design = np.column_stack([rankdata(frame[c]) for c in controls] + [np.ones(len(frame))])
        ranks = rankdata(values)
        return ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]

    result = spearmanr(residual(frame[x]), residual(frame[y]))
    return float(result.statistic), float(result.pvalue)


def bootstrap_partial_spearman(
    frame: pd.DataFrame, x: str, controls: list[str], y: str, n_resamples: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95 % percentile bootstrap interval of ``partial_spearman`` (resampling the rows)."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_resamples):
        resample = frame.iloc[rng.integers(0, len(frame), len(frame))]
        rho = partial_spearman(resample, x, controls, y)[0]
        if np.isfinite(rho):
            values.append(rho)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def subsets(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row positions of the fragment subsets that are scanned."""
    masks = {
        "all": np.ones(len(table), bool),
        "rigid (0 rotatable bonds)": (table["rot"] == 0).to_numpy(),
        "flexible (>= 1 rotatable bond)": (table["rot"] >= 1).to_numpy(),
        "aromatic": table["aromatic"].to_numpy(),
        "non-aromatic": ~table["aromatic"].to_numpy(),
        "ring-containing": (table["rings"] > 0).to_numpy(),
        "acyclic": (table["rings"] == 0).to_numpy(),
    }
    return {name: np.flatnonzero(mask) for name, mask in masks.items()}


def scan(table: pd.DataFrame, n_permutations: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Spearman correlation of every scanned descriptor with the attribution, in every subset.

    ``p_family`` is a Westfall–Young single-step p-value: the share of permutations of the
    attributions whose strongest |ρ| over *all* descriptor × subset combinations is at least
    as large as the observed one. It corrects for having looked at every combination.
    """
    groups = subsets(table)
    columns = {c: table[c].to_numpy(float) for c in SCANNED}
    attribution = table["attribution"].to_numpy(float)
    tested = [(g, c) for g, idx in groups.items() for c in SCANNED if np.unique(columns[c][idx]).size > 1]
    observed = {(g, c): spearmanr(columns[c][groups[g]], attribution[groups[g]]) for g, c in tested}

    rng = np.random.default_rng(seed)
    ranked = {(g, c): rankdata(columns[c][groups[g]]) for g, c in tested}
    strongest = np.empty(n_permutations)
    for k in range(n_permutations):
        shuffled = rng.permutation(attribution)
        strongest[k] = max(
            abs(np.corrcoef(ranked[(g, c)], rankdata(shuffled[groups[g]]))[0, 1]) for g, c in tested
        )
    return pd.DataFrame(
        [{"subset": g, "n": len(groups[g]), "descriptor": c, "rho": observed[(g, c)].statistic,
          "p": observed[(g, c)].pvalue, "p_family": float((strongest >= abs(observed[(g, c)].statistic) - 1e-12).mean())}
         for g, c in tested]
    ).sort_values("p")
