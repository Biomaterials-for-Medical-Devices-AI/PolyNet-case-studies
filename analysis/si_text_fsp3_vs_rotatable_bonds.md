# Supplementary note: Fsp3, rotatable bonds and the GCN attributions

Draft text for the Supplementary Information (edit freely). Every number below is produced by
`scripts/analyse_results.py` (see `analysis/summary.md`, section "Fsp3 or rotatable bonds?") and the
figures by `scripts/make_figures.py`; figure placeholders (Figure S?) need numbering.

## Methods

**Descriptors.** The fraction of sp³-hybridised carbon atoms (Fsp3) was calculated with RDKit
(`FractionCSP3`) on the PSMILES of the repeat unit (polymers) or on the SMILES of the fragment
(fragments, open valences filled with hydrogens). The number of rotatable bonds was defined as the
number of acyclic single bonds between two heavy atoms, excluding bonds to a terminal halogen
(whose rotation creates no new conformation) and, for repeat units, bonds to the polymer
attachment points (`[*]`). RDKit's default definition was not used because it ignores every bond
that involves a terminal atom, which for fragments cut from a chain are atoms that are not terminal
in the polymer (for example, the C–C bond of an ethane fragment is not counted). The number of
rotatable bonds was divided by the number of heavy atoms to remove its dependence on the size of
the repeat unit or fragment (the raw count correlates weakly with Tg, ρ = −0.17, because larger
repeat units have both more rotatable bonds and higher Tg).

**Fragments.** The fragment attribution is the mean chemistry-masking attribution of each BRICS
fragment in the explained GCN models. The analysis uses the 46 fragments with at least two heavy
atoms that occurred at least 10 times; single atoms were excluded because they carry too little
structure to correlate with the descriptors.

**Statistics.** Correlations are Spearman rank correlations. Partial correlations are Spearman
correlations of the rank residuals after removing the linear effect of the other descriptor;
95 % intervals are percentile bootstrap intervals (5,000 resamples of the fragments). Polymers
that deviate from the trends were identified among those with Fsp3 ≥ 0.7 as the ones lying more than
1.5 robust standard deviations (median absolute deviation) from the median-per-decile curve, above
it for Tg against Fsp3 and below it for the rotatable bonds per heavy atom against Fsp3.

## Results

**Polymers (Figure S?, panels a to c).** Tg of the 3,000 training polymers correlated negatively
with Fsp3 (ρ = −0.73) and with the number of rotatable bonds per heavy atom (ρ = −0.80); the two
descriptors were strongly correlated (ρ = +0.81). Controlling for each other, the association of Tg
with rotatable bonds remained (partial ρ = −0.52) while that with Fsp3 was largely removed (partial
ρ = −0.12). Several polymers with high Fsp3 (> 0.7) had a higher Tg and fewer rotatable bonds than
expected from the trends; 39 polymers deviated in both relationships (purple points in Figure S?).
These were saturated polymers with rigid ring systems: 36 of the 39 contain aliphatic rings
(for example norbornane, adamantane, bicyclic imide and cyclohexane units), and the other three are
halogenated chains. The list is provided in `analysis/tg_high_fsp3_shared_outliers.csv`.

**Fragments.** The mean attribution of the GCN correlated negatively with
the Fsp3 of the fragment (ρ = −0.55), but more weakly than with the rotatable bonds per heavy atom
(ρ = −0.80); the two descriptors were correlated also in the fragments (ρ = +0.67). Controlling for
the rotatable bonds, the association with Fsp3 disappeared (partial ρ = +0.10, p = 0.52, 95 %
interval −0.27 to +0.40), whereas the association with the rotatable bonds remained when controlling
for Fsp3 (partial ρ = −0.64, p = 1.4 × 10⁻⁶, interval −0.84 to −0.32). Among the 19 fully saturated
fragments (Fsp3 = 1), the attributions ranged from −0.63 to +0.75 and followed their rotatable-bond
density (ρ = −0.87): the 14 flexible fragments (at least 0.3 rotatable bonds per heavy atom, mostly
alkyl chains) lowered the predicted Tg (mean attribution −0.24), while the 5 rigid ones (cyclohexane,
norbornane, adamantane, among others) raised it (mean +0.19). In particular, the fragment with the
highest attribution, adamantane, is fully saturated, which is the opposite of what a dependence on
sp³ content would predict.

**Conclusion.** Fsp3 correlates with Tg and with the attributions mainly because it is correlated
with conformational flexibility; it does not distinguish flexible acyclic from conformationally
restricted cyclic sp³ carbons. The attributions of the GCN are organised by the rotatable bonds
and show no detectable independent dependence on Fsp3. With 46 fragments, the interval of the
partial correlation for Fsp3 is wide, so the data exclude a strong independent contribution of
Fsp3 but not a small one.

## Figure captions

**Figure S13 (`figures/figS13_tg_vs_size_fsp3`).** Measured Tg of the 3,000 training polymers against
a) the total number of atoms (including hydrogens) and b) the fraction of sp³ carbons (Fsp3) of the
repeat unit; c) rotatable bonds per heavy atom against Fsp3 for the same polymers. Colour shows the
number of polymers per hexagonal bin on a logarithmic scale; orange lines show the median of the
y-variable per decile of the x-variable; ρ is the Spearman correlation. Purple points in b and c
mark the 39 polymers with Fsp3 ≥ 0.7 that have both a higher Tg (b) and a lower rotatable-bond
density (c) than the median line (more than 1.5 robust standard deviations away). The x-axes (and
the y-axis of c) are cut at the 99.5th percentile.

