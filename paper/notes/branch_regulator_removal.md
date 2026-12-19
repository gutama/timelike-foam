# Draft note: branch selection after CH regulator removal

Status: **draft for the authors, not applied to the manuscript.** Nothing in
`paper/orientation_transport_two_vertex.tex` has been changed. The evidence is
[`docs/BRANCH_REGULATOR_SCAN.md`](../../docs/BRANCH_REGULATOR_SCAN.md) and the
ledger [`paper/data/branch_regulator_scan.json`](../data/branch_regulator_scan.json)
(`python paper/generate_branch_regulator_scan.py`).

## What the scan does and does not change

The manuscript's open claim, "The physical two-vertex CH amplitude selects an
orientation", **stays open**. The scan removes the finite-section and
representation-shell regulators of the reduced CH source on the equal-`k`
slice. It does not supply full mixed-causal coefficient covectors, generic
labels, or derived channel actions, which are roadmap items 1, 2 and part of 3
in Section "What is required for a physical orientation test".

It does support three narrower statements, which could go in as Tier B.

1. Scale-free branch observables of the reduced source are regulator-independent
   (finite section `N -> infinity` by two routes agreeing to `<= 8e-4`; shell
   cutoff `k_max -> 48`, last step `<= 2.7e-3`; joint path `<= 3.0e-3`).
2. No global orientation is selected: `|A++|` and `|A--|` agree to `0.3%` or
   better, exactly for symmetric sources.
3. Branch *consistency* across the shared tetrahedron is selected by the
   internal face sum only when the channel actions scale with area. The size
   is measure dependent: mismatched-branch weight `0.9%` for `p=1` against
   `26%` for `p=0`.

## Suggested edits (proposals only)

### A correction to the finite-section statement (Section on internal sums)

The current sentence

> The apparently positive $p=0$ shell result does not survive the independent
> finite-section path: the relative change from $N=8$ to $N=10$ is $0.346$.

compares amplitudes without the distributional pair-singlet factor $N^2$ that
the paper uses elsewhere for the renormalized branch matrix. Proposed
replacement:

```latex
The raw $p=0$ amplitude changes by $0.346$ from $N=8$ to $N=10$, but most of
this is the distributional pair-singlet factor $N^{-2}$. With the same $N^2$
renormalization used for the branch matrix, the amplitude approaches its limit
as $O(1/N)$, with a final change of $0.021$; scale-free branch ratios are
independent of this factor (Appendix~\ref{app:branch-regulators}).
```

### New Tier B row in Table `tab:claims`

```latex
Scale-free branch ratios of the reduced source survive removal of the section
and equal-$k$ shell cutoffs, and select no global orientation & \TierB &
Richardson and section-free limits agree; shell and joint paths stable at
$10^{-2}$; $|D|\le 3\times10^{-3}$ \\
```

The existing open row is unchanged. Its "regulator removal" entry could read
"regulator removal for a full vertex and generic labels", since removal for the
reduced source is now done.

### New appendix paragraph

```latex
\section{Branch ratios under regulator removal}
\label{app:branch-regulators}
For the reduced source we sum the equal-$k$ shells $k=3/2,\ldots,k_{\max}$
with the exact finite-section metric $G_N$ and form the scale-free ratios
$C=(|A_{++}|+|A_{--}|-|A_{+-}|-|A_{-+}|)/\sum|A|$ and
$D=(|A_{++}|-|A_{--}|)/(|A_{++}|+|A_{--}|)$. The limit $N\to\infty$ is taken
both by a quadratic fit in $1/N$ and by direct evaluation with $G=\mathbb 1$;
the two agree to $8\times10^{-4}$. With the $k$-independent channel actions of
Section~\ref{sec:...}, $C=0.031$ ($p=1$) and $0.033$ ($p=0$). If the actions
are instead scaled with face area, mismatched branches dephase across shells
and $C=0.983$ ($p=1$) or $0.476$ ($p=0$), stable from $k_{\max}=24$ to $48$.
In every case $|D|\le3\times10^{-3}$, vanishing for symmetric sources. The
internal sum therefore enforces branch consistency only for area-scaled
actions, with a measure-dependent strength, and never prefers one global
orientation. These statements concern the reduced source on the equal-$k$
slice; they are not a property of the full Conrady--Hnybida amplitude.
```

### Abstract and conclusion

No change proposed. The abstract's "no reference point passes both
representation and backend-regulator tests" refers to the unnormalized
amplitude; if the correction above is adopted, it would become "after the
distributional $N^2$ normalization the equal-$k$ slice passes both, but only
for the reduced source".

## What would let the open claim move

Running the same scan with a full mixed-causal CH vertex source (the
`VertexSourceBackend` seam accepts one) and generic four-label shells, with
channel actions taken from that vertex's stationary points. The module
`timelike_foam.branch_regulator_scan` already separates the source from the
removal logic, so only the coefficient function needs replacing.
