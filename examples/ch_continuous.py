"""Continuous Conrady-Hnybida face section and Plancherel quadrature."""

from timelike_foam.ch import CHContinuousQuadrature, finite_ch_section
from timelike_foam.geometry import CHFaceLabel


face = CHFaceLabel.continuous(s=0.7, gamma=1.2, parity=0.5)
section = finite_ch_section(face, cutoff=8)
quadrature = CHContinuousQuadrature.gauss_legendre(
    s_max=4.0,
    points=32,
    parity=0.5,
)

print("section dimension:", section.dimension)
print("invariant residuals:", section.invariant_residuals())
print("Plancherel weight sum:", quadrature.weights.sum())
