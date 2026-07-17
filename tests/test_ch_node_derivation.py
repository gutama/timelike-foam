import unittest

import numpy as np

from timelike_foam import (
    cartan_weighted_diagnostic,
    derive_channels_algebraic,
    derive_channels_group_average,
    derive_node_tensor,
    derived_intertwiner_basis,
    glue_two_vertices,
    weight_zero_section,
)
from timelike_foam.experiment import reference_orientations
from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.intertwiners import TimelikeIntertwinerBasis
from timelike_foam.vertex import CoherentCHVertexSource


class CHNodeDerivationTests(unittest.TestCase):
    def test_weight_zero_section_is_the_exact_compact_average(self):
        section = weight_zero_section(1.5, 4)
        # Independent path: quadrature of exp(-i theta K0_total) over one
        # period reproduces the index-selected projector on random probes.
        cutoff = section.cutoff
        rng = np.random.default_rng(11)
        probe = rng.normal(size=(cutoff,) * 4) + 1j * rng.normal(
            size=(cutoff,) * 4
        )
        thetas = 2.0 * np.pi * (np.arange(64) + 0.5) / 64.0
        averaged = np.zeros_like(probe)
        for theta in thetas:
            rotated = probe.copy()
            for axis, rep in enumerate(section.generators):
                phases = np.exp(-1j * theta * np.real(np.diag(rep.k0)))
                shape = [1, 1, 1, 1]
                shape[axis] = cutoff
                rotated = rotated * phases.reshape(shape)
            averaged += rotated / len(thetas)
        selected = np.zeros_like(probe)
        rows = tuple(section.indices.T)
        selected[rows] = probe[rows]
        self.assertLess(float(np.linalg.norm(averaged - selected)), 1e-12)

    def test_algebraic_joint_kernel_is_the_supplied_channel_space(self):
        derivation = derive_channels_algebraic(1.5, 6)
        self.assertEqual(derivation.dimension, 2)
        self.assertLess(derivation.kernel_singular_value, 1e-12)
        self.assertGreater(derivation.kernel_gap, 1.0)
        self.assertLess(derivation.supplied_span_residual, 1e-12)

    def test_group_average_derives_the_same_channels(self):
        derivation = derive_channels_group_average(
            1.5, 4, boost_cutoff=12.0, quadrature_points=240
        )
        self.assertEqual(derivation.dimension, 2)
        self.assertLess(derivation.fixed_point_residual, 1e-12)
        self.assertGreater(derivation.spectral_gap, 0.2)
        self.assertLess(derivation.supplied_span_residual, 1e-10)
        self.assertLess(derivation.algebraic_span_residual, 1e-10)
        self.assertLess(derivation.quadrature_refinement_residual, 1e-6)

    def test_cartan_weighted_shell_average_does_not_converge(self):
        diagnostic = cartan_weighted_diagnostic(
            1.5, 4, boost_cutoffs=(4.0, 8.0, 16.0)
        )
        self.assertFalse(diagnostic.converged)
        self.assertGreater(min(diagnostic.complement_suppressions), 0.3)
        self.assertGreater(diagnostic.operator_changes[-1], 0.5)

    def test_full_report_carries_scope_boundary(self):
        report = derive_node_tensor(1.5, 4)
        self.assertEqual(report.algebraic.dimension, 2)
        self.assertEqual(report.group_average.dimension, 2)
        self.assertFalse(report.cartan_diagnostic.converged)
        self.assertIn("remain supplied", report.scope)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            weight_zero_section(1.5, 1)
        with self.assertRaises(ValueError):
            derive_channels_group_average(1.5, 4, boost_cutoff=-1.0)
        with self.assertRaises(ValueError):
            derive_channels_group_average(1.5, 4, quadrature_points=7)
        with self.assertRaises(ValueError):
            cartan_weighted_diagnostic(1.5, 4, boost_cutoffs=(4.0,))

    def test_derived_basis_reproduces_the_supplied_gluing_amplitude(self):
        cutoff = 6
        derivation = derive_channels_group_average(
            1.5, cutoff, boost_cutoff=12.0, quadrature_points=240
        )
        derived_basis = derived_intertwiner_basis(derivation)
        tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5, gamma=1.2)
        supplied_basis = TimelikeIntertwinerBasis.paired_discrete_series(
            tetrahedron, cutoff
        )
        # Unit channel weights keep the source purely covariant; a per-channel
        # source weighting is anchored to the supplied channel labels and is
        # deliberately not basis independent.
        left_source = CoherentCHVertexSource(
            zetas=(0.18 + 0.04j, -0.12 + 0.08j, 0.15 - 0.07j, -0.09 - 0.05j),
            rapidities=(0.18, -0.11, 0.09, -0.15),
        )
        right_source = CoherentCHVertexSource(
            zetas=(0.16 - 0.03j, -0.10 + 0.05j, 0.17 + 0.06j, -0.08 - 0.04j),
            rapidities=(-0.14, 0.07, -0.12, 0.10),
        )
        left_orientation, right_orientation = reference_orientations()
        amplitudes = []
        for basis in (supplied_basis, derived_basis):
            left = left_source.evaluate(tetrahedron, basis, left_orientation)
            right = right_source.evaluate(tetrahedron, basis, right_orientation)
            amplitudes.append(glue_two_vertices(left, right, basis).total_amplitude)
        self.assertLess(abs(amplitudes[0] - amplitudes[1]), 1e-12)


if __name__ == "__main__":
    unittest.main()
