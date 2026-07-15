import unittest

import numpy as np

from timelike_foam.ch import CHNodeTensor, CHVertexTensorNetwork, finite_ch_section
from timelike_foam.conventions import EvidenceTier
from timelike_foam.geometry import CHFaceLabel
from timelike_foam.recoupling import K5_NODE_EDGES, K5_NODES


class CHStackTests(unittest.TestCase):
    def test_continuous_section_algebra_and_casimir(self):
        face = CHFaceLabel.continuous(s=0.7, gamma=1.2, parity=0.5)
        section = finite_ch_section(face, cutoff=4)
        self.assertEqual(section.dimension, 9)
        self.assertLess(max(section.invariant_residuals().values()), 1e-11)

    def test_k5_tensor_contraction_has_independent_check(self):
        rng = np.random.default_rng(9)
        nodes = tuple(
            CHNodeTensor(
                node=node,
                values=rng.standard_normal((2, 2, 2, 2))
                + 1j * rng.standard_normal((2, 2, 2, 2)),
                edge_order=K5_NODE_EDGES[node],
                backend_name="test",
                evidence=EvidenceTier.TRUNCATED,
            )
            for node in K5_NODES
        )
        network = CHVertexTensorNetwork(nodes=nodes, regulator={"bond": 2})
        self.assertTrue(np.isfinite(network.contract()))
        self.assertLess(network.contraction_residual(), 1e-10)


if __name__ == "__main__":
    unittest.main()
