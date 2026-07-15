# Contributing

1. Open an issue describing the convention, evidence tier, and intended backend.
2. Add or update an invariant test before changing an amplitude kernel.
3. Keep exact identities, cutoff calculations, and model interpretations separate.
4. Run `python -m unittest discover -s tests -v`.
5. Document every new regulator, normalization, gauge fixing, and external data
   source.

Pull requests that add numerical coefficients must include an independent
cross-check or a versioned archive with backend provenance.
