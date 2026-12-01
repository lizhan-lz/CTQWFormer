# Release verification

Recorded on 2026-12-01 for release 0.1.0.

- Full local CPU test suite: 86 passed. The installed PyTorch/PyG stack emitted 19 upstream deprecation warnings.
- Editable installation and regular wheel build: passed.
- Regular wheel installation and synthetic two-fold CLI demo: passed.
- All six existing TU dataset caches loaded without graph filtering and produced valid stratified ten-fold partitions.
- A real MUTAG one-fold, one-epoch smoke ran through all six fixed/learnable CTQW/heat/RW variants and produced summaries plus aggregate completeness status.
- Source files, configs and documents were checked for private paths, credential patterns, excluded artifact types and broken local documentation links.

These are correctness and integration checks. The TU smoke is **not complete cross-validation evidence**; its output carries `complete_cross_validation: false`. No historical accuracy scores, benchmark claims, checkpoints or raw datasets are distributed. The included GitHub Actions workflow is a configuration; it is not evidence that a remote CI run has passed.

Tested environment: Python 3.13.11, PyTorch 2.10.0+cpu, PyG 2.7.0, scikit-learn 1.8.0, NumPy 2.4.3, PyYAML 6.0.3; Windows, CPU. Minimum dependency versions in package metadata have not all been tested separately. CUDA and largest-graph training are outside this verification scope.
