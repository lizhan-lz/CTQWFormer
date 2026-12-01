# Release 0.1.0

This release consolidates the user-provided CTQWFormer code into an installable, documented research package. It includes the graph classifier, fixed/learnable CTQW/heat/random-walk dynamics, six TU dataset loaders, 27 explicit ablation and parameter configurations, validation-selected cross-validation, CLI tools and CPU tests.

## Implementation corrections

- Learnable propagation is recomputed online and belongs to the same optimizer as the classifier.
- The temporal branch processes each node along time, then pools valid nodes. Attention and readout exclude padding.
- The historical graph-pool/broadcast structure is retained. After broadcast, later attention layers receive identical valid-node value vectors at inference; this limits interpretations of attention-depth studies.
- Attention-bias ablation keeps ordinary Transformer attention. This differs from the old switch that removed the entire Transformer branch.
- The Transformer-only variant allocates no dynamics network and computes no propagation tensors.
- Outer test folds are separate from validation checkpoint selection. Every train/validation/test partition must contain every class; infeasible class counts or rounded allocations fail without a fallback.
- Fixed and learnable variants share downstream initialization and restart stochastic training from the same fold seed. Different architecture shapes can still consume random numbers differently.
- Invalid configuration documents and nonintegral graph labels are rejected. Existing run directories are not overwritten.
- Aggregation retains partial-fold flags and, for a planned suite, lists missing variants in `aggregate_status.json`.

These corrections change the implementation and protocol. Historical scores and model checkpoints are not imported or claimed to be reproduced. Fixed unit edge weights and learned sigmoid edge weights also differ in propagation scale for CTQW/heat; those comparisons should not be interpreted as isolating capacity alone.

## Verification scope

The release is checked with a CPU test suite, isolated-environment installation, a no-download synthetic demo, real TU cache inventory, and short real MUTAG execution. These checks establish execution and selected mathematical/invariance properties. They do not establish complete cross-validation accuracy, feasibility on the largest DD graphs, CUDA determinism or quantum advantage.

Source-input SHA-256 values are recorded in [source_provenance.json](source_provenance.json). Original manuscripts, reviewer correspondence, historical outputs, third-party baseline copies, cached datasets and checkpoints are excluded from this release. Dataset access and terms are described in [datasets.md](datasets.md).
