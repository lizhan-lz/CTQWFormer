# CTQWFormer

[中文说明](README.zh-CN.md)

CTQWFormer is a PyTorch and PyTorch Geometric research implementation for graph classification. It combines continuous-time quantum-walk probability encodings, a graph Transformer, and a node-wise temporal branch. Quantum evolution is simulated with classical dense matrix operations.

**This is a corrected research release.** The Hamiltonian is optimized jointly with the classifier, recurrence follows the time axis, variable-size graphs are masked, and validation-based model selection is separate from outer test evaluation. These changes alter the historical implementation and evaluation protocol. This repository does not claim to reproduce historical manuscript accuracy tables, demonstrate quantum advantage, or provide completed benchmark results.

## Install

Use Python 3.10 or later in a virtual environment. From the repository root:

```sh
python -m venv .venv
# Activate .venv using your shell's activation command.
python -m pip install --upgrade pip
python -m pip install -e .
```

Select a PyTorch build appropriate for your machine before installation if you need CUDA. Refer to the [official PyTorch selector](https://pytorch.org/get-started/locally/) and [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). CPU execution is supported; availability of CUDA does not establish that a particular experiment used it.

## Quick start

Run a synthetic CPU smoke demonstration without downloading a dataset:

```sh
ctqwformer demo --output outputs/demo
```

Download the six TU graph classification datasets explicitly:

```sh
ctqwformer download --datasets MUTAG PTC_MR PROTEINS DD IMDB-BINARY IMDB-MULTI --data-root data
```

Run a short single-fold check, then a full configured cross-validation experiment:

```sh
ctqwformer train --config configs/default.yaml --dataset MUTAG --fold 0 --epochs 2 --output outputs/mutag_smoke
ctqwformer train --config configs/default.yaml --dataset MUTAG --output outputs/mutag
```

The short run is an integration check. A completed benchmark requires every declared fold and its saved artifacts. Use a new output directory for a changed configuration. Downloading datasets requires network access; data and generated outputs are excluded from Git.

## Ablations and parameter studies

Inspect the declared suite before training:

```sh
ctqwformer suite --config configs/default.yaml --suite configs/ablations.yaml --dataset MUTAG --output outputs/ablation --dry-run
ctqwformer suite --config configs/default.yaml --suite configs/ablations.yaml --dataset MUTAG --output outputs/ablation
ctqwformer summarize outputs/ablation
```

The model supports fixed or learnable CTQW, heat diffusion, and random-walk propagation; a GRU trajectory branch; an MLP trajectory control; a repeated-final-time control; attention-bias removal; and sequence-branch removal. Removing the attention bias retains the Transformer. Graph pooling and broadcast remain part of the stacked architecture. See [architecture](docs/architecture.md) for the exact controls and [parameters](docs/parameters.md) for configuration fields.

The suite declares 27 variants, or 270 fold trainings at the default ten folds. Use `--group architecture`, `fusion`, `dynamics`, `temporal`, `depth`, or `time` to select a group; each includes its own reference setting. Per-variant overrides change only model settings, keeping the dataset, splits, and training protocol shared.

The default configuration uses hidden width 64, two layers, four heads, four sampled times with interval 1, dropout 0.3, Adam at 0.001, batch size 1, at most 100 epochs, patience 50, ten outer folds, and seed 42. Ten percent of each outer training partition is reserved for stratified validation. These are documented starting settings, not a claim of an optimal configuration.

## Evaluation and evidence

The outer split is stratified cross-validation. A validation subset is drawn only from each outer training partition. Validation loss selects the checkpoint; the held-out outer test fold is evaluated after checkpoint restoration. Saved indices make the partition auditable. See [protocol](docs/protocol.md).

Synthetic demonstrations and short TU runs establish execution only. Benchmark means and standard deviations must come from complete runs under the same protocol. Comparisons between fixed and learnable operators also change learnability; removing a branch changes capacity. Such comparisons alone do not identify a uniquely quantum benefit.

## Documentation and tests

- [Architecture and implementation corrections](docs/architecture.md)
- [Evaluation protocol and output evidence](docs/protocol.md)
- [Dataset sources and preprocessing](docs/datasets.md)
- [Parameters and study design](docs/parameters.md)
- [Release notes and historical differences](docs/release_notes.md)
- [Source provenance](docs/source_provenance.json)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

```sh
python -m pip install pytest
python -m pytest -q
```

Dense propagation matrices require quadratic storage in graph size, and dense matrix exponentials can dominate runtime. Large DD graphs can be expensive. The implementation does not silently remove large graphs or lower the batch size to obtain a score.

## License and citation

Original release code is distributed under the [MIT License](LICENSE). Dataset and dependency terms remain separate. See [CITATION.cff](CITATION.cff) for software citation metadata. No paper DOI or publication status is asserted here.
