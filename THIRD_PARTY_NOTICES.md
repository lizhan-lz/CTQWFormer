# Third-party notices

The MIT license in this repository applies to its original release code. External dependencies and datasets retain their own licenses and attribution requirements.

## Runtime dependencies

The package uses separately installed Python libraries, including PyTorch, PyTorch Geometric, NumPy, scikit-learn, and PyYAML. Dependency declarations are in `pyproject.toml`. Their upstream distributions contain their license texts. Installing these dependencies does not transfer ownership of their code to this project.

- [PyTorch](https://github.com/pytorch/pytorch)
- [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric)
- [NumPy](https://github.com/numpy/numpy)
- [scikit-learn](https://github.com/scikit-learn/scikit-learn)
- [PyYAML](https://github.com/yaml/pyyaml)

## Datasets

TU datasets are obtained by the user through the dataset loader. No raw or processed dataset archive is included. Follow the [TU collection](https://chrsmrrs.github.io/datasets/) and individual datasets' citation and usage terms. See [dataset documentation](docs/datasets.md).

## Scope of this release

This repository consolidates the CTQWFormer model and its controlled propagation/branch experiments. It does not bundle the PEARL, LEAP, GNNPlus/GraphGPS, or PIPE baseline repositories, their checkpoints, or their data. It also does not include Elsevier CAS class/style files, manuscript sources, or reviewer correspondence. References to those methods in historical research material do not imply inclusion or relicensing of their implementations here.

If third-party source is added in a future change, retain its original copyright and license notices, record the upstream repository and revision, and identify local modifications. A dependency or upstream project license must not be replaced by the project's MIT license.
