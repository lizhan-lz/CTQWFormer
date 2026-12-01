# Parameters and controlled studies

The YAML configuration is the authoritative starting point for a run. CLI overrides are resolved into the saved run configuration. Defaults retain the historical grid-search entry point's small-graph settings while changing the implementation and validation protocol as described in [architecture](architecture.md) and [protocol](protocol.md).

## Default configuration

| Field | Default | Meaning |
|---|---|---|
| `dataset.name` | `MUTAG` | TU dataset identifier |
| `dataset.root` | `data` | Local dataset cache |
| `model.hidden_dim` | `64` | Node/branch representation width |
| `model.num_layers` | `2` | Stacked graph processing layers |
| `model.heads` | `4` | Attention heads; width must be divisible by heads |
| `model.dropout` | `0.3` | Model dropout |
| `model.fusion` | `cat` | Concatenation-based branch fusion |
| `model.use_attention_bias` | `true` | Add propagation probability bias to attention |
| `model.use_sequence_model` | `true` | Enable the trajectory branch |
| `model.temporal_mode` | `gru` | Trajectory processing control |
| `model.dynamics` | `ctqw` | Propagation operator family |
| `model.learnable` | `true` | Learn edge-weighted propagation operator |
| `model.num_steps` | `4` | Number of sampled times |
| `model.delta_t` | `1.0` | Sampling interval |
| `model.hamiltonian_hidden_dim` | `16` | Edge-weight network hidden width |
| `training.epochs` | `100` | Maximum epochs per fold |
| `training.folds` | `10` | Outer stratified folds |
| `training.seed` | `42` | Reproducibility seed |
| `training.val_fraction` | `0.1` | Fraction of outer training data used for validation |
| `training.lr` | `0.001` | Adam learning rate |
| `training.weight_decay` | `0.0` | Optimizer weight decay |
| `training.batch_size` | `1` | Graphs per training batch |
| `training.patience` | `50` | Epochs without validation-loss improvement before stopping |
| `training.device` | `auto` | Resolve an available device and record it |
| `training.threads` | `1` | PyTorch CPU thread setting |

The learning-rate scheduler is `ReduceLROnPlateau` on validation loss, with factor `0.5` and patience `3`; these scheduler settings are fixed in the training implementation. They are distinct from `training.patience`, which controls early stopping. Seeds use the configured value for the outer split, `seed + fold + 1` for the inner split, and `seed + fold` for model initialization and the training DataLoader, where `fold` is zero-based.

The sampled times are `delta_t, 2 * delta_t, ..., num_steps * delta_t`. Increasing `num_steps` at a fixed interval also increases the final evolution time; this does not isolate temporal resolution. To keep the endpoint fixed in a sampling study, adjust `delta_t` explicitly and report both quantities.

## Run and inspect

```sh
ctqwformer train --config configs/default.yaml --dataset MUTAG --output outputs/mutag
ctqwformer train --config configs/default.yaml --dataset MUTAG --fold 0 --epochs 2 --output outputs/mutag_smoke
ctqwformer suite --config configs/default.yaml --suite configs/ablations.yaml --dataset MUTAG --output outputs/ablation --dry-run
ctqwformer suite --config configs/default.yaml --suite configs/ablations.yaml --dataset MUTAG --group dynamics --fold 0 --epochs 2 --output outputs/dynamics_smoke
```

`--fold 0` requests one outer fold; the flag may be repeated to select several folds. `--epochs 2` is an explicit runtime override suitable for smoke checks. `--data-root` selects a cache directory. `--device cpu` explicitly selects CPU. Do not combine results from different effective configurations under one benchmark mean.

## Ablation meanings

| Control | Change | Interpretation |
|---|---|---|
| `dynamics: ctqw/heat/rw` | Change the propagation family | Compare mechanisms under the declared remaining settings |
| `learnable: false` | Fixed unit edge weights | Remove task-adaptive edge weighting |
| `temporal_mode: gru` | Bidirectional recurrence over sampled node-return probabilities | Default trajectory branch |
| `temporal_mode: mlp` | MLP control on the trajectory | Change sequence processing; capacity may differ |
| `temporal_mode: repeated_final` | Repeat the final-time return probability at every time position | Remove time variation while retaining sequence length and GRU processing |
| `use_attention_bias: false` | Remove only propagation bias | Transformer attention remains active |
| `use_sequence_model: false` | Disable the trajectory branch | Changes branch availability and model capacity |

Keep dataset fingerprints, ordered splits, optimization schedule, and reporting rules aligned in paired comparisons. Keep model width fixed unless width is the explicitly declared study variable. Suite entries may override only the `model` section; changing the dataset or training settings within a variant is rejected. Global configuration or CLI overrides apply to every selected variant. Review `configs/ablations.yaml` and the dry-run expansion before launching the suite.

The supplied suite contains 27 variants. With ten folds, the entire suite requests 270 fold trainings. Select one of `architecture`, `fusion`, `dynamics`, `temporal`, `depth`, or `time` using `--group`. Each group contains its own reference setting, so it can be run as a complete comparison without running another group first.

| Group | Variants | Included comparison |
|---|---:|---|
| `architecture` | 4 | Full model, no attention bias, no sequence branch, and Transformer only |
| `fusion` | 2 | Concatenation and sum, including `cat_fusion` |
| `dynamics` | 6 | Fixed and learnable CTQW, heat, and random walk |
| `temporal` | 3 | GRU, MLP, and repeated-final control, including `temporal_gru` |
| `depth` | 6 | Layer counts 1 through 6, including `layers_2` |
| `time` | 6 | Sample counts 1 through 6, including `steps_4` |

With the supplied default configuration, `full`, `cat_fusion`, `ctqw_learnable`, `temporal_gru`, `layers_2`, and `steps_4` resolve to the same model settings and serve as references in their respective groups. They remain separate declared runs and must not be mistaken for independent repeated-seed evidence.

## Parameter studies

Create an explicit configuration for every declared setting and use separate output directories. Useful axes include layer count, hidden width, sampled-time count, and time interval. Set the full candidate list and selection rule before reading test results. A parameter sweep over outer-test scores is descriptive sensitivity analysis, not an unbiased procedure for selecting a final model.

This release does not import historical scores, baselines, or old cached propagation tensors into new runs. Default values are not evidence of optimality.
