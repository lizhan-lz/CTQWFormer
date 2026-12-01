# Datasets and preprocessing

The release supports graph classification on the [TU dataset collection](https://chrsmrrs.github.io/datasets/) through PyTorch Geometric's `TUDataset`. Dataset files are downloaded on demand and are not redistributed in this repository.

| CLI identifier | Expected graphs | Classes | Expected feature width after preprocessing |
|---|---:|---:|---:|
| `MUTAG` | 188 | 2 | 8 |
| `PTC_MR` | 344 | 2 | 19 |
| `PROTEINS` | 1,113 | 2 | 4 |
| `DD` | 1,178 | 2 | 90 |
| `IMDB-BINARY` | 1,000 | 2 | 1 |
| `IMDB-MULTI` | 1,500 | 3 | 1 |

These are expected identities for the default TU variants. Inspect the actual loader metadata and fingerprint for a run; an upstream dataset change must not be silently treated as the same data. `PTC_MR`, `IMDB-BINARY`, and `IMDB-MULTI` are the exact identifiers, rather than manuscript abbreviations such as PTC(MR), IMDB-B, or IMDB-M.

## Download

```sh
ctqwformer download --datasets MUTAG PTC_MR PROTEINS DD IMDB-BINARY IMDB-MULTI --data-root data
```

The first download needs network access. Reuse an existing cache with an explicit root:

```sh
ctqwformer train --config configs/default.yaml --dataset MUTAG --data-root data --output outputs/mutag
```

Use the TU collection's dataset-specific citations and terms when publishing results. The project's MIT license does not relicense dataset content. Keep the original source and raw-file provenance with any separately shared data package.

## Features

The loader uses PyG's default TU node-label features (`use_node_attr=False`). Continuous node attributes are not implicitly enabled. Each graph is cloned before transformation.

Compute node degree from the source indices of `edge_index` and append one graph-local feature:

```text
d_normalized(i) = log(1 + degree(i)) / log(1 + max_degree + 1e-5)
```

If `x` already exists, concatenate this degree column with `x`; otherwise use the degree column alone. Preserve graph labels and edge indices. The transformation does not fit a global normalizer on test graphs. Existing edge labels are not part of this model's input.

No size cap is applied. Empty graphs and invalid feature/label inputs produce an error rather than being silently discarded. DD includes graphs large enough to make dense propagation expensive; use explicit resource planning and retain failures.

## Fingerprint

The dataset fingerprint includes graph order and each graph's node count, features, edges, and label, with tensor dtype, shape, and values. Split indices refer to that order. A fingerprint mismatch invalidates a claim that two runs used identical input data.

## Synthetic demonstration

The `demo` command uses synthetic cycle/star graphs with constant one-dimensional input features. It exercises model construction and training on CPU without TU downloads. Its accuracy is not a TU benchmark result or evidence for the paper's claims.
