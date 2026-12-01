# Architecture and implementation corrections

CTQWFormer is a classical dense-matrix simulation followed by a neural graph classifier. The propagation tensor is a structural representation. It is not the output of quantum hardware.

```mermaid
flowchart LR
  G[Graph edges and node features] --> W[Fixed or learned edge weights]
  W --> D[CTQW / heat / random walk]
  D --> P[Sampled propagation tensor T × N × N]
  P --> B[Final-time attention bias]
  P --> R[Node-return sequences N × T]
  G --> X[Projected node features]
  X --> A[Masked Transformer]
  B --> A
  R --> S[GRU / MLP / repeated-final control]
  A --> M[Valid-node mean]
  S --> Q[Time and valid-node pooling]
  M --> F[Fusion and graph broadcast]
  Q --> F
  F --> L[Further stacked layers]
  L --> C[Graph classifier]
```

## Propagation operator

For a graph with `N` nodes and features `x`, the encoder constructs a dense adjacency matrix. In learnable mode, each supplied edge receives a weight from:

```text
w(i,j) = sigmoid(Linear(ReLU(Linear(concat(x_i, x_j)))))
```

The edge MLP has hidden width 16 by default. Edge contributions are accumulated into the adjacency, then symmetrized with `(A + A.T) / 2`. Nonedges remain zero. Fixed mode uses a binary unweighted adjacency and the same symmetrization. A graph stored with only one edge direction therefore needs care: the symmetrization gives that edge half weight. Standard undirected TU graphs carry both directions.

Define the combinatorial Laplacian `L = diag(A.sum(1)) - A`. The sampled times are `t_k = k * delta_t`, for `k = 1, ..., T`.

| Dynamics | Propagation matrix at sample `k` |
|---|---|
| `ctqw` | `P_k = abs(matrix_exp(-1j * t_k * L)) ** 2` |
| `heat` | `P_k = matrix_exp(-t_k * L)` |
| `rw` | `P_k = R ** (k * delta_t)`, using matrix powers of the row-stochastic transition matrix |

For random walks, remove adjacency self-loops, normalize each nonisolated row by its degree, and give an isolated node unit self-transition. No extra self-loop is added to ordinary nodes. `delta_t` must be a positive integer for random-walk hop intervals. The heat kernel is not squared or additionally normalized. The encoder returns a tensor of shape `[T, N, N]`.

CTQW with a real symmetric Laplacian is unitary before the probability readout. The readout discards complex phase information. Unit probability sums are an implementation check, not a proof of downstream information preservation, improved expressiveness, or quantum advantage.

## Graph Transformer branch

Each stacked layer projects node representations through a linear map, activation, and dropout. The Transformer adds a shared propagation bias to each attention head's scaled query-key logits:

```text
bias(i,j) = log1p(P_final(i,j) / clamp(sum_j P_final(i,j), min=1e-12))
```

Attention masks exclude padded keys, and padded query/output positions do not enter graph pooling. Mean pooling uses only valid nodes. The bias is an encoding of final-time propagation; it is not the raw complex quantum amplitude.

With `use_attention_bias: false`, the Transformer remains active and uses its ordinary feature-based attention. In the historical implementation, this flag instead omitted the entire Transformer branch. The release's bias-removal control therefore cannot be mapped to historical results labelled “w/o QWGT.”

## Node-wise temporal branch

Extract the diagonal of each sampled propagation matrix:

```text
returns[i, k] = P_k[i, i]
```

For `temporal_mode: gru`, independently process each valid node's length-`T` scalar sequence. A scalar-to-hidden projection feeds a bidirectional GRU along the time axis. Pool over time, then over valid nodes, and apply the graph readout. Node indices are not treated as a recurrent sequence.

Two temporal controls are available:

- `mlp`: map the node's length-`T` return-probability vector through a linear layer and activation in place of temporal recurrence.
- `repeated_final`: replace every sampled return value with that node's final-time return value, then process the resulting length-`T` sequence using the GRU. This removes time variation while keeping the GRU and sequence length.

`use_sequence_model: false` disables this branch. Bidirectional recurrence is a neural sequence operation; its reverse pass does not implement inverse quantum evolution.

## Fusion, stacking, and padding

Fuse the graph-pooled Transformer representation and the temporal graph representation using concatenation (`cat`) or addition (`sum`), followed by a projection, activation, and dropout. Broadcast the fused graph vector back to each valid node before the next stacked layer. This graph pooling/broadcast design is retained from the source architecture. It is not a conventional local message-passing residual update, and node diversity can be reduced by broadcasting a shared graph vector.

After the stacked layers, graph pooling and the classifier produce one class-logit vector per graph. Variable-size batches preserve graph boundaries. Padding is a batching device and must not change the prediction of an individual graph.

## Corrections relative to the historical implementation

| Historical issue | Corrected release behavior |
|---|---|
| Propagation constructed before classifier training and detached | Learnable dynamics are model parameters evaluated inside the forward/training graph |
| Recurrent processing could follow node order | Every valid node is processed along sampled evolution times |
| Padding could affect attention or pooling | Valid-node masks are applied throughout batched graph processing |
| Disabling `use_attention_bias` omitted the Transformer branch | Disabling it removes only the probability bias and retains the Transformer |
| Held-out-fold accuracy consulted during epoch selection | Inner validation loss selects the checkpoint; outer test is evaluated after restoration |

These changes require new training. Historical manuscript scores cannot be attached to this corrected implementation. The package retains the graph broadcast/fusion design; it does not assert that retaining this design is optimal.

## Computational limits

Dense propagation stores `O(T * N^2)` values per graph. Dense matrix exponentials typically cost `O(N^3)` per sampled time, in addition to quadratic attention. The release targets small and medium graphs and does not establish large-graph scalability. A resource failure must remain visible instead of triggering an undocumented change to the graph population or experiment configuration.
