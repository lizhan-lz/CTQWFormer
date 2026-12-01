"""TU graph preprocessing, reproducible partitions and smoke-only synthetic data."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Iterable, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import degree


SUPPORTED_DATASETS = (
    "MUTAG", "PTC_MR", "PROTEINS", "DD", "IMDB-BINARY", "IMDB-MULTI",
)


def load_dataset(name: str, root: str | Path) -> list[Data]:
    """Download/load a full TU dataset and append its per-graph log-degree.

    PyG's default node-label features are preserved. Continuous node attributes
    remain disabled, matching the original ``TUDataset`` call. Graphs are cloned
    before preprocessing; the cached features are never augmented in place.
    No graph-size filter is applied. An empty graph is an error.
    """
    name = str(name).upper()
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Supported datasets: {', '.join(SUPPORTED_DATASETS)}; got {name!r}")
    source = TUDataset(root=str(Path(root)), name=name)
    graphs: list[Data] = []
    for index, original in enumerate(source):
        graph = original.clone()
        nodes = int(graph.num_nodes)
        if nodes == 0:
            raise ValueError(f"Empty graph in {name} at index {index}; no graphs were filtered")
        deg = degree(graph.edge_index[0], num_nodes=nodes, dtype=torch.float32)
        normalized = (torch.log1p(deg) / torch.log1p(deg.max() + 1e-5)).view(-1, 1)
        graph.x = normalized if graph.x is None else torch.cat([graph.x.float(), normalized], dim=1)
        if graph.x.shape[0] != nodes or not torch.isfinite(graph.x).all():
            raise ValueError(f"Invalid node features in {name} at index {index}")
        graphs.append(graph)
    if not graphs:
        raise ValueError(f"Empty dataset: {name}")
    return graphs


def make_splits(
    labels: Sequence[int], folds: int = 10, seed: int = 42, val_fraction: float = 0.1,
) -> list[dict[str, list[int]]]:
    """Create outer stratified CV with validation inside each outer training set.

    Fold numbers are one-based for the inner seed ``seed + fold_number``.
    Insufficient class counts or validation sizes fail explicitly rather than
    reducing the fold count or using an unstratified split.
    """
    y = np.asarray(labels)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("labels must be a nonempty one-dimensional sequence")
    if isinstance(folds, bool) or not isinstance(folds, (int, np.integer)) or folds < 2:
        raise ValueError("folds must be an integer of at least 2")
    if not math.isfinite(val_fraction) or not 0 < val_fraction < 1:
        raise ValueError("val_fraction must lie strictly between 0 and 1")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Stratified graph classification requires at least two classes")
    if np.any(counts < folds):
        raise ValueError(
            f"Each class needs at least {folds} graphs for stratified outer CV; "
            f"class counts are {dict(zip(classes.tolist(), counts.tolist()))}"
        )
    indices = np.arange(len(y))
    outer = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    result = []
    for fold, (trainval, test) in enumerate(outer.split(indices, y), start=1):
        try:
            train, val = train_test_split(
                trainval, test_size=val_fraction, stratify=y[trainval], random_state=seed + fold,
            )
        except ValueError as error:
            raise ValueError(
                f"Cannot stratify inner validation in outer fold {fold} with "
                f"val_fraction={val_fraction}: {error}. No fallback was applied."
            ) from error
        if any(not np.array_equal(np.unique(y[partition]), classes) for partition in (train, val, test)):
            raise ValueError(
                f'Cannot stratify outer fold {fold}: rounding removes a class from a partition. '
                'Increase class counts or val_fraction; no fallback was applied.'
            )
        result.append({"train": train.tolist(), "val": val.tolist(), "test": test.tolist()})
    return result


def make_synthetic_dataset(seed: int = 42, graphs_per_class: int = 10) -> list[Data]:
    """Return tiny cycle/star graphs with constant one-channel node features.

    These generated graphs are for CPU integration demos only. A local random
    generator avoids changing the caller's PyTorch random state.
    """
    if isinstance(graphs_per_class, bool) or not isinstance(graphs_per_class, int) or graphs_per_class < 1:
        raise ValueError("graphs_per_class must be a positive integer")
    generator = torch.Generator().manual_seed(seed)
    graphs = []
    for label in (0, 1):
        for _ in range(graphs_per_class):
            nodes = int(torch.randint(5, 10, (1,), generator=generator).item())
            if label == 0:
                edges = [(i, (i + 1) % nodes) for i in range(nodes)]
            else:
                edges = [(0, i) for i in range(1, nodes)]
            edges += [(j, i) for i, j in edges]
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            permutation = torch.randperm(nodes, generator=generator)
            graphs.append(Data(
                x=torch.ones(nodes, 1), edge_index=permutation[edge_index],
                y=torch.tensor([label], dtype=torch.long), num_nodes=nodes,
            ))
    order = torch.randperm(len(graphs), generator=generator).tolist()
    return [graphs[index] for index in order]


def dataset_fingerprint(dataset: Iterable[Data]) -> str:
    """SHA-256 binding graph order, node count and ordered x/edge_index/y tensors.

    Tensor metadata and length-prefixed bytes prevent shape/dtype or field
    boundary ambiguity. Other PyG attributes are outside the model-input hash.
    """
    digest = hashlib.sha256(b"ctqwformer-dataset-v1")

    def feed(value: bytes) -> None:
        digest.update(struct.pack(">Q", len(value)))
        digest.update(value)

    count = 0
    for count, graph in enumerate(dataset, start=1):
        feed(str(count - 1).encode("ascii"))
        feed(str(graph.num_nodes).encode("ascii"))
        for field in ("x", "edge_index", "y"):
            value = getattr(graph, field, None)
            feed(field.encode("ascii"))
            if value is None:
                feed(b"None")
                continue
            tensor = value.detach().cpu().contiguous()
            feed(json.dumps({"dtype": str(tensor.dtype), "shape": list(tensor.shape)}, sort_keys=True).encode("ascii"))
            feed(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    feed(str(count).encode("ascii"))
    return digest.hexdigest()
