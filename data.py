"""TU graph loading and stratified train/validation/test partitions."""
import math
from pathlib import Path
from typing import Sequence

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
