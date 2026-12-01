"""Data protocol tests use real local TU raw files and never access a server."""

import importlib
from collections import Counter

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import TUDataset


def module():
    return importlib.import_module("ctqwformer.data")


def write_tu_fixture(root, name="MUTAG", with_labels=True):
    raw = root / name / "raw"
    raw.mkdir(parents=True)
    rows = {
        "A": "1, 2\n2, 1\n2, 3\n3, 2\n5, 6\n6, 5\n6, 7\n7, 6\n",
        "graph_indicator": "1\n1\n1\n1\n2\n2\n2\n2\n",
        "graph_labels": "1\n-1\n",
    }
    if with_labels:
        rows["node_labels"] = "1\n2\n1\n2\n1\n2\n1\n2\n"
        rows["node_attributes"] = "5.0\n6.0\n7.0\n8.0\n5.0\n6.0\n7.0\n8.0\n"
    for suffix, value in rows.items():
        (raw / f"{name}_{suffix}.txt").write_text(value, encoding="utf-8")
    return {p.name: p.read_bytes() for p in raw.iterdir()}


def test_load_preserves_tu_node_labels_adds_degree_and_leaves_cache_unmodified(tmp_path):
    raw_before = write_tu_fixture(tmp_path)
    graphs = module().load_dataset("MUTAG", tmp_path)
    assert len(graphs) == 2
    graph = graphs[0]
    assert graph.x.shape == (4, 3)  # Two label channels, no continuous attributes, degree.
    torch.testing.assert_close(
        graph.x[:, :2], torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    )
    torch.testing.assert_close(
        graph.x[:, -1], torch.tensor([0.6309278, 0.9999970, 0.6309278, 0.0]),
        rtol=1e-5, atol=1e-7,
    )
    assert torch.isfinite(graph.x).all()
    graph.x.fill_(99)
    cached = TUDataset(root=str(tmp_path), name="MUTAG")
    assert cached[0].x.shape == (4, 2)
    assert {p.name: p.read_bytes() for p in (tmp_path / "MUTAG" / "raw").iterdir()} == raw_before
    assert module().load_dataset("MUTAG", tmp_path)[0].x.shape == (4, 3)


def test_featureless_graph_uses_only_degree(tmp_path):
    write_tu_fixture(tmp_path, name="IMDB-BINARY", with_labels=False)
    graph = module().load_dataset("IMDB-BINARY", tmp_path)[0]
    assert graph.x.shape == (4, 1)
    assert graph.x[-1, 0].item() == 0.0


def test_unknown_dataset_fails_before_creating_cache(tmp_path):
    with pytest.raises(ValueError, match="[Ss]upported"):
        module().load_dataset("not-a-benchmark", tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


def test_empty_graph_is_rejected_instead_of_filtered(monkeypatch, tmp_path):
    monkeypatch.setattr(module(), "TUDataset", lambda **kwargs: [
        Data(x=torch.empty(0, 1), edge_index=torch.empty(2, 0, dtype=torch.long),
             y=torch.tensor([0]), num_nodes=0)
    ])
    with pytest.raises(ValueError, match="[Ee]mpty|[Zz]ero"):
        module().load_dataset("MUTAG", tmp_path)


def test_splits_are_disjoint_stratified_reproducible_and_cover_each_test_once():
    labels = [0] * 50 + [1] * 50 + [2] * 50
    splits = module().make_splits(labels)
    assert splits == module().make_splits(labels)
    assert splits != module().make_splits(labels, seed=43)
    test_counts = Counter()
    for split in splits:
        train, val, test = (set(split[k]) for k in ("train", "val", "test"))
        assert not train & val and not train & test and not val & test
        assert train | val | test == set(range(150))
        assert len(train) == 121 and len(val) == 14 and len(test) == 15
        for partition in (train, val, test):
            assert {labels[i] for i in partition} == {0, 1, 2}
        test_counts.update(test)
    assert len(splits) == 10
    assert test_counts == Counter({i: 1 for i in range(150)})


@pytest.mark.parametrize("labels,kwargs", [
    ([0] * 9 + [1] * 20, {}),
    ([0] * 10 + [1] * 10 + [2] * 10, {"val_fraction": 0.01}),
    ([0] * 10 + [1] * 10, {"folds": 1}),
    ([0] * 10 + [1] * 10, {"val_fraction": 0}),
    ([0] * 10 + [1] * 10, {"val_fraction": 1}),
    ([], {}),
    ([[0], [1]], {}),
])
def test_impossible_stratified_protocol_raises_without_fallback(labels, kwargs):
    with pytest.raises(ValueError):
        module().make_splits(labels, **kwargs)


def test_inner_stratification_rejects_rounded_away_minority_class():
    with pytest.raises(ValueError, match='class|[Ss]tratify'):
        module().make_splits([0] * 4 + [1] * 100, folds=2, val_fraction=.1)


def test_synthetic_demo_is_seeded_two_class_fixed_width_and_preserves_rng():
    torch_state = torch.random.get_rng_state().clone()
    graphs = module().make_synthetic_dataset(seed=42, graphs_per_class=10)
    assert torch.equal(torch_state, torch.random.get_rng_state())
    assert len(graphs) == 20
    assert Counter(int(g.y.item()) for g in graphs) == {0: 10, 1: 10}
    for graph in graphs:
        assert 5 <= graph.num_nodes <= 9
        assert graph.x.shape == (graph.num_nodes, 1)
        torch.testing.assert_close(graph.x, torch.ones_like(graph.x))
        assert graph.edge_index.dtype == torch.long
    assert len(module().make_splits([int(g.y.item()) for g in graphs])) == 10
    assert module().dataset_fingerprint(graphs) == module().dataset_fingerprint(
        module().make_synthetic_dataset(seed=42, graphs_per_class=10)
    )
    assert module().dataset_fingerprint(graphs) != module().dataset_fingerprint(
        module().make_synthetic_dataset(seed=43, graphs_per_class=10)
    )


@pytest.mark.parametrize("field", ["x", "edge_index", "y", "order", "num_nodes"])
def test_fingerprint_binds_data_values_structure_and_graph_order(field):
    graphs = [
        Data(x=torch.ones(3, 1), edge_index=torch.tensor([[0, 1], [1, 0]]), y=torch.tensor([0]), num_nodes=3),
        Data(x=torch.zeros(3, 1), edge_index=torch.tensor([[0, 2], [2, 0]]), y=torch.tensor([1]), num_nodes=3),
    ]
    original = module().dataset_fingerprint(graphs)
    copies = [g.clone() for g in graphs]
    assert original == module().dataset_fingerprint(copies)
    if field == "order":
        copies.reverse()
    elif field == "num_nodes":
        copies[0].num_nodes = 4
    else:
        getattr(copies[0], field).reshape(-1)[0] += 1
    assert original != module().dataset_fingerprint(copies)
    assert len(original) == 64
