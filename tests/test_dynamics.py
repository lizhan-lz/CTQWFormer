"""Numerical and gradient contracts for graph propagation families."""
import math

import pytest
import torch

from ctqwformer.dynamics import DynamicsEncoder


def graph():
    x = torch.tensor([[1., .2], [.3, 1.1], [.8, -.4], [.1, .7]], dtype=torch.float64)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    return x, edges  # node 3 is isolated


@pytest.mark.parametrize("family", ["ctqw", "heat", "rw"])
@pytest.mark.parametrize("learnable", [False, True])
def test_probability_conservation_permutation_and_isolated_nodes(family, learnable):
    torch.manual_seed(17)
    x, edges = graph()
    encoder = DynamicsEncoder(2, dynamics=family, learnable=learnable, num_steps=3).double()
    q = encoder(x, edges)
    assert q.shape == (3, 4, 4)
    assert torch.isfinite(q).all()
    assert q.min() >= -1e-12
    torch.testing.assert_close(q.sum(-1), torch.ones(3, 4, dtype=q.dtype), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(q[:, 3], torch.tensor([[0., 0., 0., 1.]]).double().repeat(3, 1))
    p = torch.tensor([2, 0, 3, 1])
    inv = torch.argsort(p)
    torch.testing.assert_close(encoder(x[p], inv[edges]), q[:, p][:, :, p], rtol=1e-10, atol=1e-10)
    if family != "rw":
        torch.testing.assert_close(q, q.transpose(-2, -1), rtol=1e-10, atol=1e-10)
    if not learnable:
        assert sum(p.numel() for p in encoder.parameters()) == 0


def test_two_node_kernels_have_hand_derived_values():
    x = torch.ones(2, 1, dtype=torch.float64)
    edges = torch.tensor([[0, 1], [1, 0]])
    quantum = DynamicsEncoder(1, learnable=False, num_steps=1, delta_t=math.pi / 4).double()(x, edges)
    torch.testing.assert_close(quantum[0], torch.full((2, 2), .5, dtype=x.dtype))
    heat = DynamicsEncoder(1, dynamics="heat", learnable=False, num_steps=1).double()(x, edges)
    stay, move = (1 + math.exp(-2)) / 2, (1 - math.exp(-2)) / 2
    torch.testing.assert_close(heat[0], torch.tensor([[stay, move], [move, stay]], dtype=x.dtype))
    walk = DynamicsEncoder(1, dynamics="rw", learnable=False, num_steps=2).double()(x, edges)
    torch.testing.assert_close(walk, torch.tensor([[[0., 1.], [1., 0.]], [[1., 0.], [0., 1.]]]).double())


@pytest.mark.parametrize("family", ["ctqw", "heat", "rw"])
def test_learned_operator_receives_gradients_and_updates(family):
    torch.manual_seed(42)
    x, edges = graph()
    encoder = DynamicsEncoder(2, dynamics=family, num_steps=3).double()
    before = [p.detach().clone() for p in encoder.parameters()]
    optimizer = torch.optim.Adam(encoder.parameters(), lr=.01)
    q = encoder(x, edges)
    weights = torch.arange(q.numel(), dtype=q.dtype).reshape(q.shape).square()
    (q * weights).sum().backward()
    grads = [p.grad for p in encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 1e-8
    optimizer.step()
    assert any(not torch.equal(old, new) for old, new in zip(before, encoder.parameters()))


@pytest.mark.parametrize("kwargs", [
    {"num_steps": 0}, {"num_steps": 1.5}, {"delta_t": 0}, {"delta_t": float("nan")},
    {"dynamics": "unknown"}, {"dynamics": "rw", "delta_t": .5},
])
def test_invalid_propagation_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        DynamicsEncoder(2, **kwargs)


def test_empty_and_single_edge_graphs_and_feature_dtype():
    for family in ["ctqw", "heat", "rw"]:
        encoder = DynamicsEncoder(2, dynamics=family, num_steps=2).double()
        empty = encoder(torch.ones(1, 2, dtype=torch.float64), torch.empty(2, 0, dtype=torch.long))
        torch.testing.assert_close(empty, torch.ones(2, 1, 1, dtype=torch.float64))
        single = encoder(torch.ones(2, 2, dtype=torch.float64), torch.tensor([[0], [1]]))
        assert single.shape == (2, 2, 2)
        assert single.dtype == torch.float64
