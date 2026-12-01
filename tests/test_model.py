"""Scientific invariance and ablation contracts of the corrected release."""
import itertools

import pytest
import torch
from torch_geometric.data import Batch, Data

from ctqwformer.model import CTQWFormer, TemporalEncoder


def graphs():
    generator = torch.Generator().manual_seed(7)
    return [
        Data(x=torch.randn(4, 2, generator=generator, dtype=torch.float64),
             edge_index=torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]]), y=torch.tensor([0])),
        Data(x=torch.randn(2, 2, generator=generator, dtype=torch.float64),
             edge_index=torch.tensor([[0, 1], [1, 0]]), y=torch.tensor([1])),
    ]


def test_transformer_only_does_not_construct_unused_dense_dynamics(monkeypatch):
    model = CTQWFormer(2, 2, hidden_dim=8, heads=2, num_layers=1,
                      use_attention_bias=False, use_sequence_model=False).double().eval()

    def unused(*args, **kwargs):
        raise AssertionError('Transformer-only baseline must not compute propagation tensors')

    monkeypatch.setattr(torch, 'matrix_exp', unused)
    logits = model(Batch.from_data_list(graphs()))
    assert logits.shape == (2, 2) and torch.isfinite(logits).all()
    assert not any(name.startswith('dynamics.') for name, _ in model.named_parameters())


@pytest.mark.parametrize("bias,sequence,mode,fusion", itertools.product(
    [False, True], [False, True], ["gru", "mlp", "repeated_final"], ["cat", "sum"]))
def test_ablation_models_preserve_permutation_and_batch_invariance(bias, sequence, mode, fusion):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = CTQWFormer(2, 2, hidden_dim=8, num_layers=2, heads=2, dropout=0,
                      use_attention_bias=bias, use_sequence_model=sequence,
                      temporal_mode=mode, fusion=fusion, num_steps=3).double().eval()
    items = graphs()
    y = model(Batch.from_data_list(items))
    assert y.shape == (2, 2) and torch.isfinite(y).all()
    single = torch.cat([model(Batch.from_data_list([g])) for g in items])
    torch.testing.assert_close(y, single, rtol=1e-9, atol=1e-9)
    permuted = []
    for g in items:
        p = torch.arange(g.num_nodes - 1, -1, -1)
        inv = torch.argsort(p)
        permuted.append(Data(x=g.x[p], edge_index=inv[g.edge_index]))
    torch.testing.assert_close(y, model(Batch.from_data_list(permuted)), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("family", ["ctqw", "heat", "rw"])
def test_classifier_loss_updates_the_learned_dynamics(family):
    torch.manual_seed(42)
    model = CTQWFormer(2, 2, hidden_dim=8, heads=2, num_layers=1, dropout=0,
                      dynamics=family, num_steps=3).double()
    batch = Batch.from_data_list(graphs())
    params = list(model.dynamics.parameters())
    before = [p.detach().clone() for p in params]
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    torch.nn.functional.cross_entropy(model(batch), batch.y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert sum(p.grad.abs().sum().item() for p in params) > 1e-12
    optimizer.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, params))


@pytest.mark.parametrize("mode", ["gru", "mlp", "repeated_final"])
def test_temporal_encoder_masks_nodes_and_uses_time_axis(mode):
    torch.manual_seed(42)
    module = TemporalEncoder(8, num_steps=3, mode=mode).double().eval()
    q = torch.rand(2, 3, 5, 5, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    y = module(q, mask)
    padded = torch.nn.functional.pad(q, (0, 4, 0, 4), value=73)
    extended_mask = torch.nn.functional.pad(mask, (0, 4), value=False)
    torch.testing.assert_close(y, module(padded, extended_mask), rtol=1e-10, atol=1e-10)
    y.square().sum().backward()
    assert (q.grad[1, :, 3:, 3:] == 0).all()
    if mode in {"gru", "repeated_final"}:
        seen = []
        handle = module.gru.register_forward_pre_hook(lambda m, args: seen.append(args[0].shape))
        module(q.detach(), mask)
        handle.remove()
        assert seen == [torch.Size([8, 3, 8])]
    if mode == "repeated_final":
        changed = q.detach().clone()
        changed[:, :-1] = 10
        torch.testing.assert_close(y, module(changed, mask))


def test_unbiased_attention_still_uses_node_features_and_single_nodes_work():
    torch.manual_seed(42)
    model = CTQWFormer(2, 2, hidden_dim=8, heads=2, num_layers=1, dropout=0,
                      use_attention_bias=False, use_sequence_model=False).double().eval()
    graph = Data(x=torch.ones(1, 2, dtype=torch.float64), edge_index=torch.empty(2, 0, dtype=torch.long))
    first = model(Batch.from_data_list([graph]))
    graph.x *= 20
    second = model(Batch.from_data_list([graph]))
    assert torch.isfinite(first).all()
    assert not torch.allclose(first, second)


@pytest.mark.parametrize("kwargs", [{"hidden_dim": 7, "heads": 2}, {"num_layers": 0},
    {"fusion": "typo"}, {"temporal_mode": "typo"}])
def test_invalid_architecture_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        CTQWFormer(2, 2, **kwargs)
