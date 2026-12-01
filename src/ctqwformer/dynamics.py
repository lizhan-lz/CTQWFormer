"""Differentiable dense graph dynamics used by CTQWFormer.

All families share a symmetric nonnegative adjacency and its combinatorial
Laplacian. Random-walk indices are discrete hop counts, not continuous time.
"""
import math

import torch
from torch import nn


class DynamicsEncoder(nn.Module):
    """Compute ``[T, N, N]`` propagation tensors from one graph.

    Learned edge weights use the original sigmoid endpoint MLP. Fixed weights
    are binary on the supplied directed edges before symmetrization. CTQW uses
    ``|exp(-itL)|²``, heat uses ``exp(-tL)``, and RW uses row-stochastic powers.
    RW adds a self-transition only at isolated nodes. Existing self-loops have
    no effect on any family because they cancel in the Laplacian.
    """

    def __init__(self, input_dim, dynamics="ctqw", learnable=True, num_steps=4,
                 delta_t=1.0, hamiltonian_hidden_dim=16):
        super().__init__()
        if dynamics not in {"ctqw", "heat", "rw"}:
            raise ValueError("dynamics must be 'ctqw', 'heat', or 'rw'")
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        if input_dim < 1 or hamiltonian_hidden_dim < 1:
            raise ValueError("Feature and Hamiltonian hidden dimensions must be positive")
        if not math.isfinite(delta_t) or delta_t <= 0:
            raise ValueError("delta_t must be finite and positive")
        if dynamics == "rw" and float(delta_t) != int(delta_t):
            raise ValueError("Random walk delta_t must be a positive integer hop interval")
        if not isinstance(learnable, bool):
            raise ValueError("learnable must be a boolean")
        self.input_dim = input_dim
        self.family = dynamics
        self.learnable = learnable
        self.num_steps = num_steps
        self.delta_t = float(delta_t)
        self.register_buffer("time_steps", torch.arange(1, num_steps + 1, dtype=torch.float64) * delta_t)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * input_dim, hamiltonian_hidden_dim),
            nn.ReLU(),
            nn.Linear(hamiltonian_hidden_dim, 1),
            nn.Sigmoid(),
        ) if learnable else None

    def _adjacency(self, x, edge_index):
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != self.input_dim:
            raise ValueError("x must have shape [nonempty N, input_dim]")
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError("x must contain finite floating-point features")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.long:
            raise ValueError("edge_index must be a torch.long tensor of shape [2, E]")
        if edge_index.device != x.device:
            raise ValueError("edge_index and x must be on the same device")
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= len(x)):
            raise ValueError("edge_index contains an out-of-range node")
        row, col = edge_index
        adjacency = x.new_zeros(len(x), len(x))
        if self.edge_mlp is not None:
            weights = self.edge_mlp(torch.cat([x[row], x[col]], dim=-1)).squeeze(-1)
            adjacency.index_put_((row, col), weights, accumulate=True)
        else:
            adjacency[row, col] = 1
        return (adjacency + adjacency.T) / 2

    def forward(self, x, edge_index):
        adjacency = self._adjacency(x, edge_index)
        # Removing self-loops is algebraically identical to forming D - A.
        adjacency = adjacency - torch.diag(adjacency.diagonal())
        degree = adjacency.sum(dim=-1)
        laplacian = torch.diag(degree) - adjacency
        times = self.time_steps.to(x)
        if self.family == "ctqw":
            unitary = torch.matrix_exp(-1j * times[:, None, None] * laplacian[None])
            return unitary.abs().square()
        if self.family == "heat":
            return torch.matrix_exp(-times[:, None, None] * laplacian[None])
        nonisolated = degree > 0
        denominator = torch.where(nonisolated, degree, torch.ones_like(degree))
        transition = adjacency / denominator[:, None]
        transition = transition + torch.diag((~nonisolated).to(x.dtype))
        return torch.stack([
            torch.linalg.matrix_power(transition, (k + 1) * int(self.delta_t))
            for k in range(self.num_steps)
        ])
