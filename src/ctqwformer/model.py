"""Corrected CTQWFormer with masked attention and per-node temporal encoding.

The historical graph-pool/broadcast layer structure is retained. Corrections
change the implementation version: historical weights and scores do not
transfer without retraining and an independently specified evaluation protocol.
"""
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from .dynamics import DynamicsEncoder


class TemporalEncoder(nn.Module):
    """Encode each valid node's return-probability trajectory, then pool nodes.

    ``gru`` applies a shared scalar projection and BiGRU over time, followed by
    time mean pooling. ``mlp`` projects the complete T-vector with one MLP.
    ``repeated_final`` repeats the last return probability across all T steps
    and otherwise uses the same BiGRU as ``gru``.
    """

    def __init__(self, hidden_dim, num_steps, mode="gru"):
        super().__init__()
        if mode not in {"gru", "mlp", "repeated_final"}:
            raise ValueError("temporal_mode must be 'gru', 'mlp', or 'repeated_final'")
        self.mode = mode
        self.num_steps = num_steps
        if mode == "mlp":
            self.embedding = nn.Sequential(nn.Linear(num_steps, hidden_dim), nn.ReLU())
            readout_dim = hidden_dim
        else:
            self.embedding = nn.Linear(1, hidden_dim)
            self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
            readout_dim = 2 * hidden_dim
        self.readout = nn.Sequential(nn.Linear(readout_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim))

    def forward(self, probabilities, mask):
        if probabilities.ndim != 4 or probabilities.shape[-1] != probabilities.shape[-2]:
            raise ValueError("Expected square [B, T, N, N] probabilities")
        batch_size, steps, nodes, _ = probabilities.shape
        if steps != self.num_steps or mask.shape != (batch_size, nodes) or mask.dtype != torch.bool:
            raise ValueError("Temporal shape or valid-node mask does not match configuration")
        counts = mask.sum(dim=1)
        if (counts == 0).any():
            raise ValueError("Every graph must have at least one valid node")
        trajectories = probabilities.diagonal(dim1=-2, dim2=-1).transpose(1, 2)[mask]
        if self.mode == "repeated_final":
            trajectories = trajectories[:, -1:].expand(-1, steps)
        if self.mode == "mlp":
            node_embeddings = self.embedding(trajectories)
        else:
            sequence, _ = self.gru(self.embedding(trajectories.unsqueeze(-1)))
            node_embeddings = sequence.mean(dim=1)
        graph_ids = torch.arange(batch_size, device=mask.device)[:, None].expand_as(mask)[mask]
        pooled = node_embeddings.new_zeros(batch_size, node_embeddings.shape[-1])
        pooled.index_add_(0, graph_ids, node_embeddings)
        return self.readout(pooled / counts[:, None].to(pooled.dtype))


class _BiasedTransformer(nn.Module):
    """Original pre-norm attention formula with valid-node masking."""

    def __init__(self, hidden_dim, heads):
        super().__init__()
        self.heads = heads
        self.scale = (hidden_dim // heads) ** -.5
        self.to_q = nn.Linear(hidden_dim, hidden_dim)
        self.to_k = nn.Linear(hidden_dim, hidden_dim)
        self.to_v = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(),
                                 nn.Linear(4 * hidden_dim, hidden_dim))

    def forward(self, x, mask, probabilities=None):
        batch_size, nodes, width = x.shape
        z = self.norm1(x)
        q, k, v = [projection(z).view(batch_size, nodes, self.heads, width // self.heads).transpose(1, 2)
                   for projection in (self.to_q, self.to_k, self.to_v)]
        scores = (q @ k.transpose(-2, -1)) * self.scale
        if probabilities is not None:
            terminal = probabilities[:, -1]
            terminal = terminal / terminal.sum(-1, keepdim=True).clamp(min=1e-12)
            scores = scores + torch.log1p(terminal).unsqueeze(1)
        scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)
        weighted = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch_size, nodes, width)
        x = x + self.fc_out(weighted)
        x = x + self.mlp(self.norm2(x))
        return x * mask.unsqueeze(-1).to(x.dtype)


class _GraphLayer(nn.Module):
    def __init__(self, hidden_dim, heads, dropout, fusion, use_attention_bias,
                 use_sequence_model, num_steps, temporal_mode):
        super().__init__()
        self.use_attention_bias = use_attention_bias
        self.fusion = fusion
        self.before = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.transformer = _BiasedTransformer(hidden_dim, heads)
        self.temporal = TemporalEncoder(hidden_dim, num_steps, temporal_mode) if use_sequence_model else None
        fusion_dim = 2 * hidden_dim if fusion == "cat" and use_sequence_model else hidden_dim
        self.after = nn.Sequential(nn.Linear(fusion_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x, probabilities, mask):
        transformed = self.transformer(self.before(x), mask,
                                       probabilities if self.use_attention_bias else None)
        weights = mask.unsqueeze(-1).to(x.dtype)
        pooled = (transformed * weights).sum(dim=1) / weights.sum(dim=1)
        if self.temporal is not None:
            temporal = self.temporal(probabilities, mask)
            pooled = torch.cat([pooled, temporal], dim=-1) if self.fusion == "cat" else pooled + temporal
        return self.after(pooled)


class CTQWFormer(nn.Module):
    """Graph classifier retaining CTQW attention, temporal fusion and broadcast.

    ``forward`` accepts a PyG Batch (or a single Data object) and returns graph
    logits of shape [B, num_classes]. The learned operator is recomputed online
    so a regular optimizer over ``model.parameters()`` trains it jointly.
    Disabling attention bias retains ordinary Transformer attention.
    """

    def __init__(self, input_dim, num_classes, hidden_dim=64, num_layers=2, heads=4,
                 dropout=.3, fusion="cat", use_attention_bias=True, use_sequence_model=True,
                 dynamics="ctqw", learnable=True, num_steps=4, delta_t=1.0,
                 temporal_mode="gru", hamiltonian_hidden_dim=16):
        super().__init__()
        if hidden_dim < 1 or heads < 1 or hidden_dim % heads or num_layers < 1:
            raise ValueError("Positive dimensions/layers and hidden_dim divisible by heads are required")
        if input_dim < 1 or num_classes < 1 or not 0 <= dropout < 1:
            raise ValueError("Invalid input/classes dimensions or dropout")
        if fusion not in {"cat", "sum"}:
            raise ValueError("fusion must be 'cat' or 'sum'")
        if temporal_mode not in {"gru", "mlp", "repeated_final"}:
            raise ValueError("Unknown temporal_mode")
        if not isinstance(use_attention_bias, bool) or not isinstance(use_sequence_model, bool):
            raise ValueError("Branch ablation flags must be booleans")
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([
            _GraphLayer(hidden_dim, heads, dropout, fusion, use_attention_bias,
                        use_sequence_model, num_steps, temporal_mode)
            for _ in range(num_layers)
        ])
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))
        self.uses_dynamics = use_attention_bias or use_sequence_model
        # Initialize downstream weights before the optional edge MLP so a common
        # seed gives identical downstream initialization for fixed/learned cells.
        self.dynamics = DynamicsEncoder(input_dim, dynamics=dynamics, learnable=learnable,
                                        num_steps=num_steps, delta_t=delta_t,
                                        hamiltonian_hidden_dim=hamiltonian_hidden_dim) if self.uses_dynamics else None

    def forward(self, data):
        if data.x is None or data.x.ndim != 2 or not len(data.x) or not torch.isfinite(data.x).all():
            raise ValueError('Expected nonempty finite node features')
        if getattr(data, "batch", None) is None:
            data = Batch.from_data_list([data])
        dense, mask = to_dense_batch(self.embedding(data.x), data.batch)
        nmax = dense.shape[1]
        q = None
        if self.uses_dynamics:
            probabilities = []
            for graph in data.to_data_list():
                propagation = self.dynamics(graph.x, graph.edge_index)
                padding = nmax - graph.num_nodes
                probabilities.append(torch.nn.functional.pad(propagation, (0, padding, 0, padding)))
            q = torch.stack(probabilities)
        for layer in self.layers:
            graph_embedding = layer(dense, q, mask)
            dense = graph_embedding[:, None, :].expand(-1, nmax, -1)
        return self.classifier(graph_embedding)
