"""Neural models: the spiking graph neural network (SGNN) and its single-branch variants (PyTorch).

SGNN = spike branch (LIF layer on latency-encoded fingerprints) + graph branch (GraphConv stack on the
4-node descriptor graph), each giving 5 logits, concatenated and mixed by a linear fusion layer.
The graph branch uses a dense 4x4 adjacency matrix (config.NODES, config.EDGES).

    kind   inputs                                   module
    sgnn   nodes (dense descriptors) + bits         SGNN(branches=("snn", "gnn"))
    snn    bits                                     SGNN(branches=("snn",))
    gnn    nodes with fingerprint bits appended     SGNN(branches=("gnn",))

The baselines on the sequential encoding are in baselines.py.
"""
from __future__ import annotations

import torch
from torch import nn

from . import config


class _Spike(torch.autograd.Function):
    """Heaviside step forward; sigmoid surrogate derivative k*s(kx)(1-s(kx)) backward."""

    @staticmethod
    def forward(ctx, x, slope):
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(ctx.slope * x)
        return grad * ctx.slope * s * (1 - s), None


class LIF(nn.Module):
    """Leaky integrate-and-fire layer: U[t] = beta*U[t-1] + W x[t] - S[t-1]*theta, S[t] = H(U[t] - theta), U[0] = 0.

    Returns firing rates (mean spikes over time).
    """

    def __init__(self, n_in: int, n_hidden: int, beta: float, threshold: float, slope: float):
        super().__init__()
        self.fc = nn.Linear(n_in, n_hidden)
        self.beta, self.threshold, self.slope = beta, threshold, slope

    def forward(self, x):                      # x: (B, T, n_in) spikes
        mem = x.new_zeros(x.shape[0], self.fc.out_features)
        spikes = []
        for t in range(x.shape[1]):
            mem = self.beta * mem + self.fc(x[:, t])
            s = _Spike.apply(mem - self.threshold, self.slope)
            mem = mem - s * self.threshold
            spikes.append(s)
        return torch.stack(spikes, 1).mean(1)


def latency_encode(bits, time_steps: int):
    """(B, D) binary -> (B, T, D): each set bit fires once, at step (bit index mod T)."""
    d = bits.shape[1]
    mask = (torch.arange(d, device=bits.device) % time_steps
            == torch.arange(time_steps, device=bits.device)[:, None]).to(bits.dtype)
    return bits[:, None, :] * mask


def adjacency() -> torch.Tensor:
    a = torch.zeros(len(config.NODES), len(config.NODES))
    for u, v in config.EDGES:
        i, j = config.NODES.index(u), config.NODES.index(v)
        a[i, j] = a[j, i] = 1.0
    return a


class GraphConv(nn.Module):
    """x_i' = W_root x_i + W_rel sum_{j in N(i)} x_j + b"""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.root = nn.Linear(n_in, n_out, bias=False)
        self.rel = nn.Linear(n_in, n_out)

    def forward(self, x, adj):                 # x: (B, 4, n_in)
        return self.root(x) + self.rel(adj @ x)


class SGNN(nn.Module):
    def __init__(self, n_node: int, n_bits: int, n_classes: int = 5, branches=("snn", "gnn"),
                 snn_hidden=64, beta=0.5, threshold=1.0, time_steps=16, surrogate_slope=1.0,
                 gnn_hidden=64, gnn_layers=7, **_):
        super().__init__()
        self.branches, self.time_steps = tuple(branches), time_steps
        if "snn" in self.branches:
            self.lif = LIF(n_bits, snn_hidden, beta, threshold, surrogate_slope)
            self.snn_out = nn.Linear(snn_hidden, n_classes)
        if "gnn" in self.branches:
            self.register_buffer("adj", adjacency())
            self.convs = nn.ModuleList(GraphConv(n_node if i == 0 else gnn_hidden, gnn_hidden)
                                       for i in range(gnn_layers))
            self.gnn_out = nn.Linear(gnn_hidden, n_classes)
        if len(self.branches) == 2:
            self.fusion = nn.Linear(2 * n_classes, n_classes)

    def forward(self, nodes, bits):
        out = []
        if "snn" in self.branches:
            out.append(self.snn_out(self.lif(latency_encode(bits, self.time_steps))))
        if "gnn" in self.branches:
            h = nodes
            for conv in self.convs:
                h = torch.relu(conv(h, self.adj))
            out.append(self.gnn_out(h.mean(1)))          # mean pooling over the 4 nodes
        return self.fusion(torch.cat(out, 1)) if len(out) == 2 else out[0]


_BRANCHES = {"sgnn": ("snn", "gnn"), "snn": ("snn",), "gnn": ("gnn",)}


def build(kind: str, n_node: int, n_bits: int, params: dict) -> nn.Module:
    return SGNN(n_node, n_bits, len(config.CATEGORIES), _BRANCHES[kind], **params)
