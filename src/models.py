"""Models: no-graph MLP baseline, GCN / GraphSAGE baselines, edge-message MPNN."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """No-graph baseline: uses node features only."""

    def __init__(self, d_in, num_classes, h=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, num_classes),
        )

    def forward(self, x, edge_index=None):
        return self.net(x)


class GCN(nn.Module):
    """Standard 2-layer GCN (PyG)."""

    def __init__(self, d_in, num_classes, h=64):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.c1 = GCNConv(d_in, h)
        self.c2 = GCNConv(h, h)
        self.out = nn.Linear(h, num_classes)

    def forward(self, x, edge_index):
        x = F.relu(self.c1(x, edge_index))
        x = F.relu(self.c2(x, edge_index))
        return self.out(x)


class GraphSAGE(nn.Module):
    """Standard 2-layer GraphSAGE (PyG)."""

    def __init__(self, d_in, num_classes, h=64):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.c1 = SAGEConv(d_in, h)
        self.c2 = SAGEConv(h, h)
        self.out = nn.Linear(h, num_classes)

    def forward(self, x, edge_index):
        x = F.relu(self.c1(x, edge_index))
        x = F.relu(self.c2(x, edge_index))
        return self.out(x)


class MPNN(nn.Module):
    """Edge-message passing network (LaGNA skeleton).

    Compared with GCN, the message on an edge is produced by an MLP
    ``m_ij = MLP([h_i, h_j])`` instead of a degree-weighted sum of neighbour
    features, so the model can represent *what kind of relation* an edge is.

    Two things are essential for it to converge as fast as GCN:
      * symmetric normalisation  1 / sqrt(d_i * d_j)
      * a residual node update instead of a deep per-step MLP
    """

    def __init__(self, d_in, num_classes, h=64, layers=2, dropout=0.3):
        super().__init__()
        self.lin = nn.Linear(d_in, h)
        mk_msg = lambda: nn.Sequential(
            nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, h))
        self.msgs = nn.ModuleList([mk_msg() for _ in range(layers)])
        self.nods = nn.ModuleList([nn.Linear(2 * h, h) for _ in range(layers)])
        self.out = nn.Linear(h, num_classes)
        # used only by link prediction: score(u, v) = MLP([h_u, h_v, m_uv])
        self.scorer = nn.Sequential(
            nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, 1))
        self.dropout = dropout

    def encode(self, x, edge_index):
        src, dst = edge_index
        device = x.device
        deg = torch.zeros(x.size(0), device=device).index_add_(
            0, dst, torch.ones(dst.numel(), device=device)).clamp(min=1)
        inv = deg.pow(-0.5)
        coef = (inv[dst] * inv[src]).unsqueeze(-1)

        h = F.relu(self.lin(x))
        for msg, nod in zip(self.msgs, self.nods):
            m = msg(torch.cat([h[dst], h[src]], dim=-1)) * coef
            agg = torch.zeros_like(h).index_add_(0, dst, m)
            agg = F.dropout(agg, self.dropout, training=self.training)
            h = h + F.relu(nod(torch.cat([h, agg], dim=-1)))
        return h

    def forward(self, x, edge_index):
        return self.out(self.encode(x, edge_index))

    # ---- link-prediction scorers -------------------------------------------------
    def score_dot(self, h, h0, u, v):
        return (h[u] * h[v]).sum(-1)

    def score_edge(self, h, h0, u, v):
        """Score an arbitrary pair with an edge-message MLP (LaGNA's ĝ applied to (u, v))."""
        m = self.msgs[0](torch.cat([h0[u], h0[v]], dim=-1))
        return self.scorer(torch.cat([h[u], h[v], m], dim=-1)).squeeze(-1)
