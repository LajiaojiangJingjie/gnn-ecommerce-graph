"""Dataset loading and splitting utilities."""
import torch
from torch_geometric.datasets import Amazon


def normalize_rows(x):
    """L2-normalise each row (767-dim bag-of-words features have very different scales)."""
    return x / x.norm(2, dim=1, keepdim=True).clamp(min=1e-6)


def load_amazon(root="data", name="Computers"):
    """Load an Amazon co-purchase graph. Returns (x, edge_index, y, num_classes)."""
    ds = Amazon(root=root, name=name)
    data = ds[0]
    return normalize_rows(data.x), data.edge_index, data.y, int(ds.num_classes)


def stratified_split(y, num_classes, seed=0, train=0.6, val=0.2):
    """Stratified train/val/test split. Returns three index tensors."""
    g = torch.Generator().manual_seed(seed)
    tr, va, te = [], [], []
    for c in range(num_classes):
        idx = (y == c).nonzero().flatten()
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        n = idx.numel()
        a, b = int(train * n), int((train + val) * n)
        tr.append(idx[:a])
        va.append(idx[a:b])
        te.append(idx[b:])
    return torch.cat(tr), torch.cat(va), torch.cat(te)


def undirected(edge_index):
    """Keep one direction per undirected edge (assumes i<j for the retained one)."""
    row, col = edge_index
    return edge_index[:, row < col]


def edge_split(edge_index, seed=0, train=0.85, val=0.05):
    """Split undirected edges into train / val / test. Returns three (2, E) tensors."""
    und = undirected(edge_index)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(und.size(1), generator=g)
    n = perm.numel()
    n_val, n_test = int(val * n), int((1.0 - train - val) * n)
    n_train = n - n_val - n_test
    return (
        und[:, perm[:n_train]],
        und[:, perm[n_train:n_train + n_val]],
        und[:, perm[n_train + n_val:]],
    )


def adjacency_sets(edges, num_nodes):
    """Adjacency list of Python sets, built from a (2, E) edge tensor."""
    nbr = [set() for _ in range(num_nodes)]
    for u, v in edges.t().tolist():
        nbr[u].add(v)
        nbr[v].add(u)
    return nbr
