"""Link prediction on the Amazon Computers co-purchase graph.

Compares: common neighbour (no training) / MLP on features / MPNN with a
dot-product scorer / MPNN with an edge-message scorer.
Evaluated under two negative distributions: random pairs and 2-hop hard negatives.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import _compat  # noqa: F401  (PyG on Python >= 3.14)

from data import load_amazon, edge_split, adjacency_sets
from models import MPNN


class PairMLP(nn.Module):
    """No-graph baseline for link prediction: score(u, v) = MLP([x_u, x_v])."""

    def __init__(self, d_in, h=64):
        super().__init__()
        self.lin = nn.Linear(d_in, h)
        self.net = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 1))

    def encode(self, x, edge_index=None):
        return self.lin(x), None

    def score(self, h, h0, u, v):
        return self.net(torch.cat([h[u], h[v]], dim=-1)).squeeze(-1)


def random_negatives(m, num_nodes, rng):
    return torch.stack([
        torch.from_numpy(rng.integers(0, num_nodes, m)),
        torch.from_numpy(rng.integers(0, num_nodes, m)),
    ])


def hard_negatives(m, nbr, edge_set, num_nodes, rng):
    """2-hop negatives: u -> neighbour w -> neighbour v, with (u, v) not an edge."""
    out = []
    while len(out) < m:
        u = int(rng.integers(0, num_nodes))
        nb = nbr[u]
        if not nb:
            continue
        w = list(nb)[int(rng.integers(0, len(nb)))]
        nb2 = nbr[w]
        if not nb2:
            continue
        v = list(nb2)[int(rng.integers(0, len(nb2)))]
        if v == u or (u * num_nodes + v) in edge_set:
            continue
        out.append((u, v))
    return torch.tensor(out, dtype=torch.long).T


def auc(pos_scores, neg_scores):
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    return roc_auc_score(y, np.r_[pos_scores, neg_scores])


def train_mpnn(x, edge_index_train, train_e, val_pos, val_neg, kind, steps, h, seed):
    torch.manual_seed(seed)
    model = MPNN(x.size(1), num_classes=2, h=h)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()
    num_nodes = x.size(0)
    u, v = train_e[0], train_e[1]
    t0 = time.time()

    for s in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        h_all = model.encode(x, edge_index_train)
        h0 = model.lin(x)
        nu = torch.randint(0, num_nodes, (u.numel(),))
        nv = torch.randint(0, num_nodes, (v.numel(),))
        score = model.score_dot if kind == "dot" else model.score_edge
        ps = score(h_all, h0, u, v)
        ns = score(h_all, h0, nu, nv)
        target = torch.cat([torch.ones_like(ps), torch.zeros_like(ns)])
        loss = loss_fn(torch.cat([ps, ns]), target)
        loss.backward()
        opt.step()
        sched.step()

        if s == 1 or s % 50 == 0:
            model.eval()
            with torch.no_grad():
                h_all = model.encode(x, edge_index_train)
                h0 = model.lin(x)
                ps = score(h_all, h0, val_pos[0], val_pos[1]).numpy()
                ns = score(h_all, h0, val_neg[0], val_neg[1]).numpy()
            print(f"  [mpnn-{kind}] step {s:4d}  loss {loss.item():.4f}  "
                  f"val AUC {auc(ps, ns):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return model


def train_pair_mlp(x, train_e, val_pos, val_neg, steps, h, seed, batch=4096):
    torch.manual_seed(seed)
    model = PairMLP(x.size(1), h=h)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    num_nodes = x.size(0)
    u, v = train_e[0], train_e[1]
    t0 = time.time()

    for s in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        h_all, h0 = model.encode(x)
        idx = torch.randint(0, u.numel(), (batch,))
        nu = torch.randint(0, num_nodes, (batch,))
        nv = torch.randint(0, num_nodes, (batch,))
        ps = model.score(h_all, h0, u[idx], v[idx])
        ns = model.score(h_all, h0, nu, nv)
        target = torch.cat([torch.ones_like(ps), torch.zeros_like(ns)])
        loss = loss_fn(torch.cat([ps, ns]), target)
        loss.backward()
        opt.step()
        if s == 1 or s % 50 == 0:
            model.eval()
            with torch.no_grad():
                h_all, h0 = model.encode(x)
                ps = model.score(h_all, h0, val_pos[0], val_pos[1]).numpy()
                ns = model.score(h_all, h0, val_neg[0], val_neg[1]).numpy()
            print(f"  [mlp] step {s:4d}  loss {loss.item():.4f}  "
                  f"val AUC {auc(ps, ns):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--steps-mlp", type=int, default=150)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x, edge_index, y, num_classes = load_amazon(args.data_root)
    num_nodes = x.size(0)

    train_e, val_pos, test_pos = edge_split(edge_index, seed=args.seed)
    train_edges_bi = torch.cat([train_e, train_e.flip(0)], dim=1)  # both directions
    print(f"graph: {num_nodes} nodes, {edge_index.size(1)} directed edges", flush=True)
    print(f"split: train {train_e.size(1)}, val {val_pos.size(1)}, "
          f"test {test_pos.size(1)} undirected edges", flush=True)

    nbr = adjacency_sets(train_e, num_nodes)
    edge_set = set(int(a) * num_nodes + int(b) for a, b in train_e.t().tolist())

    rng = np.random.default_rng(args.seed)
    neg_val = random_negatives(val_pos.size(1), num_nodes, rng)
    neg_rand = random_negatives(test_pos.size(1), num_nodes, rng)
    print("building 2-hop hard negatives ...", flush=True)
    neg_hard = hard_negatives(test_pos.size(1), nbr, edge_set, num_nodes, rng)

    def cn_scores(u, v):
        return np.asarray([len(nbr[a] & nbr[b]) for a, b in zip(u.tolist(), v.tolist())],
                          dtype=np.float64)

    results = []

    ps = cn_scores(test_pos[0], test_pos[1])
    results.append(("Common neighbour", auc(ps, cn_scores(neg_rand[0], neg_rand[1])),
                    auc(ps, cn_scores(neg_hard[0], neg_hard[1]))))

    print("\ntraining MLP (no graph) ...", flush=True)
    m = train_pair_mlp(x, train_e, val_pos, neg_val, args.steps_mlp, args.hidden, args.seed)
    with torch.no_grad():
        h_all, h0 = m.encode(x)
        ps = m.score(h_all, h0, test_pos[0], test_pos[1]).numpy()
        r = m.score(h_all, h0, neg_rand[0], neg_rand[1]).numpy()
        hd = m.score(h_all, h0, neg_hard[0], neg_hard[1]).numpy()
    results.append(("MLP (no graph)", auc(ps, r), auc(ps, hd)))

    for kind, tag in [("dot", "MPNN + dot scorer"), ("edge", "MPNN + edge-message")]:
        print(f"\ntraining {tag} ...", flush=True)
        m = train_mpnn(x, train_edges_bi, train_e, val_pos, neg_val,
                       kind, args.steps, args.hidden, args.seed)
        score = m.score_dot if kind == "dot" else m.score_edge
        with torch.no_grad():
            h_all = m.encode(x, train_edges_bi)
            h0 = m.lin(x)
            ps = score(h_all, h0, test_pos[0], test_pos[1]).numpy()
            r = score(h_all, h0, neg_rand[0], neg_rand[1]).numpy()
            hd = score(h_all, h0, neg_hard[0], neg_hard[1]).numpy()
        results.append((tag, auc(ps, r), auc(ps, hd)))

    print(f"\n{'method':22s}{'random-neg AUC':>16s}{'hard-neg AUC':>14s}", flush=True)
    for tag, a1, a2 in results:
        print(f"{tag:22s}{a1:16.4f}{a2:14.4f}", flush=True)


if __name__ == "__main__":
    main()
