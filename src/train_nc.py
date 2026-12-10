"""Node classification on the Amazon Computers co-purchase graph.

Trains and compares: MLP (no graph) / GCN / GraphSAGE / edge-message MPNN.
"""
import argparse
import time

import torch
import torch.nn.functional as F

import _compat  # noqa: F401  (PyG on Python >= 3.14)
from sklearn.metrics import accuracy_score, f1_score

from data import load_amazon, stratified_split
from models import MLP, GCN, GraphSAGE, MPNN


def train_one(model, x, edge_index, y, tr, va, te, epochs, lr, wd, use_sched, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
             if use_sched else None)
    best = (-1.0, None)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[tr], y[tr])
        loss.backward()
        opt.step()
        if sched:
            sched.step()

        if ep % 20 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                out = model(x, edge_index)
            f1 = f1_score(y[va], out[va].argmax(1), average="macro")
            if f1 > best[0]:
                best = (f1, {k: v.detach().clone() for k, v in model.state_dict().items()})
            print(f"  [{tag}] ep {ep:3d}  loss {loss.item():.4f}  "
                  f"val macro-F1 {f1:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    model.load_state_dict(best[1])
    model.eval()
    with torch.no_grad():
        pred = model(x, edge_index)[te].argmax(1)
    return accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro")


CONFIGS = [
    ("MLP (no graph)",     lambda d, c, h: MLP(d, c, h),        200, 5e-3, False),
    ("GCN",                lambda d, c, h: GCN(d, c, h),        200, 5e-3, False),
    ("GraphSAGE",          lambda d, c, h: GraphSAGE(d, c, h),  200, 5e-3, False),
    ("Edge-message MPNN",  lambda d, c, h: MPNN(d, c, h),       300, 3e-3, True),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0,
                   help="override epochs for every model (0 = use the per-model default)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    x, edge_index, y, num_classes = load_amazon(args.data_root)
    n = x.size(0)
    tr, va, te = stratified_split(y, num_classes, seed=args.seed)
    print(f"graph: {n} nodes, {edge_index.size(1)} directed edges, "
          f"{x.size(1)} features, {num_classes} classes", flush=True)
    print(f"split: train {tr.numel()}, val {va.numel()}, test {te.numel()}", flush=True)

    print(f"\n{'model':22s}{'accuracy':>10s}{'macro-F1':>10s}", flush=True)
    for tag, make, epochs, lr, sched in CONFIGS:
        torch.manual_seed(args.seed)
        model = make(x.size(1), num_classes, args.hidden)
        acc, f1 = train_one(model, x, edge_index, y, tr, va, te,
                            args.epochs or epochs, lr, 5e-4, sched, tag)
        print(f"{tag:22s}{acc:10.4f}{f1:10.4f}", flush=True)


if __name__ == "__main__":
    main()
