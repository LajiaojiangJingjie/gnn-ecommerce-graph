# E-commerce Graph Learning: co-purchase graph (Amazon Computers)

![Results](assets/results.png)

Node classification and link prediction on a **product co-purchase graph** with a
hand-written edge-message passing network (no `torch_geometric.nn.MessagePassing`),
plus a no-graph MLP baseline, GCN / GraphSAGE baselines, and a common-neighbour heuristic.

The model is a migration of the message-passing skeleton from
**LaGNA** (Gao, Barzel & Yan, *Nature Communications* 15, 6029, 2024) to a business graph.

---

## Results

### Node classification (test split, stratified 60/20/20, seed 0)

| Model | Accuracy | Macro-F1 | Notes |
|---|---|---|---|
| MLP (features only, no graph) | 0.8117 | 0.7411 | 767-dim bag-of-words |
| GCN | 0.8995 | 0.8849 | PyG `GCNConv` x2 |
| GraphSAGE | 0.9009 | 0.8876 | PyG `SAGEConv` x2 |
| **Edge-message MPNN (ours)** | **0.9017** | **0.8934** | symmetric norm + residual |

Gap between Accuracy and Macro-F1 (a proxy for how well rare classes are handled):
MLP **7.06 pts** -> GCN 1.46 -> GraphSAGE 1.33 -> **ours 0.83**.
The graph mostly helps the long tail: Macro-F1 gains 15.2 pts while Accuracy gains 9.0 pts.

### Link prediction (test split, 85/5/10 over undirected edges)

| Method | Random-negative AUC | 2-hop hard-negative AUC |
|---|---|---|
| Common neighbour (no training) | **0.9617** | **0.7196** |
| MLP (features only) | 0.7557 | 0.6678 |
| MPNN + dot-product scorer | **0.9213** | 0.7190 |
| MPNN + edge-message scorer | 0.9106 | **0.7325** |

**On split sensitivity.** The two MPNN scorers are within noise of each other on this task.
An earlier run on a different (unseeded) split gave 0.9385 for the edge-message scorer and
0.9100 for the dot product, i.e. the ordering flipped. So "edge-message scorer beats dot
product" is *not* established by these experiments. What *is* established is the gap to the
no-graph MLP: it held on both splits (0.9385 vs 0.7834, and 0.9213 vs 0.7557).

**Finding:** on this graph the existence of an edge is almost determined by "do the two
products share a neighbour"; a zero-training heuristic reaches AUC 0.9617 under randomly
sampled negatives. Under 2-hop hard negatives (u -> neighbour w -> neighbour v, not an edge)
every method drops to <= 0.73. The evaluation protocol matters more than the model choice here.

---

## Data

`torch_geometric.datasets.Amazon(name="Computers")` (auto-downloaded by PyG, ~30 MB).

| | |
|---|---|
| Nodes | 13,752 products |
| Undirected edges | 245,861 co-purchase relations |
| Features | 767 (bag-of-words of the product description) |
| Classes | 10 |
| Class sizes | 436 / 2142 / 1414 / 542 / 5158 / 308 / 487 / 818 / 2156 / 291 |

---

## Method

```
x in R^767
  Linear(767 -> 64) + ReLU
h in R^64
  repeat 2 layers:
      m_ij  = MLP_msg([h_i, h_j])          # edge message, 2*64 -> 64 -> ReLU -> 64
      a_ij  = 1 / sqrt(d_i * d_j)          # symmetric normalisation
      agg_i = sum_{j->i} a_ij * m_ji       # index_add_
      h_i   = h_i + ReLU(W_nod [h_i, agg_i])   # residual update
  Linear(64 -> num_classes)
```

~91k parameters. Difference from GCN: the edge is processed by an MLP
(`m_ij = g([h_i, h_j])`) instead of a weighted sum of neighbour features, so the model can
represent *what kind of relation* an edge is — the same `ĝ` used in LaGNA.

Three implementation details matter a lot (they took Macro-F1 from 0.641 to 0.894):

1. **Symmetric normalisation** `1/sqrt(d_i d_j)` instead of `1/d_i`.
2. **Residual** node update instead of a 2-layer MLP per step.
3. **Cosine LR schedule + dropout 0.3** instead of a fixed 5e-3.

---

## Run

```bash
pip install -r requirements.txt

# node classification (MLP / GCN / GraphSAGE / MPNN)
python src/train_nc.py --data-root data

# link prediction (common neighbour / MLP / MPNN dot / MPNN edge-message)
python src/train_lp.py --data-root data
```

Useful flags: `--epochs 300`, `--hidden 64`, `--seed 0`, `--data-root <path>`.

Expected runtime on a 14-core laptop CPU (no GPU): node classification ~4 min,
link prediction ~8 min.

### Note on PyG + Python >= 3.14

`torch_geometric` 2.8.x calls `typing._eval_type` with 3 arguments, which breaks on
Python 3.14+. If you hit `TypeError` while building a `MessagePassing` layer, patch the
call signature or use Python 3.12/3.13. The MPNN in this repo does not use
`MessagePassing`, so it is unaffected.

---

## Logs

`logs/` holds the raw stdout of the full CPU run behind the numbers above (2026-12-10):

| File | What it contains |
|---|---|
| `logs/node_classification.log` | MLP / GCN / GraphSAGE / edge-message MPNN, 200-300 epochs each, interleaved with a validation print every 20 epochs |
| `logs/link_prediction.log` | common neighbour, MLP, MPNN + dot scorer, MPNN + edge-message scorer, under both negative distributions |

Each file starts with the exact command, date, library versions, split sizes and negative
sampling rules, so any quoted number can be traced back to one line of the log.

---

## Files

```
src/data.py       dataset loading, feature normalisation, stratified / edge splits
src/models.py     MLP, GCN, GraphSAGE, edge-message MPNN
src/train_nc.py   node classification experiment
src/train_lp.py   link prediction experiment + negative sampling
logs/*.log        raw stdout of the full run quoted in the tables above
scripts/make_figure.py   regenerates assets/results.png from the numbers above
assets/results.png       the figure at the top of this README
```

---

## Limitations

- 13.7k nodes / 91k parameters / single CPU machine; real ads systems are 1e8+ samples with
  embedding tables, neighbour sampling and distributed training.
- Static co-purchase snapshot: no user-behaviour sequences, no real-time features.
- Negative samples are synthetic; production negatives come from exposure logs.
- No serving, no A/B test.
