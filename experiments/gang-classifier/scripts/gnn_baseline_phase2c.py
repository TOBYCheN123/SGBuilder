"""
GNN Baseline on Phase 2c fixed test set (163 samples).

Runs on .95 machine with PyTorch Geometric.
Uses the same test set as LLM evaluation for fair comparison.

Usage:
  conda activate llm
  python gnn_baseline_phase2c.py

Output: phase3_output/gnn_baseline_phase2c.json
"""
import json, os, sys, time, argparse, numpy as np
import torch, torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, EdgeConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from collections import Counter

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

BASE = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier'
NFS_BASE = '/path/to/sgbuilder-data'
OUTPUT_DIR = os.path.join(BASE, 'phase3_output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_SHORT = ['Spoofing','FakeToken','MEVBot','Ponzi','Giveaway',
               'Launder','Phishing','RugPull','Sanction','Spam','Drainer']

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE}')

BATCH_SIZE = 1024
EPOCHS = 80
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN = 128


# ===== Models =====
class GNNPlain(nn.Module):
    def __init__(self, node_in, num_classes, model_type='gcn'):
        super().__init__()
        self.mtype = model_type
        if model_type == 'gcn':
            self.c1 = GCNConv(node_in, HIDDEN)
            self.c2 = GCNConv(HIDDEN, HIDDEN)
        elif model_type == 'gat':
            self.c1 = GATConv(node_in, HIDDEN // 4, heads=4)
            self.c2 = GATConv(HIDDEN, HIDDEN // 4, heads=4)
        elif model_type == 'sage':
            self.c1 = SAGEConv(node_in, HIDDEN)
            self.c2 = SAGEConv(HIDDEN, HIDDEN)
        elif model_type == 'edgeconv':
            self.c1 = EdgeConv(nn.Sequential(nn.Linear(2*node_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)), aggr='mean')
            self.c2 = EdgeConv(nn.Sequential(nn.Linear(2*HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)), aggr='mean')
        self.cls = nn.Linear(HIDDEN, num_classes)

    def forward(self, x, ei, ea, gx, batch):
        if self.mtype == 'edgeconv':
            x = self.c2(self.c1(x, ei).relu(), ei).relu()
        else:
            x = self.c2(self.c1(x, ei).relu(), ei).relu()
        return self.cls(global_mean_pool(x, batch))


class GNNWithGraphX(nn.Module):
    def __init__(self, node_in, edge_in, graph_x_dim, num_classes, model_type='gcn'):
        super().__init__()
        self.mtype = model_type
        if model_type == 'gcn':
            self.c1 = GCNConv(node_in, HIDDEN)
            self.c2 = GCNConv(HIDDEN, HIDDEN)
        elif model_type == 'gat':
            self.c1 = GATConv(node_in, HIDDEN // 4, heads=4)
            self.c2 = GATConv(HIDDEN, HIDDEN // 4, heads=4)
        elif model_type == 'sage':
            self.c1 = SAGEConv(node_in, HIDDEN)
            self.c2 = SAGEConv(HIDDEN, HIDDEN)
        elif model_type == 'edgeconv':
            self.c1 = EdgeConv(nn.Sequential(nn.Linear(2*node_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)), aggr='mean')
            self.c2 = EdgeConv(nn.Sequential(nn.Linear(2*HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)), aggr='mean')
        self.gmlp = nn.Sequential(nn.Linear(graph_x_dim, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.ReLU(), nn.Dropout(0.3), nn.Linear(HIDDEN, HIDDEN), nn.ReLU())
        self.cls = nn.Sequential(nn.Linear(HIDDEN*2, HIDDEN), nn.ReLU(), nn.Dropout(0.3), nn.Linear(HIDDEN, num_classes))

    def forward(self, x, ei, ea, gx, batch):
        if self.mtype == 'edgeconv':
            x = self.c2(self.c1(x, ei).relu(), ei).relu()
        else:
            x = self.c2(self.c1(x, ei).relu(), ei).relu()
        gemb = global_mean_pool(x, batch)
        gx_emb = self.gmlp(gx.squeeze(1))
        return self.cls(torch.cat([gemb, gx_emb], dim=1))


# ===== Train / Eval =====
def train_epoch(model, loader, opt, crit):
    model.train()
    tl, tc = 0, 0
    for b in loader:
        b = b.to(DEVICE)
        opt.zero_grad()
        out = model(b.x, b.edge_index, b.edge_attr, b.graph_x, b.batch)
        loss = crit(out, b.y)
        loss.backward()
        opt.step()
        tl += loss.item() * b.num_graphs
        tc += b.num_graphs
    return tl / tc

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ap, al = [], []
    for b in loader:
        b = b.to(DEVICE)
        out = model(b.x, b.edge_index, b.edge_attr, b.graph_x, b.batch)
        ap.extend(out.argmax(dim=1).cpu().tolist())
        al.extend(b.y.cpu().tolist())
    return np.array(ap), np.array(al)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='v2', choices=['v1', 'v2'])
    parser.add_argument('--dataset-path', type=str, default=os.path.join(BASE, 'pyg_subgraphs_dataset.pt'))
    parser.add_argument('--test-indices', type=str,
                        default=os.path.join(BASE, 'phase3_output', 'gnn_test_indices.json'))
    args = parser.parse_args()
    mode = args.mode

    print('=' * 60)
    print(f'GNN Baseline on Phase 2c Fixed Test Set (mode={mode})')
    print('=' * 60)

    # 1. Load dataset
    print('\n[1] Loading dataset...')
    data_list = torch.load(args.dataset_path, weights_only=False)
    print(f'  Total graphs: {len(data_list)}')
    print(f'  Dataset path: {args.dataset_path}')

    node_dim = data_list[0].x.shape[1]
    edge_dim = data_list[0].edge_attr.shape[1]
    graph_x_dim = data_list[0].graph_x.shape[1]
    print(f'  Node: {node_dim}, Edge: {edge_dim}, graph_x: {graph_x_dim}')

    # 2. Load fixed test indices
    print('\n[2] Loading test set mapping...')
    if os.path.exists(args.test_indices):
        mapping = json.load(open(args.test_indices))
        test_indices = mapping['test_pyg_indices']
        test_fnames = mapping['test_filenames']
        print(f'  Fixed test set: {len(test_indices)} samples')
    else:
        print(f'  WARNING: {args.test_indices} not found, using random 80/20 split')
        labels = [d.y.item() for d in data_list]
        from sklearn.model_selection import train_test_split
        train_idx, test_indices = train_test_split(range(len(data_list)), test_size=0.2, random_state=SEED, stratify=labels)
        test_indices = test_indices.tolist()
        test_fnames = []

    test_set = set(test_indices)
    train_indices = [i for i in range(len(data_list)) if i not in test_set]

    train_data = [data_list[i] for i in train_indices]
    test_data = [data_list[i] for i in test_indices]

    print(f'  Train: {len(train_data)}, Test: {len(test_data)}')

    y_train = [d.y.item() for d in train_data]
    y_test = [d.y.item() for d in test_data]
    print(f'  Test distribution: {dict(sorted(Counter(y_test).items()))}')

    num_classes = len(set(y_train + y_test))

    # 3. Class weights
    class_weights = None
    if mode == 'v2':
        counts = Counter(y_train)
        class_weights = torch.tensor([
            len(train_data) / (num_classes * counts.get(c, 1))
            for c in range(num_classes)
        ], dtype=torch.float).to(DEVICE)
        print(f'  Class weights: {class_weights.tolist()[:6]}...')

    # 4. Train all models
    results = {}
    model_types = ['gcn', 'gat', 'sage']

    for mtype in model_types:
        model_name = mtype.upper()
        print(f'\n--- {model_name} ---')

        bs = 256 if mtype == 'edgeconv' else BATCH_SIZE
        tr_loader = DataLoader(train_data, batch_size=bs, shuffle=True)
        te_loader = DataLoader(test_data, batch_size=bs, shuffle=False)

        if mode == 'v1':
            model = GNNPlain(node_dim, num_classes, model_type=mtype).to(DEVICE)
        else:
            model = GNNWithGraphX(node_dim, edge_dim, graph_x_dim, num_classes, model_type=mtype).to(DEVICE)

        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        crit = nn.CrossEntropyLoss(weight=class_weights)

        best_f1, best_state = 0, None
        for epoch in range(1, EPOCHS + 1):
            loss = train_epoch(model, tr_loader, opt, crit)
            yp, yt = evaluate(model, te_loader)
            mf1 = f1_score(yt, yp, average='macro')
            if mf1 > best_f1:
                best_f1 = mf1
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            if epoch % 20 == 0 or epoch == 1:
                acc = accuracy_score(yt, yp)
                print(f'  E{epoch:2d} L={loss:.4f} Acc={acc:.4f} MF1={mf1:.4f}')

        # Best model eval
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        yp_best, yt_best = evaluate(model, te_loader)
        acc_best = accuracy_score(yt_best, yp_best)
        mf1_best = f1_score(yt_best, yp_best, average='macro')
        results[model_name] = {'accuracy': float(acc_best), 'macro_f1': float(mf1_best)}

        # Per-class F1
        per_class = {}
        for c in range(11):
            mask = yt_best == c
            if mask.sum() > 0:
                per_c = f1_score(yt_best == c, yp_best == c)
                per_class[str(c)] = float(per_c)
        results[model_name + '_per_class'] = per_class
        print(f'  >>> {model_name} best: Acc={acc_best:.4f} MF1={mf1_best:.4f}')

    # 5. Summary
    print('\n' + '=' * 60)
    print('Summary vs LLM Text-Only:')
    print(f'{"Model":<20s} {"Acc":<10s} {"Macro F1":<10s}')
    print('-' * 40)
    print(f'{"LLM Text-Only":<20s} {"89.8%":<10s} {"-":<10s}')
    for name, r in results.items():
        if 'per_class' not in name:
            print(f'{name:<20s} {r["accuracy"]*100:<9.1f}% {r["macro_f1"]:.4f}')

    # 6. Save
    out = {
        'experiment': f'gnn_baseline_phase2c_{mode}',
        'dataset': args.dataset_path.split('/')[-1],
        'dataset_size': len(data_list),
        'train_samples': len(train_data),
        'test_samples': len(test_data),
        'test_source': args.test_indices.split('/')[-1],
        'llm_text_only': {'accuracy': 0.898, 'source': 'phase2c_validation'},
        'results': {k: v for k, v in results.items() if 'per_class' not in k},
        'per_class': {k: v for k, v in results.items() if 'per_class' in k},
    }
    out_path = os.path.join(OUTPUT_DIR, f'gnn_baseline_phase2c_{mode}.json')
    json.dump(out, open(out_path, 'w'), indent=2, ensure_ascii=False)
    print(f'\nSaved: {out_path}')
    print('Done!')


if __name__ == '__main__':
    main()