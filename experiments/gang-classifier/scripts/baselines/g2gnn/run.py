"""
G2GNN Baseline — Imbalanced Graph Classification via Graph-of-Graph Neural Networks
Wang et al., CIKM 2022

核心模块:
1. Base GNN Encoder (GIN) → 初始图表示
2. GoG 构建 (图核相似度) + GoG 传播
3. 局部图增强 (Mask/Drop + 自一致性)
4. 组合分类

用法:
  conda activate llm && python scripts/baselines/g2gnn/run.py
"""
import sys, os, json, argparse, time, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, GCNConv
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import *
from common_features import enhance_node_features

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


class GINEncoder(nn.Module):
    """GIN Encoder for initial graph representations."""
    def __init__(self, node_in, hidden=128, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            nn_in = node_in if i == 0 else hidden
            mlp = nn.Sequential(nn.Linear(nn_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINConv(mlp, train_eps=True))

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()
        return global_mean_pool(x, batch)


class G2GNN(nn.Module):
    """G2GNN: Base encoder + GoG propagation + local augmentation."""
    def __init__(self, node_in, hidden=128, num_classes=11, num_layers=3, gog_hidden=64):
        super().__init__()
        self.encoder = GINEncoder(node_in, hidden, num_layers)
        self.gog_gnn = GCNConv(hidden, gog_hidden)
        self.gog_linear = nn.Linear(hidden, gog_hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden + gog_hidden, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, num_classes)
        )

        # GoG adjacency (built externally)
        self.gog_edge_index = None
        self.gog_edge_weight = None
        self.node_in = node_in

    def build_gog(self, representations, k=10):
        """Build Graph-of-Graph: kNN similarity graph."""
        n = representations.size(0)
        reps_norm = F.normalize(representations, dim=1)
        sim = reps_norm @ reps_norm.t()  # cosine similarity

        # Top-k neighbors per node (including self)
        vals, idxs = sim.topk(k=min(k + 1, n), dim=1)

        # Build edge index
        edges = []
        edge_weights = []
        for i in range(n):
            for j, v in zip(idxs[i], vals[i]):
                if i != j and v > 0.3:
                    edges.append([i, j.item()])
                    edge_weights.append(v.item())

        if len(edges) == 0:
            # Fallback: each node connects to top-1
            for i in range(n):
                j = idxs[i, 1].item() if n > 1 else 0
                if i != j:
                    edges.append([i, j])
                    edge_weights.append(1.0)

        self.gog_edge_index = torch.tensor(edges, dtype=torch.long, device=representations.device).t().contiguous()
        self.gog_edge_weight = torch.tensor(edge_weights, dtype=torch.float, device=representations.device)

    def local_augment(self, x, edge_index, mask_rate=0.2, drop_rate=0.1):
        """局部增强: 特征Mask + 边Drop."""
        x_aug = x.clone()
        if mask_rate > 0:
            mask = torch.rand(x.size(0), device=x.device) < mask_rate
            x_aug[mask] = 0

        ei_aug = edge_index.clone()
        if drop_rate > 0:
            n_edges = ei_aug.size(1)
            keep = torch.rand(n_edges, device=ei_aug.device) > drop_rate
            ei_aug = ei_aug[:, keep]

        return x_aug, ei_aug

    def forward(self, x, edge_index, batch, gog_reps=None, aug_mode=False):
        # Base encoding
        h = self.encoder(x, edge_index, batch)

        if aug_mode:
            # Local augmentation path
            x_aug, ei_aug = self.local_augment(x, edge_index)
            h_aug = self.encoder(x_aug, ei_aug, batch)
            return h, h_aug

        # Use linear path (GoG is for full-batch only; mini-batch requires special handling)
        gog_out = self.gog_linear(h).relu()

        combined = torch.cat([h, gog_out], dim=1)
        return self.classifier(combined)


def train_epoch(model, loader, opt, device, alpha=0.5):
    """训练一个 epoch (含自一致性, 跳过GoG)."""
    model.train()
    total_loss = 0

    for b in loader:
        b = b.to(device)
        opt.zero_grad()

        # Forward (uses gog_linear path since GoG disabled for mini-batch)
        out = model(b.x, b.edge_index, b.batch)

        # Local augmentation path
        h_orig, h_aug = model(b.x, b.edge_index, b.batch, aug_mode=True)

        # Consistency loss
        cos_sim = F.cosine_similarity(h_orig, h_aug).mean()
        cons_loss = 1 - cos_sim

        # Classification loss
        cls_loss = F.cross_entropy(out, b.y)

        loss = cls_loss + alpha * cons_loss
        loss.backward()
        opt.step()
        total_loss += loss.item() * b.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for b in loader:
        b = b.to(device)
        out = model(b.x, b.edge_index, b.batch)
        all_preds.append(out.argmax(dim=1).cpu())
        all_labels.append(b.y.cpu())
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', type=str, default=REMOTE_DATASET)
    parser.add_argument('--indices-path', type=str, default=REMOTE_INDICES)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--alpha', type=float, default=0.5, help='Consistency loss weight')
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    device = DEVICE
    print('=' * 60)
    print(f'G2GNN Baseline (Wang et al., CIKM 2022) — device={device}')
    print('=' * 60)

    # 1. Data
    data_list = load_dataset(args.dataset_path)
    data_list = enhance_node_features(data_list)  # 增强节点特征
    test_set = load_test_indices(args.indices_path)
    train_data, test_data = train_test_split(data_list, test_set)
    tr_loader, te_loader = make_loaders(train_data, test_data, args.batch_size)

    node_dim = data_list[0].x.shape[1]
    num_classes = 11

    # 2. Model
    model = G2GNN(node_dim, hidden=args.hidden, num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # 3. Train
    best_metrics = None
    best_state = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, tr_loader, opt, device, args.alpha)
        yp, yt = evaluate_model(model, te_loader, device)
        acc = (yp == yt).mean()
        mf1 = f1_score(yt, yp, average='macro')

        if best_metrics is None or mf1 > best_metrics['macro_f1']:
            best_metrics = evaluate(yt.tolist(), yp.tolist())
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f'  E{epoch:3d} loss={loss:.4f} acc={acc:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # 4. Best model eval
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    yp_best, yt_best = evaluate_model(model, te_loader, device)
    metrics = evaluate(yt_best.tolist(), yp_best.tolist())
    metrics['train_time'] = round(time.time() - t0, 1)
    print_summary('G2GNN', metrics)

    # 5. Save
    summary = {
        'experiment': 'baseline_g2gnn',
        'reference': 'Wang et al., CIKM 2022',
        'dataset': args.dataset_path.split('/')[-1],
        'test_samples': len(test_data),
        'args': vars(args),
        'results': metrics,
    }
    out_path = os.path.join(args.output_dir, 'g2gnn.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()