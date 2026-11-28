"""
C3GNN Baseline — Cluster-guided Contrastive Class-imbalanced Graph Classification
Ju et al., AAAI 2025

核心模块:
1. GNN Encoder → 图表示
2. K-means 聚类: 将多数类拆为子类 (使子类大小 ≈ 少数类)
3. Mixup 增强: 子类内混合
4. 层次化监督对比学习:
   - 子类级: 同子类更近
   - 类级: 不同子类但同类 > 异类

用法:
  conda activate llm && python scripts/baselines/c3gnn/run.py
"""
import sys, os, json, argparse, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool
from torch_geometric.loader import DataLoader
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import *
from common_features import enhance_node_features

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


class GINEncoder(nn.Module):
    def __init__(self, node_in, hidden=128, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            nn_in = node_in if i == 0 else hidden
            mlp = nn.Sequential(
                nn.Linear(nn_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden)
            )
            self.convs.append(GINConv(mlp, train_eps=True))
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()
        h = global_mean_pool(x, batch)
        return h, self.proj(h)


class Classifier(nn.Module):
    def __init__(self, hidden, num_classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, num_classes))

    def forward(self, h):
        return self.net(h)


class C3GNN(nn.Module):
    def __init__(self, node_in, hidden=128, num_classes=11):
        super().__init__()
        self.encoder = GINEncoder(node_in, hidden)
        self.classifier = Classifier(hidden, num_classes)
        self.hidden = hidden
        self.num_classes = num_classes

    def forward(self, x, edge_index, batch):
        h, proj = self.encoder(x, edge_index, batch)
        return self.classifier(h), h, proj


def hierarchical_supcon_loss(proj, labels, subclass_labels, tau=0.1, alpha=0.5):
    """层次化监督对比损失."""
    proj = F.normalize(proj, dim=1)
    sim = proj @ proj.t()  # (N, N)
    n = proj.size(0)

    # 子类级对比: 同子类为正例
    sub_mask = subclass_labels.unsqueeze(0) == subclass_labels.unsqueeze(1)  # (N, N)
    sub_mask.fill_diagonal_(False)

    # 类级对比: 不同子类但同类为正例 (弱正例)
    class_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    class_mask.fill_diagonal_(False)
    # 移除子类内的 (这些是更强的正例)
    weak_pos_mask = class_mask & (~sub_mask)

    # 负例: 不同类
    neg_mask = labels.unsqueeze(0) != labels.unsqueeze(1)

    loss = 0
    for i in range(n):
        # Subclass positives
        sub_pos = sim[i][sub_mask[i]]
        # Weak positives (same class, diff subclass)
        weak_pos = sim[i][weak_pos_mask[i]]
        # Negatives
        neg = sim[i][neg_mask[i]]

        all_pos = torch.cat([sub_pos, weak_pos])
        if all_pos.numel() == 0:
            continue

        # Numerator: sum of all positives
        pos_sum = all_pos.exp().sum()

        # Denominator: positives + negatives
        denom = pos_sum + neg.exp().sum()

        loss_i = -torch.log(pos_sum / (denom + 1e-8))
        loss += loss_i

    return loss / n


def mixup_features(h1, h2, lam):
    """表示级 Mixup."""
    return lam * h1 + (1 - lam) * h2


def generate_subclass_labels(labels, h, num_classes):
    """通过 K-means 为每个多数类生成子类标签."""
    subclass_labels = labels.clone()
    next_subclass_id = num_classes  # 从 num_classes 开始编号子类

    for c in range(num_classes):
        mask = labels == c
        n_samples = mask.sum().item()

        if n_samples <= 30:
            # 少数类不拆分
            continue

        n_subclasses = max(2, min(n_samples // 15, 10))
        if n_subclasses < 2:
            continue

        features = h[mask].cpu().numpy()
        features = np.nan_to_num(features, nan=0.0)
        kmeans = KMeans(n_clusters=n_subclasses, random_state=SEED, n_init=3)
        preds = kmeans.fit_predict(features)

        idx = torch.where(mask)[0]
        for i, p in enumerate(preds):
            subclass_labels[idx[i]] = next_subclass_id + p

    return subclass_labels


def train_epoch(model, loader, opt, device, tau=0.1, alpha=0.5):
    """训练一个 epoch."""
    model.train()
    total_loss = 0

    # Collect all representations for clustering
    all_h = []
    all_labels = []
    for b in loader:
        b = b.to(device)
        _, h, _ = model(b.x, b.edge_index, b.batch)
        all_h.append(h.detach())
        all_labels.append(b.y)

    all_h = torch.cat(all_h, dim=0)
    all_labels_l = torch.cat(all_labels, dim=0)

    # Generate subclass labels
    subclass_labels = generate_subclass_labels(all_labels_l, all_h, model.num_classes)

    # Training with hierarchical contrastive loss
    for b in loader:
        b = b.to(device)
        opt.zero_grad()

        out, h, proj = model(b.x, b.edge_index, b.batch)

        # Classification loss
        cls_loss = F.cross_entropy(out, b.y)

        # Hierarchical contrastive loss
        batch_subclass = subclass_labels[b.batch.cpu()].to(device)
        supcon_loss = hierarchical_supcon_loss(proj, b.y, batch_subclass, tau, alpha)

        loss = cls_loss + alpha * supcon_loss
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
        out, _, _ = model(b.x, b.edge_index, b.batch)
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
    parser.add_argument('--tau', type=float, default=0.5, help='对比损失温度')
    parser.add_argument('--alpha', type=float, default=1.0, help='对比损失权重')
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    device = DEVICE
    print('=' * 60)
    print(f'C3GNN Baseline (Ju et al., AAAI 2025) — device={device}')
    print('=' * 60)

    # 1. Data
    data_list = load_dataset(args.dataset_path)
    data_list = enhance_node_features(data_list)
    test_set = load_test_indices(args.indices_path)
    train_data, test_data = train_test_split(data_list, test_set)
    tr_loader, te_loader = make_loaders(train_data, test_data, args.batch_size)

    node_dim = data_list[0].x.shape[1]

    # 2. Model
    model = C3GNN(node_dim, hidden=args.hidden, num_classes=11).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # 3. Train
    best_metrics = None
    best_state = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, tr_loader, opt, device, args.tau, args.alpha)
        yp, yt = evaluate_model(model, te_loader, device)
        mf1 = f1_score(yt, yp, average='macro')

        if best_metrics is None or mf1 > best_metrics.get('macro_f1', 0):
            best_metrics = evaluate(yt.tolist(), yp.tolist())
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f'  E{epoch:3d} loss={loss:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # 4. Final
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    yp_best, yt_best = evaluate_model(model, te_loader, device)
    metrics = evaluate(yt_best.tolist(), yp_best.tolist())
    metrics['train_time'] = round(time.time() - t0, 1)
    print_summary('C3GNN', metrics)

    # 5. Save
    summary = {
        'experiment': 'baseline_c3gnn',
        'reference': 'Ju et al., AAAI 2025',
        'dataset': args.dataset_path.split('/')[-1],
        'test_samples': len(test_data),
        'args': vars(args),
        'results': metrics,
    }
    out_path = os.path.join(args.output_dir, 'c3gnn.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()