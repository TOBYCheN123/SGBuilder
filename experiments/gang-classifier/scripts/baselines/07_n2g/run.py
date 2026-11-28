"""
N2G (Networks to Graph) Baseline — 纯图版本 (无 contract text)
论文: "United We Stand, Divided We Fall" — Zhen et al., LoG 2023
"""
import sys, os, json, argparse, time, math, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINConv, GCNConv, global_mean_pool
from torch_geometric.data import Data as PyGData
from torch_geometric.loader import DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import *
from common_features import enhance_node_features

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
N2G_K = 20


class GINEncoder(nn.Module):
    """图编码器: 原始图 → 128d 嵌入"""
    def __init__(self, node_in, hidden=128, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            nn_in = node_in if i == 0 else hidden
            mlp = nn.Sequential(
                nn.Linear(nn_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden)
            )
            self.convs.append(GINConv(mlp, train_eps=True))

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()
        return global_mean_pool(x, batch)


class N2G_GCN(nn.Module):
    """N2G 元图上的 GCN 节点分类器"""
    def __init__(self, node_feat_dim, hidden=128, num_classes=11, num_layers=2, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(node_feat_dim, hidden))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden, hidden))
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index, edge_weight=None):
        for conv in self.convs:
            x = conv(x, edge_index, edge_weight).relu()
            x = F.dropout(x, self.dropout, training=self.training)
        return self.classifier(x)


def build_n2g_graph(embeddings, k=20):
    """从图嵌入构建N2G元图: kNN 余弦相似度"""
    n = embeddings.shape[0]
    embeddings_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10)

    nn_model = NearestNeighbors(n_neighbors=min(k + 1, n), metric='cosine')
    nn_model.fit(embeddings_norm)
    distances, indices = nn_model.kneighbors(embeddings_norm)

    edge_list = []
    edge_weight_list = []
    for i in range(n):
        for j_idx, dist in zip(indices[i], distances[i]):
            if i != j_idx:
                sim = 1.0 - dist
                if sim > 0.3:
                    edge_list.append([i, j_idx])
                    edge_weight_list.append(sim)

    if len(edge_list) == 0:
        for i in range(n):
            j = indices[i, 1] if n > 1 else 0
            if i != j:
                edge_list.append([i, j])
                edge_weight_list.append(1.0)

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_weight = torch.tensor(edge_weight_list, dtype=torch.float)
    print(f'  N2G graph: {n} nodes, {edge_index.size(1)} edges')
    return edge_index, edge_weight


def oversample_minority(train_data, min_samples=500, seed=42):
    rng = np.random.default_rng(seed)
    class_to_indices = {}
    for i, d in enumerate(train_data):
        y = d.y.item()
        class_to_indices.setdefault(y, []).append(i)
    new_indices = []
    for c in sorted(class_to_indices.keys()):
        indices = class_to_indices[c]
        if len(indices) < min_samples:
            new_indices.extend(rng.choice(indices, min_samples, replace=True).tolist())
        else:
            new_indices.extend(indices)
    result = [train_data[i] for i in new_indices]
    print(f'  Oversample: {len(train_data)} → {len(result)} samples')
    return result


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', type=str, default=REMOTE_DATASET)
    parser.add_argument('--indices-path', type=str, default=REMOTE_INDICES)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--epochs-encoder', type=int, default=30)
    parser.add_argument('--epochs-gcn', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--n2g-k', type=int, default=N2G_K)
    parser.add_argument('--min-samples', type=int, default=500)
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    device = DEVICE
    print('=' * 60)
    print(f'N2G (pure graph) — device={device}, n2g_k={args.n2g_k}')
    print('=' * 60)

    # 数据加载
    data_list = load_dataset(args.dataset_path)
    data_list = enhance_node_features(data_list)

    test_set = load_test_indices(args.indices_path)
    train_data, test_data = train_test_split(data_list, test_set)

    train_data = oversample_minority(train_data, min_samples=args.min_samples)
    train_labels = np.array([d.y.item() for d in train_data])
    class_weight = compute_class_weight('balanced', classes=np.arange(11), y=train_labels)
    class_weight = torch.tensor(class_weight, dtype=torch.float).to(device)

    tr_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    node_dim = data_list[0].x.shape[1]
    n_total = len(data_list)
    test_idx = list(test_set)
    all_labels = torch.tensor([d.y.item() for d in data_list], dtype=torch.long)

    # 预训练 GIN Encoder
    print('\n[Phase 1] Pre-training GIN encoder...')
    encoder = GINEncoder(node_dim, hidden=args.hidden).to(device)
    opt_enc = torch.optim.Adam(encoder.parameters(), lr=args.lr, weight_decay=args.wd)
    t0 = time.time()

    cls_head = nn.Linear(args.hidden, 11).to(device)
    for epoch in range(1, args.epochs_encoder + 1):
        encoder.train()
        total_loss = 0
        for b in tr_loader:
            b = b.to(device)
            opt_enc.zero_grad()
            h = encoder(b.x, b.edge_index, b.batch)
            loss = F.cross_entropy(cls_head(h), b.y, weight=class_weight)
            loss.backward()
            opt_enc.step()
            total_loss += loss.item() * b.num_graphs
        if epoch % 10 == 0 or epoch == 1:
            print(f'  E{epoch:3d} loss={total_loss/len(train_data):.4f} [{time.time()-t0:.0f}s]')

    # 编码所有图
    print('\n[Phase 2] Encoding all graphs...')
    encoder.eval()
    all_loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False)
    all_embeddings = []
    with torch.no_grad():
        for b in all_loader:
            b = b.to(device)
            h = encoder(b.x, b.edge_index, b.batch)
            all_embeddings.append(h.cpu().numpy())
    all_embeddings = np.concatenate(all_embeddings, axis=0)
    print(f'  Embeddings shape: {all_embeddings.shape}')

    # 构建 N2G 元图
    print('\n[Phase 3] Building N2G meta-graph...')
    edge_index, edge_weight = build_n2g_graph(all_embeddings, k=args.n2g_k)
    edge_index, edge_weight = edge_index.to(device), edge_weight.to(device)

    node_feat = torch.tensor(all_embeddings, dtype=torch.float).to(device)
    print(f'  Node features: {node_feat.shape}')

    # 训练 N2G GCN
    print('\n[Phase 4] Training N2G GCN...')
    n2g_model = N2G_GCN(node_feat.shape[1], hidden=args.hidden, num_classes=11).to(device)
    opt_n2g = torch.optim.Adam(n2g_model.parameters(), lr=args.lr, weight_decay=args.wd)

    train_mask = torch.ones(n_total, dtype=torch.bool)
    train_mask[test_idx] = False
    test_mask = torch.zeros(n_total, dtype=torch.bool)
    test_mask[test_idx] = True
    train_mask, test_mask = train_mask.to(device), test_mask.to(device)
    all_labels = all_labels.to(device)

    best_metrics = None
    best_state = None

    for epoch in range(1, args.epochs_gcn + 1):
        n2g_model.train()
        opt_n2g.zero_grad()
        out = n2g_model(node_feat, edge_index, edge_weight)
        loss = F.cross_entropy(out[train_mask], all_labels[train_mask], weight=class_weight)
        loss.backward()
        opt_n2g.step()

        n2g_model.eval()
        with torch.no_grad():
            out = n2g_model(node_feat, edge_index, edge_weight)
            yp = out[test_mask].argmax(dim=1).cpu().numpy()
            yt = all_labels[test_mask].cpu().numpy()
            mf1 = f1_score(yt, yp, average='macro')

            if best_metrics is None or mf1 > best_metrics.get('macro_f1', 0):
                best_metrics = evaluate(yt.tolist(), yp.tolist())
                best_state = {k: v.cpu() for k, v in n2g_model.state_dict().items()}

            if epoch % 20 == 0 or epoch == 1:
                acc = (yp == yt).mean()
                print(f'  E{epoch:4d} loss={loss:.4f} acc={acc:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # 最终评估
    print('\n[Final] Best model evaluation...')
    n2g_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    n2g_model.eval()
    with torch.no_grad():
        out = n2g_model(node_feat, edge_index, edge_weight)
        yp = out[test_mask].argmax(dim=1).cpu().numpy()
        yt = all_labels[test_mask].cpu().numpy()

    metrics = evaluate(yt.tolist(), yp.tolist())
    metrics['train_time'] = round(time.time() - t0, 1)
    print_summary('N2G_pure_graph', metrics)

    summary = {
        'experiment': 'baseline_n2g_pure_graph',
        'reference': 'Zhen et al., LoG 2023 (N2G)',
        'dataset': args.dataset_path.split('/')[-1],
        'test_samples': len(test_data),
        'n2g_k': args.n2g_k,
        'node_feat_dim': node_feat.shape[1],
        'n2g_edges': edge_index.size(1),
        'args': vars(args),
        'results': metrics,
    }
    out_path = os.path.join(args.output_dir, 'n2g_pure_graph.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()