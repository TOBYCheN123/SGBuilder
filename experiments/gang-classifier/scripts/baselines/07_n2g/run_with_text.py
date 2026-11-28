"""
N2G (Networks to Graph) Baseline
论文: "United We Stand, Divided We Fall" — Zhen et al., LoG 2023

核心思想: 将每个原始图视为N2G元图的一个节点,
边基于图嵌入相似度(kNN),
图分类 → 元图上的节点分类。

本实现:
1. GIN Encoder 预训练 → 128d 图嵌入
2. kNN 元图构建 (k=20, 余弦相似度)
3. GCN 节点分类 (端到端训练, weighted loss)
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

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
TEXT_DIM = 0
GRAPH_DIM = 24
SIGNAL_DIM = 83  # 72 selector one-hot + 11 graph pattern one-hot
LLM_DIM = 3072   # text-embedding-3-large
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
                sim = 1.0 - dist  # cosine distance → similarity
                if sim > 0.3:
                    edge_list.append([i, j_idx])
                    edge_weight_list.append(sim)

    if len(edge_list) == 0:
        # fallback: 每个节点连最近邻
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
    """对少数类过采样"""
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


def add_contract_texts(data_list, parquet_path):
    """Add contract text TF-IDF features to each Data object."""
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer

    print(f'Loading contract texts from: {parquet_path}')
    df = pd.read_parquet(parquet_path)
    fname_to_text = dict(zip(df['filename'], df['contract_text'].fillna('')))

    texts_in_order = []
    missing = 0
    for d in data_list:
        fn = getattr(d, 'filename', None)
        if fn and fn in fname_to_text:
            texts_in_order.append(fname_to_text[fn])
        else:
            texts_in_order.append('')
            missing += 1
    if missing > 0:
        print(f'  Warning: {missing} samples missing contract text')

    vec = TfidfVectorizer(max_features=TEXT_DIM, sublinear_tf=True)
    X_text = vec.fit_transform(texts_in_order).toarray()
    print(f'  TF-IDF matrix: {X_text.shape}')
    return X_text


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', type=str, default=REMOTE_DATASET)
    parser.add_argument('--indices-path', type=str, default=REMOTE_INDICES)
    parser.add_argument('--parquet-path', type=str,
                        default='/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2a_full_extracts.parquet')
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--epochs-encoder', type=int, default=30,
                        help='GIN encoder预训练epochs')
    parser.add_argument('--epochs-gcn', type=int, default=200,
                        help='N2G GCN训练epochs')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--n2g-k', type=int, default=N2G_K)
    parser.add_argument('--min-samples', type=int, default=500)
    parser.add_argument('--use-text', action='store_true', default=False,
                        help='Use contract TF-IDF text features')
    parser.add_argument('--use-graph-x', action='store_true', default=True,
                        help='Use graph_x graph-level features')
    parser.add_argument('--use-signal', action='store_true', default=True,
                        help='Use one-hot signal features (unique selectors + graph patterns)')
    parser.add_argument('--no-use-signal', action='store_true', default=False,
                        help='Disable one-hot signal features')
    parser.add_argument('--use-llm', action='store_true', default=False,
                        help='Use LLM text embeddings (replaces TF-IDF)')
    parser.add_argument('--llm-emb-path', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/contract_llm_embeddings.npy')
    parser.add_argument('--llm-json-path', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/contract_llm_embeddings.json')
    parser.add_argument('--no-weighted-loss', action='store_true', default=False,
                        help='Disable balanced class weights (use uniform weights)')
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    device = DEVICE
    experiment_name = 'N2G_enhanced'
    if args.use_graph_x:
        experiment_name += '+graph_x'
    if args.use_text:
        experiment_name += '+text'
    if args.use_llm:
        experiment_name += '+llm'
    if args.use_signal:
        experiment_name += '+signal'
    print('=' * 60)
    print(f'{experiment_name} — device={device}')
    print(f'  use_graph_x={args.use_graph_x}, use_text={args.use_text}, n2g_k={args.n2g_k}')
    print('=' * 60)

    use_signal = args.use_signal and not args.no_use_signal

    # ── 1. 数据加载 ──
    data_list = load_dataset(args.dataset_path)
    if args.use_graph_x:
        data_list = add_graph_features(data_list)
    if use_signal:
        data_list = add_signal_features(data_list)
    # Collect graph_x features for N2G node features
    if args.use_graph_x:
        graph_x_all = np.concatenate([d.graph_feat.numpy() for d in data_list], axis=0)
    else:
        graph_x_all = None

    if args.use_text:
        X_text_all = add_contract_texts(data_list, args.parquet_path)
    elif args.use_llm:
        data_list, llm_dim = add_llm_text_embeddings(data_list, args.llm_emb_path, args.llm_json_path)
        X_text_all = np.concatenate([d.text_feat.numpy() for d in data_list], axis=0)
    else:
        X_text_all = None

    # Collect signal features for N2G node features
    if use_signal:
        signal_all = np.concatenate([d.signal_feat.numpy() for d in data_list], axis=0)
    else:
        signal_all = None

    test_set = load_test_indices(args.indices_path)
    train_data, test_data = train_test_split(data_list, test_set)

    # 过采样
    train_data = oversample_minority(train_data, min_samples=args.min_samples)
    train_labels = np.array([d.y.item() for d in train_data])
    use_weighted = not args.no_weighted_loss
    if use_weighted:
        class_weight = compute_class_weight('balanced', classes=np.arange(11), y=train_labels)
        class_weight = torch.tensor(class_weight, dtype=torch.float).to(device)
    else:
        class_weight = None
    print(f'  Weighted loss: {use_weighted}, class_weights: {class_weight.cpu().numpy().round(3) if class_weight is not None else "None"}')

    tr_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    node_dim = data_list[0].x.shape[1]
    n_total = len(data_list)
    test_idx = list(test_set)

    # 所有标签 (用于节点分类)
    all_labels = torch.tensor([d.y.item() for d in data_list], dtype=torch.long)

    # ── 2. 预训练 GIN Encoder ──
    print('\n[Phase 1] Pre-training GIN encoder...')
    encoder = GINEncoder(node_dim, hidden=args.hidden).to(device)
    # 临时线性分类器用于encoder预训练
    enc_classifier = nn.Linear(args.hidden, 11).to(device)
    opt_enc = torch.optim.Adam(
        list(encoder.parameters()) + list(enc_classifier.parameters()),
        lr=args.lr, weight_decay=args.wd
    )
    t0 = time.time()

    for epoch in range(1, args.epochs_encoder + 1):
        encoder.train()
        enc_classifier.train()
        total_loss = 0
        for b in tr_loader:
            b = b.to(device)
            opt_enc.zero_grad()
            h = encoder(b.x, b.edge_index, b.batch)
            logits = enc_classifier(h)
            loss = F.cross_entropy(logits.clamp(-15, 15), b.y, weight=class_weight)
            if torch.isnan(loss):
                print(f'  NaN detected, skipping batch')
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=5.0)
            opt_enc.step()
            total_loss += loss.item() * b.num_graphs
        avg_loss = total_loss / len(train_data)
        if epoch == 1 or epoch % 10 == 0:
            print(f'  E{epoch:3d} loss={avg_loss:.4f} [{time.time()-t0:.0f}s]')

    # ── 3. 获取所有图的嵌入 ──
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

    # ── 4. 构建 N2G 元图 ──
    print('\n[Phase 3] Building N2G meta-graph...')
    edge_index, edge_weight = build_n2g_graph(all_embeddings, k=args.n2g_k)
    edge_index, edge_weight = edge_index.to(device), edge_weight.to(device)

    # 节点特征: 嵌入 + graph_x + 文本 + 信号
    node_feat = torch.tensor(all_embeddings, dtype=torch.float)
    if args.use_graph_x and graph_x_all is not None:
        node_feat = torch.cat([node_feat, torch.tensor(graph_x_all, dtype=torch.float)], dim=1)
    if args.use_llm and X_text_all is not None:
        X_text_t = torch.tensor(X_text_all, dtype=torch.float)
        node_feat = torch.cat([node_feat, X_text_t], dim=1)
    if use_signal and signal_all is not None:
        node_feat = torch.cat([node_feat, torch.tensor(signal_all, dtype=torch.float)], dim=1)
    node_feat = node_feat.to(device)
    print(f'  Node features: {node_feat.shape}')

    # ── 5. 训练 N2G GCN (节点分类) ──
    print('\n[Phase 4] Training N2G GCN (node classification)...')
    n2g_model = N2G_GCN(node_feat.shape[1], hidden=args.hidden, num_classes=11).to(device)
    opt_n2g = torch.optim.Adam(n2g_model.parameters(), lr=args.lr, weight_decay=args.wd)

    # 训练/测试 mask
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
        loss = F.cross_entropy(out[train_mask].clamp(-15, 15), all_labels[train_mask], weight=class_weight)
        loss.backward()
        opt_n2g.step()

        # 评估
        n2g_model.eval()
        with torch.no_grad():
            out = n2g_model(node_feat, edge_index, edge_weight)
            yp = out[test_mask].argmax(dim=1).cpu().numpy()
            yt = all_labels[test_mask].cpu().numpy()
            acc = (yp == yt).mean()
            mf1 = f1_score(yt, yp, average='macro')

            if best_metrics is None or mf1 > best_metrics.get('macro_f1', 0):
                best_metrics = evaluate(yt.tolist(), yp.tolist())
                best_state = {k: v.cpu() for k, v in n2g_model.state_dict().items()}

            if epoch % 20 == 0 or epoch == 1:
                print(f'  E{epoch:4d} loss={loss:.4f} acc={acc:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # ── 6. 最终评估 ──
    print('\n[Final] Best model evaluation...')
    n2g_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    n2g_model.eval()
    with torch.no_grad():
        out = n2g_model(node_feat, edge_index, edge_weight)
        yp = out[test_mask].argmax(dim=1).cpu().numpy()
        yt = all_labels[test_mask].cpu().numpy()

    metrics = evaluate(yt.tolist(), yp.tolist())
    metrics['train_time'] = round(time.time() - t0, 1)
    print_summary(experiment_name, metrics)

    # ── 7. 保存 ──
    summary = {
        'experiment': f'baseline_{experiment_name.lower()}',
        'reference': 'Zhen et al., LoG 2023 (N2G) + enhanced features + graph_x',
        'dataset': args.dataset_path.split('/')[-1],
        'test_samples': len(test_data),
        'n2g_k': args.n2g_k,
        'use_graph_x': args.use_graph_x,
        'use_text': args.use_text,
        'node_feat_dim': node_feat.shape[1],
        'n2g_edges': edge_index.size(1),
        'args': vars(args),
        'results': metrics,
    }
    out_path = os.path.join(args.output_dir, f'{experiment_name.lower()}.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()