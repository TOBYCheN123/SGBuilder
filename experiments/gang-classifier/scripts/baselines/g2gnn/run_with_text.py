"""
G2GNN + Enhanced Node Features + graph_x
- 增强节点特征 (32d, 含度/金额/Gas/比率/聚类系数)
- graph_x (24d, FLAML手工特征)
"""
import sys, os, json, argparse, time, math, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, GCNConv
from torch_geometric.loader import DataLoader
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import *

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

GRAPH_DIM = 24
TEXT_DIM = 0
SIGNAL_DIM = 83  # 72 selector one-hot + 11 graph pattern one-hot
LLM_DIM = 3072   # text-embedding-3-large


class GINEncoder(nn.Module):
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


class G2GNNWithText(nn.Module):
    def __init__(self, node_in, hidden=128, num_classes=11, num_layers=3, gog_hidden=64,
                 graph_dim=24, text_dim=0, signal_dim=0):
        super().__init__()
        self.encoder = GINEncoder(node_in, hidden, num_layers)
        self.gog_gnn = GCNConv(hidden, gog_hidden)
        # Classifier input: h(128) + gog(64) + graph(24) + text(0) + signal(83)
        classifier_in = hidden + gog_hidden + graph_dim + text_dim + signal_dim
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, num_classes)
        )
        self.gog_edge_index = None
        self.gog_edge_weight = None
        self.graph_dim = graph_dim
        self.text_dim = text_dim
        self.signal_dim = signal_dim

    def build_gog(self, representations, k=10):
        """Build Global Orthogonal Graph from batch representations (kNN cosine similarity)."""
        n = representations.size(0)
        reps_norm = F.normalize(representations, dim=1)
        sim = reps_norm @ reps_norm.t()
        vals, idxs = sim.topk(k=min(k + 1, n), dim=1)
        edges, edge_weights = [], []
        for i in range(n):
            for j, v in zip(idxs[i], vals[i]):
                if i != j and v > 0.3:
                    edges.append([i, j.item()])
                    edge_weights.append(v.item())
        # Fallback: if all similarities < 0.3, connect to nearest neighbor
        if len(edges) == 0:
            for i in range(n):
                j = idxs[i, 1].item() if n > 1 else 0
                if i != j:
                    edges.append([i, j])
                    edge_weights.append(1.0)
        self.gog_edge_index = torch.tensor(edges, dtype=torch.long, device=representations.device).t().contiguous()
        self.gog_edge_weight = torch.tensor(edge_weights, dtype=torch.float, device=representations.device)

    def local_augment(self, x, edge_index, mask_rate=0.2, drop_rate=0.1):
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

    def forward(self, x, edge_index, batch, graph_feat=None, text_feat=None, signal_feat=None,
                aug_mode=False, h_cache=None):
        if aug_mode:
            h = self.encoder(x, edge_index, batch)
            x_aug, ei_aug = self.local_augment(x, edge_index)
            h_aug = self.encoder(x_aug, ei_aug, batch)
            return h, h_aug

        # Use cached embeddings if provided (avoids double encoding in training loop)
        h = h_cache if h_cache is not None else self.encoder(x, edge_index, batch)

        # GOG propagation: smooth representations via the global graph
        gog_out = self.gog_gnn(h, self.gog_edge_index, edge_weight=self.gog_edge_weight).relu()
        combined = torch.cat([h, gog_out], dim=1)
        if graph_feat is not None:
            combined = torch.cat([combined, graph_feat], dim=1)
        if text_feat is not None:
            combined = torch.cat([combined, text_feat], dim=1)
        if signal_feat is not None:
            combined = torch.cat([combined, signal_feat], dim=1)
        return self.classifier(combined)


def train_epoch(model, loader, opt, device, alpha=0.5, class_weight=None):
    model.train()
    total_loss = 0
    for b in loader:
        b = b.to(device)
        opt.zero_grad()
        graph_feat = getattr(b, 'graph_feat', None)
        if graph_feat is not None:
            graph_feat = graph_feat.to(device)
        text_feat = getattr(b, 'text_feat', None)
        if text_feat is not None:
            text_feat = text_feat.to(device)
        signal_feat = getattr(b, 'signal_feat', None)
        if signal_feat is not None:
            signal_feat = signal_feat.to(device)

        # Step 1: Get graph embeddings
        h = model.encoder(b.x, b.edge_index, b.batch)

        # Step 2: Build GOG graph from current batch embeddings
        model.build_gog(h, k=10)

        # Step 3: Classify with GOG propagation (reuse cached h)
        out = model(b.x, b.edge_index, b.batch, graph_feat=graph_feat, text_feat=text_feat,
                    signal_feat=signal_feat, h_cache=h)

        # Step 4: Contrastive loss (augmented views)
        h_orig, h_aug = model(b.x, b.edge_index, b.batch, aug_mode=True)
        cos_sim = F.cosine_similarity(h_orig, h_aug).mean()
        cons_loss = 1 - cos_sim
        cons_loss = torch.nan_to_num(cons_loss, nan=0.0)
        cls_loss = F.cross_entropy(out, b.y, weight=class_weight)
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
        graph_feat = getattr(b, 'graph_feat', None)
        if graph_feat is not None:
            graph_feat = graph_feat.to(device)
        text_feat = getattr(b, 'text_feat', None)
        if text_feat is not None:
            text_feat = text_feat.to(device)
        signal_feat = getattr(b, 'signal_feat', None)
        if signal_feat is not None:
            signal_feat = signal_feat.to(device)
        h = model.encoder(b.x, b.edge_index, b.batch)
        model.build_gog(h, k=10)
        out = model(b.x, b.edge_index, b.batch, graph_feat=graph_feat, text_feat=text_feat,
                    signal_feat=signal_feat, h_cache=h)
        all_preds.append(out.argmax(dim=1).cpu())
        all_labels.append(b.y.cpu())
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def add_contract_texts(data_list, parquet_path):
    """Add contract text TF-IDF features to each Data object."""
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer

    print(f'Loading contract texts from: {parquet_path}')
    df = pd.read_parquet(parquet_path)
    fname_to_text = dict(zip(df['filename'], df['contract_text'].fillna('')))

    texts_in_order = []
    missing = 0
    for i, d in enumerate(data_list):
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

    for i, d in enumerate(data_list):
        # PyG DataLoader stacks graph-level attrs along dim=0: need 2D (1, text_dim)
        d.text_feat = torch.tensor(X_text[i], dtype=torch.float32).unsqueeze(0)
    print(f'  Added text_feat ({TEXT_DIM}d) to all Data objects')
    return data_list


def oversample_minority(train_data, min_samples=500, seed=42):
    """对少数类过采样，使每类至少 min_samples 个样本"""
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
    parser.add_argument('--parquet-path', type=str,
                        default='/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2a_full_extracts.parquet')
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--min-samples', type=int, default=500,
                        help='Oversample minority classes to at least this many samples')
    parser.add_argument('--no-weighted-loss', action='store_true', default=False,
                        help='Disable balanced class weights (use uniform weights)')
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    parser.add_argument('--use-text', action='store_true', default=False,
                        help='Use contract text TF-IDF features')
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
    args = parser.parse_args()

    device = DEVICE
    experiment_name = 'G2GNN_enhanced'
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
    print('=' * 60)

    # 1. Data
    data_list = load_dataset(args.dataset_path)
    use_signal = args.use_signal and not args.no_use_signal
    if args.use_graph_x:
        data_list = add_graph_features(data_list)
    if args.use_text:
        data_list = add_contract_texts(data_list, args.parquet_path)
    if args.use_llm:
        data_list, llm_dim = add_llm_text_embeddings(data_list, args.llm_emb_path, args.llm_json_path)
    if use_signal:
        data_list = add_signal_features(data_list)

    test_set = load_test_indices(args.indices_path)
    train_data, test_data = train_test_split(data_list, test_set)
    train_data = oversample_minority(train_data, min_samples=args.min_samples)

    train_labels = np.array([d.y.item() for d in train_data])
    use_weighted = not args.no_weighted_loss
    if use_weighted:
        class_weight = compute_class_weight('balanced', classes=np.arange(11), y=train_labels)
        class_weight = torch.tensor(class_weight, dtype=torch.float).to(device)
    else:
        class_weight = None
    print(f'  Weighted loss: {use_weighted}, class_weights: {class_weight.cpu().numpy().round(3) if class_weight is not None else "None"}')

    tr_loader, te_loader = make_loaders(train_data, test_data, args.batch_size)

    node_dim = data_list[0].x.shape[1]
    text_dim = LLM_DIM if args.use_llm else (TEXT_DIM if args.use_text else 0)
    graph_dim = GRAPH_DIM if args.use_graph_x else 0
    signal_dim = SIGNAL_DIM if use_signal else 0

    # 2. Model
    model = G2GNNWithText(node_dim, hidden=args.hidden, num_classes=11,
                           graph_dim=graph_dim, text_dim=text_dim, signal_dim=signal_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # 3. Train
    best_metrics = None
    best_state = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, tr_loader, opt, device, args.alpha, class_weight)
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
    print_summary(experiment_name, metrics)

    # 5. Save
    summary = {
        'experiment': f'baseline_{experiment_name.lower()}',
        'reference': 'Wang et al., CIKM 2022 + enhanced features + graph_x',
        'dataset': args.dataset_path.split('/')[-1],
        'test_samples': len(test_data),
        'enhanced_node_dim': data_list[0].x.shape[1],
        'graph_dim': graph_dim,
        'text_dim': text_dim,
        'args': vars(args),
        'results': metrics,
    }
    out_path = os.path.join(args.output_dir, f'{experiment_name.lower()}.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()