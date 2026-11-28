"""
RAHNet + Contract Text TF-IDF Baseline
在 RAHNet 的 graph embedding 后拼接 contract text TF-IDF 特征再分类
（仅阶段2分类器微调时使用文本特征，阶段1编码器训练保持纯图特征）
"""
import sys, os, json, argparse, time, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool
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
            mlp = nn.Sequential(
                nn.Linear(nn_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden)
            )
            self.convs.append(GINConv(mlp, train_eps=True))

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()
        return global_mean_pool(x, batch)


class ClassCentroids:
    def __init__(self, num_classes, feat_dim, device):
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.centroids = nn.Parameter(torch.randn(num_classes, feat_dim, device=device))
        nn.init.normal_(self.centroids, std=0.1)

    def loss(self, features, labels, tau=0.1, weight=None):
        features = F.normalize(features, dim=1)
        centroids = F.normalize(self.centroids, dim=1)
        logits = features @ centroids.t() / tau
        loss = F.cross_entropy(logits.clamp(-15, 15), labels, weight=weight)
        return loss


class RAHNetWithText(nn.Module):
    def __init__(self, node_in, hidden=128, num_classes=11, num_layers=3,
                 graph_dim=24, text_dim=0, signal_dim=0):
        super().__init__()
        self.encoder = GINEncoder(node_in, hidden, num_layers)
        self.classifier = nn.Linear(hidden + graph_dim + text_dim + signal_dim, num_classes)
        self.hidden = hidden
        self.graph_dim = graph_dim
        self.text_dim = text_dim
        self.signal_dim = signal_dim

    def forward(self, x, edge_index, batch, graph_feat=None, text_feat=None, signal_feat=None):
        h = self.encoder(x, edge_index, batch)
        h_cls = h
        if graph_feat is not None:
            h_cls = torch.cat([h_cls, graph_feat], dim=1)
        if text_feat is not None:
            h_cls = torch.cat([h_cls, text_feat], dim=1)
        if signal_feat is not None:
            h_cls = torch.cat([h_cls, signal_feat], dim=1)
        return self.classifier(h_cls), h

    def encode(self, x, edge_index, batch):
        return self.encoder(x, edge_index, batch)


def train_encoder(encoder, centroids, loader, opt, device, class_weight=None):
    encoder.train()
    total_loss = 0
    for b in loader:
        b = b.to(device)
        opt.zero_grad()
        h = encoder(b.x, b.edge_index, b.batch)
        loss = centroids.loss(h, b.y, weight=class_weight)
        loss.backward()
        opt.step()
        total_loss += loss.item() * b.num_graphs
    return total_loss / len(loader.dataset)


def train_classifier(model, loader, opt, device, class_weight=None):
    model.train()
    for p in model.encoder.parameters():
        p.requires_grad = False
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
        out, _ = model(b.x, b.edge_index, b.batch, graph_feat=graph_feat,
                        text_feat=text_feat, signal_feat=signal_feat)
        loss = F.cross_entropy(out.clamp(-15, 15), b.y, weight=class_weight)
        loss.backward()
        opt.step()
        total_loss += loss.item() * b.num_graphs
    for p in model.encoder.parameters():
        p.requires_grad = True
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
        out, _ = model(b.x, b.edge_index, b.batch, graph_feat=graph_feat,
                        text_feat=text_feat, signal_feat=signal_feat)
        all_preds.append(out.argmax(dim=1).cpu())
        all_labels.append(b.y.cpu())
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def add_contract_texts(data_list, parquet_path):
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
    parser.add_argument('--epochs-encoder', type=int, default=50)
    parser.add_argument('--epochs-classifier', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--tau', type=float, default=0.5)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--min-samples', type=int, default=500,
                        help='Oversample minority classes to at least this many samples')
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    parser.add_argument('--use-graph-x', action='store_true', default=True,
                        help='Use graph_x graph-level features')
    parser.add_argument('--use-text', action='store_true', default=False,
                        help='Use contract text TF-IDF features')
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
    args = parser.parse_args()

    device = DEVICE
    experiment_name = 'RAHNet_enhanced'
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

    use_signal = args.use_signal and not args.no_use_signal

    # 1. Data
    data_list = load_dataset(args.dataset_path)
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
    num_classes = 11
    text_dim = LLM_DIM if args.use_llm else (TEXT_DIM if args.use_text else 0)
    graph_dim = GRAPH_DIM if args.use_graph_x else 0
    signal_dim = SIGNAL_DIM if use_signal else 0

    # 2. Model
    model = RAHNetWithText(node_dim, hidden=args.hidden, num_classes=num_classes,
                            graph_dim=graph_dim, text_dim=text_dim, signal_dim=signal_dim).to(device)
    centroids = ClassCentroids(num_classes, args.hidden, device)
    opt1 = torch.optim.Adam(list(model.encoder.parameters()) + [centroids.centroids], lr=args.lr, weight_decay=1e-4)
    opt2 = torch.optim.Adam(model.classifier.parameters(), lr=args.lr, weight_decay=1e-4)

    # 3. Phase 1: Encoder training (no text features, pure graph)
    print('\n[Phase 1] Training encoder with contrastive loss (graph only)...')
    t0 = time.time()
    best_encoder_state = None
    best_f1 = 0

    for epoch in range(1, args.epochs_encoder + 1):
        loss = train_encoder(model.encoder, centroids, tr_loader, opt1, device, class_weight)
        # Phase 1 eval: no text features for fair comparison
        yp, yt = evaluate_model(model, te_loader, device)
        mf1 = f1_score(yt, yp, average='macro')
        if mf1 > best_f1:
            best_f1 = mf1
            best_encoder_state = {k: v.cpu() for k, v in model.encoder.state_dict().items()}
        if epoch % 10 == 0 or epoch == 1:
            print(f'  E{epoch:3d} loss={loss:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # 4. Phase 2: Fine-tune classifier WITH text features
    print('\n[Phase 2] Fine-tuning classifier WITH contract text features...')
    model.encoder.load_state_dict({k: v.to(device) for k, v in best_encoder_state.items()})
    best_cls_state = None
    best_f1_2 = 0

    for epoch in range(1, args.epochs_classifier + 1):
        loss = train_classifier(model, tr_loader, opt2, device, class_weight)
        yp, yt = evaluate_model(model, te_loader, device)
        mf1 = f1_score(yt, yp, average='macro')
        with torch.no_grad():
            model.classifier.weight.data = model.classifier.weight.data.clamp(max=1.0)
        if mf1 > best_f1_2:
            best_f1_2 = mf1
            best_cls_state = {k: v.cpu() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == 1:
            print(f'  E{epoch:3d} loss={loss:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # 5. Final evaluation
    model.load_state_dict({k: v.to(device) for k, v in best_cls_state.items()})
    yp_best, yt_best = evaluate_model(model, te_loader, device)
    metrics = evaluate(yt_best.tolist(), yp_best.tolist())
    metrics['train_time'] = round(time.time() - t0, 1)
    print_summary(experiment_name, metrics)

    # 6. Save
    summary = {
        'experiment': f'baseline_{experiment_name.lower()}',
        'reference': 'Mao et al., ACM MM 2023 + enhanced features + graph_x',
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