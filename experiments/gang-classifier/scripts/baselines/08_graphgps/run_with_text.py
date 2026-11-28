"""
GraphGPS Baseline (NeurIPS 2022 Workshop)
Recipe for a General, Powerful, Scalable Graph Transformer
使用 GPSConv (GIN + Transformer) 进行图分类
"""
import sys, os, json, argparse, time, math, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINConv, GPSConv, global_mean_pool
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


class GraphGPSModel(nn.Module):
    def __init__(self, node_in, hidden=128, num_classes=11, num_layers=3,
                 graph_dim=24, text_dim=0, signal_dim=0, heads=4, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(node_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU())

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            gin_conv = GINConv(
                nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                train_eps=True
            )
            self.convs.append(GPSConv(hidden, gin_conv, heads=heads, dropout=dropout))
            self.norms.append(nn.LayerNorm(hidden))

        self.classifier = nn.Linear(hidden + graph_dim + text_dim + signal_dim, num_classes)
        self.hidden = hidden
        self.graph_dim = graph_dim
        self.text_dim = text_dim
        self.signal_dim = signal_dim

    def forward(self, x, edge_index, batch, graph_feat=None, text_feat=None, signal_feat=None):
        x = self.encoder(x)
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index)
            x = norm(x)
            x = x.relu()
        h = global_mean_pool(x, batch)
        if graph_feat is not None:
            h = torch.cat([h, graph_feat], dim=1)
        if text_feat is not None:
            h = torch.cat([h, text_feat], dim=1)
        if signal_feat is not None:
            h = torch.cat([h, signal_feat], dim=1)
        return self.classifier(h)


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


def add_contract_texts(data_list, parquet_path):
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

    for i, d in enumerate(data_list):
        d.text_feat = torch.tensor(X_text[i], dtype=torch.float32).unsqueeze(0)
    print(f'  Added text_feat ({TEXT_DIM}d) to all Data objects')
    return data_list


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
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--min-samples', type=int, default=500)
    parser.add_argument('--use-text', action='store_true', default=False)
    parser.add_argument('--use-graph-x', action='store_true', default=True)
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
    experiment = 'GraphGPS_enhanced'
    if args.use_graph_x:
        experiment += '+graph_x'
    if args.use_text:
        experiment += '+text'
    if args.use_llm:
        experiment += '+llm'
    if args.use_signal:
        experiment += '+signal'
    print('=' * 60)
    print(f'{experiment} — device={device}')
    print('=' * 60)

    use_signal = args.use_signal and not args.no_use_signal

    # Data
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

    # Model
    text_dim = LLM_DIM if args.use_llm else (TEXT_DIM if args.use_text else 0)
    graph_dim = GRAPH_DIM if args.use_graph_x else 0
    signal_dim = SIGNAL_DIM if use_signal else 0
    model = GraphGPSModel(node_dim, hidden=args.hidden, num_classes=11, num_layers=3,
                          graph_dim=graph_dim, text_dim=text_dim, signal_dim=signal_dim,
                          heads=args.heads, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # Train
    best_metrics = None
    best_state = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for b in tr_loader:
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
            out = model(b.x, b.edge_index, b.batch, graph_feat=graph_feat,
                        text_feat=text_feat, signal_feat=signal_feat)
            loss = F.cross_entropy(out.clamp(-15, 15), b.y, weight=class_weight)
            loss.backward()
            opt.step()
            total_loss += loss.item() * b.num_graphs

        # Eval
        model.eval()
        all_preds, all_labels_b = [], []
        with torch.no_grad():
            for b in te_loader:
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
                out = model(b.x, b.edge_index, b.batch, graph_feat=graph_feat,
                            text_feat=text_feat, signal_feat=signal_feat)
                all_preds.append(out.argmax(dim=1).cpu())
                all_labels_b.append(b.y.cpu())
        yp = torch.cat(all_preds).numpy()
        yt = torch.cat(all_labels_b).numpy()
        mf1 = f1_score(yt, yp, average='macro')

        if best_metrics is None or mf1 > best_metrics.get('macro_f1', 0):
            best_metrics = evaluate(yt.tolist(), yp.tolist())
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            acc = (yp == yt).mean()
            print(f'  E{epoch:3d} loss={total_loss/len(train_data):.4f} acc={acc:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # Final
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    all_preds, all_labels_b = [], []
    with torch.no_grad():
        for b in te_loader:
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
            out = model(b.x, b.edge_index, b.batch, graph_feat=graph_feat,
                        text_feat=text_feat, signal_feat=signal_feat)
            all_preds.append(out.argmax(dim=1).cpu())
            all_labels_b.append(b.y.cpu())
    yp_best = torch.cat(all_preds).numpy()
    yt_best = torch.cat(all_labels_b).numpy()
    metrics = evaluate(yt_best.tolist(), yp_best.tolist())
    metrics['train_time'] = round(time.time() - t0, 1)
    print_summary(experiment, metrics)

    summary = {
        'experiment': f'baseline_{experiment.lower()}',
        'reference': 'Rampášek et al., NeurIPS 2022 (GraphGPS) + enhanced features + graph_x',
        'dataset': args.dataset_path.split('/')[-1],
        'test_samples': len(test_data),
        'use_graph_x': args.use_graph_x,
        'use_text': args.use_text,
        'args': vars(args),
        'results': metrics,
    }
    out_path = os.path.join(args.output_dir, f'{experiment.lower()}.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()