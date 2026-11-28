import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINConv, SAGEConv, global_mean_pool

CLASS_NAMES = ['Spoofing','FakeToken','MEVBot','Ponzi','Giveaway','Launder','Phishing','RugPull','Sanction','Spam','Drainer']
NUM_CLASSES = 11

DATASET_PATH = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt'
MODERATE_INDICES = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/gnn_test_indices_augmented.json'
MASTER_DATASET = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/master_dataset.parquet'
LLM_EMB_NPY = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/contract_llm_embeddings.npy'
LLM_EMB_JSON = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/contract_llm_embeddings.json'
OUTPUT_ROOT = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/baselines'


def label_of(d):
    return int(d.y.item() if hasattr(d.y, 'item') else d.y)


def evaluate(y_true, y_pred):
    per_class = {}
    for c in range(NUM_CLASSES):
        if np.sum(np.array(y_true) == c) > 0:
            per_class[CLASS_NAMES[c]] = {
                'f1': round(f1_score(y_true, y_pred, labels=[c], average='macro'), 4),
                'precision': round(precision_score(y_true, y_pred, labels=[c], average='macro', zero_division=0), 4),
                'recall': round(recall_score(y_true, y_pred, labels=[c], average='macro', zero_division=0), 4),
            }
    return {
        'accuracy': round(accuracy_score(y_true, y_pred), 4),
        'balanced_accuracy': round(balanced_accuracy_score(y_true, y_pred), 4),
        'macro_f1': round(f1_score(y_true, y_pred, average='macro'), 4),
        'weighted_f1': round(f1_score(y_true, y_pred, average='weighted'), 4),
        'per_class': per_class,
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES)).tolist(),
    }


def load_data(args):
    data_list = torch.load(args.dataset_path, weights_only=False)
    with open(args.indices_path) as f:
        moderate = json.load(f)
    test_idx = sorted(int(x) for x in moderate['test_pyg_indices'])
    test_set = set(test_idx)
    train_idx = [i for i in range(len(data_list)) if i not in test_set]
    labels = np.array([label_of(d) for d in data_list], dtype=np.int64)
    print(f'Loaded PyG graphs: {len(data_list)}')
    print(f'Train: {len(train_idx)}, Test(moderate): {len(test_idx)}')
    print('Test label distribution:', {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(labels[test_idx].tolist()).items())})
    return data_list, labels, train_idx, test_idx, moderate


def graph_x_matrix(data_list):
    rows = []
    for d in data_list:
        gx = np.asarray(d.graph_x, dtype=np.float32).reshape(-1).copy()
        for j in [8, 9, 10, 11, 12, 13, 14, 15]:
            if j < len(gx) and abs(gx[j]) > 1e6:
                gx[j] = np.log1p(abs(gx[j])) * np.sign(gx[j])
        rows.append(gx)
    return np.nan_to_num(np.vstack(rows), nan=0.0, posinf=0.0, neginf=0.0)


def pgdetector_matrix(data_list):
    rows = []
    for i, d in enumerate(data_list):
        if (i + 1) % 5000 == 0:
            print(f'  PGDetector features {i+1}/{len(data_list)}')
        ei = np.asarray(d.edge_index)
        ea = np.asarray(d.edge_attr)
        n_nodes = int(d.x.shape[0])
        n_edges = int(ei.shape[1])
        src, dst = ei
        out_deg = np.bincount(src, minlength=n_nodes) if n_edges else np.zeros(n_nodes)
        in_deg = np.bincount(dst, minlength=n_nodes) if n_edges else np.zeros(n_nodes)
        deg = out_deg + in_deg
        edge_set = set((int(src[j]), int(dst[j])) for j in range(n_edges))
        symmetric_count = sum(1 for u, v in edge_set if (v, u) in edge_set)
        adj = [set() for _ in range(n_nodes)]
        for j in range(n_edges):
            u, v = int(src[j]), int(dst[j])
            adj[u].add(v)
            adj[v].add(u)
        hub_threshold = max(5.0, n_edges / max(n_nodes, 1) * 2)
        hub_count = sum(1 for a in adj if len(a) >= hub_threshold)
        chain_nodes = sum(1 for a in adj if len(a) == 2)
        triangles = 0
        for u in range(min(n_nodes, 200)):
            for v in adj[u]:
                if v > u:
                    triangles += len(adj[u] & adj[v])
        triangles //= 2
        if n_edges:
            amount = ea[:, 0]
            gas = ea[:, 1]
            repeated = 1.0 - len(edge_set) / max(n_edges, 1)
        else:
            amount = np.array([0.0])
            gas = np.array([0.0])
            repeated = 0.0
        rows.append([
            n_nodes,
            n_edges,
            2 * n_edges / max(n_nodes * (n_nodes - 1), 1),
            float(deg.mean()) if n_nodes else 0.0,
            float(deg.std()) if n_nodes else 0.0,
            float(out_deg.max()) if n_nodes else 0.0,
            float(in_deg.max()) if n_nodes else 0.0,
            float(amount.mean()),
            float(amount.std()),
            float(gas.mean()),
            float(gas.std()),
            len(set(np.round(amount, 4).tolist())) if n_edges else 0,
            symmetric_count / max(len(edge_set), 1),
            repeated,
            triangles / max(n_nodes, 1),
            hub_count / max(n_nodes, 1),
            chain_nodes / max(n_nodes, 1),
            sum(1 for a in adj if not a) / max(n_nodes, 1),
        ])
    return np.nan_to_num(np.array(rows, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def wl_features(data_list, max_patterns=3000, n_bins=5, wl_iters=2):
    def discretize(x):
        x = np.asarray(x)
        labels = np.zeros(x.shape[0], dtype=np.int64)
        for j in range(x.shape[1]):
            col = x[:, j]
            if float(col.std()) < 1e-8:
                continue
            bins = np.percentile(col, np.linspace(0, 100, n_bins + 1))
            bins[-1] += 1e-6
            labels = labels * n_bins + np.digitize(col, bins[:-1]) - 1
        return labels

    all_counts = []
    vocab_counter = Counter()
    for i, d in enumerate(data_list):
        if (i + 1) % 5000 == 0:
            print(f'  Ego-Graph WL features {i+1}/{len(data_list)}')
        current = discretize(d.x)
        edge_index = np.asarray(d.edge_index)
        merged = Counter(current.tolist())
        src, dst = edge_index
        in_neighbors = [[] for _ in range(len(current))]
        for s, t in zip(src, dst):
            in_neighbors[int(t)].append(int(s))
        for _ in range(wl_iters):
            new_current = current.copy()
            for v in range(len(current)):
                neigh = tuple(sorted(int(current[u]) for u in in_neighbors[v]))
                new_current[v] = hash((int(current[v]), neigh)) % (2 ** 31)
            current = new_current
            merged.update(current.tolist())
        all_counts.append(merged)
        vocab_counter.update(merged)
    vocab = [p for p, _ in vocab_counter.most_common(max_patterns)]
    p2i = {p: i for i, p in enumerate(vocab)}
    X = np.zeros((len(data_list), len(vocab)), dtype=np.float32)
    for i, counts in enumerate(all_counts):
        for p, c in counts.items():
            j = p2i.get(p)
            if j is not None:
                X[i, j] = c
    df = (X > 0).sum(axis=0)
    X = np.log1p(X * (np.log((len(data_list) + 1) / (df + 1)) + 1)[None, :])
    return X


def signal_matrix(data_list, master_path):
    if not os.path.exists(master_path):
        raise FileNotFoundError(master_path)
    df = pd.read_parquet(master_path)
    by_fn = {str(r['filename']): r for _, r in df.iterrows()}
    tokens = []
    row_tokens = []
    for d in data_list:
        row = by_fn.get(str(getattr(d, 'filename', '')))
        cur = []
        if row is not None:
            matched = str(row.get('matched_signal') or '').strip()
            tier = str(row.get('signal_tier') or '').strip()
            status = str(row.get('phase2_status') or '').strip()
            if matched and matched.lower() != 'nan':
                cur.append('signal=' + matched)
            if tier and tier.lower() not in ('nan', 'none', 'missing'):
                cur.append('tier=' + tier)
            if status:
                cur.append('status=' + status)
        tokens.extend(cur)
        row_tokens.append(cur)
    vocab = sorted(set(tokens))
    idx = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(data_list), len(vocab)), dtype=np.float32)
    for i, cur in enumerate(row_tokens):
        for t in cur:
            X[i, idx[t]] = 1.0
    print(f'Signal one-hot dim: {X.shape[1]}')
    return X, vocab


def llm_embedding_matrix(data_list, npy_path, json_path):
    emb = np.load(npy_path)
    with open(json_path) as f:
        meta = json.load(f)
    fn_to_i = {str(fn): i for i, fn in enumerate(meta['filenames'])}
    dim = int(meta.get('dim', emb.shape[1]))
    X = np.zeros((len(data_list), dim), dtype=np.float32)
    matched = 0
    for i, d in enumerate(data_list):
        j = fn_to_i.get(str(getattr(d, 'filename', '')))
        if j is not None:
            X[i] = emb[j]
            matched += 1
    print(f'LLM embedding matched: {matched}/{len(data_list)}, dim={dim}')
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), {'matched': matched, 'dim': dim, 'source': meta}


def fit_scale(X, train_idx, test_idx):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])
    return X_train, X_test


def run_sklearn_model(name, clf, X, y, train_idx, test_idx):
    t0 = time.time()
    X_train, X_test = fit_scale(X, train_idx, test_idx)
    clf.fit(X_train, y[train_idx])
    pred = clf.predict(X_test)
    metrics = evaluate(y[test_idx].tolist(), pred.tolist())
    metrics['seconds'] = round(time.time() - t0, 1)
    metrics['pred_distribution'] = {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(pred.tolist()).items())}
    print(f'{name}: acc={metrics["accuracy"]:.4f}, macro_f1={metrics["macro_f1"]:.4f}, time={metrics["seconds"]}s')
    return metrics


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print('Saved:', path)


def train_graph_model(model_name, data_list, train_idx, test_idx, feature_variant, signal_X=None, llm_X=None, epochs=25, batch_size=256):
    class GraphClassifier(nn.Module):
        def __init__(self, in_dim, extra_dim, hidden=64):
            super().__init__()
            if model_name == 'GCN':
                self.conv1 = GCNConv(in_dim, hidden)
                self.conv2 = GCNConv(hidden, hidden)
            elif model_name == 'GraphSAGE':
                self.conv1 = SAGEConv(in_dim, hidden)
                self.conv2 = SAGEConv(hidden, hidden)
            else:
                self.conv1 = GINConv(nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden)))
                self.conv2 = GINConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)))
            self.classifier = nn.Sequential(nn.Linear(hidden + extra_dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, NUM_CLASSES))

        def forward(self, batch):
            x = F.relu(self.conv1(batch.x.float(), batch.edge_index))
            x = F.relu(self.conv2(x, batch.edge_index))
            pooled = global_mean_pool(x, batch.batch)
            extras = []
            if hasattr(batch, 'extra_feat'):
                extras.append(batch.extra_feat.float().view(pooled.shape[0], -1))
            if extras:
                pooled = torch.cat([pooled] + extras, dim=1)
            return self.classifier(pooled)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    work = []
    extra_dim = 0
    for i, d in enumerate(data_list):
        dd = d.clone()
        extras = []
        if feature_variant == 'one_hot_signal' and signal_X is not None:
            extras.append(torch.tensor(signal_X[i], dtype=torch.float32).view(1, -1))
        if feature_variant == 'llm_embedding' and llm_X is not None:
            extras.append(torch.tensor(llm_X[i], dtype=torch.float32).view(1, -1))
        if extras:
            dd.extra_feat = torch.cat(extras, dim=1)
            extra_dim = int(dd.extra_feat.shape[1])
        work.append(dd)
    train_loader = DataLoader([work[i] for i in train_idx], batch_size=batch_size, shuffle=True)
    test_loader = DataLoader([work[i] for i in test_idx], batch_size=batch_size, shuffle=False)
    in_dim = int(work[0].x.shape[1])
    model = GraphClassifier(in_dim, extra_dim).to(device)
    y_train = np.array([label_of(work[i]) for i in train_idx])
    counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float32)
    weights = torch.tensor(len(y_train) / np.maximum(counts, 1.0), dtype=torch.float32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(batch), batch.y.view(-1).long(), weight=weights)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * int(batch.num_graphs)
        if epoch in (1, epochs) or epoch % 10 == 0:
            print(f'{model_name} {feature_variant} epoch {epoch}/{epochs} loss={total_loss / len(train_idx):.4f}')
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits = model(batch)
            y_true.extend(batch.y.view(-1).cpu().numpy().astype(int).tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
    metrics = evaluate(y_true, y_pred)
    metrics['seconds'] = round(time.time() - t0, 1)
    metrics['pred_distribution'] = {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(y_pred).items())}
    print(f'{model_name} {feature_variant}: acc={metrics["accuracy"]:.4f}, macro_f1={metrics["macro_f1"]:.4f}')
    return metrics


def run_variant(args, variant, data_list, y, train_idx, test_idx, base_features, signal_X, signal_vocab, llm_X, llm_meta, moderate_meta):
    variant_dir = os.path.join(args.output_root, variant)
    os.makedirs(variant_dir, exist_ok=True)
    extra_meta = {}
    if variant == 'original':
        suffix_X = None
    elif variant == 'one_hot_signal':
        suffix_X = signal_X
        extra_meta['signal_vocab_size'] = len(signal_vocab)
        extra_meta['signal_vocab'] = signal_vocab[:200]
    else:
        suffix_X = llm_X
        extra_meta['llm_embedding'] = {'matched': llm_meta['matched'], 'dim': llm_meta['dim']}

    for feature_name, X0 in base_features.items():
        X = X0 if suffix_X is None else np.hstack([X0, suffix_X])
        models = {
            'RF': RandomForestClassifier(n_estimators=400, max_depth=None, class_weight='balanced_subsample', n_jobs=8, random_state=42),
        }
        for model_name, clf in models.items():
            result = {
                'experiment': f'{model_name}_{feature_name}_{variant}_moderate',
                'feature_variant': variant,
                'feature_source': feature_name,
                'model': model_name,
                'dataset_path': args.dataset_path,
                'indices_path': args.indices_path,
                'train_samples': len(train_idx),
                'test_samples': len(test_idx),
                'feature_dim': int(X.shape[1]),
                'index_metadata': moderate_meta,
                **extra_meta,
            }
            try:
                result['results'] = run_sklearn_model(f'{model_name}/{feature_name}/{variant}', clf, X, y, train_idx, test_idx)
            except Exception as e:
                result['skipped'] = True
                result['reason'] = repr(e)
                print(f'SKIP {model_name}/{feature_name}/{variant}: {e!r}')
            save_json(os.path.join(variant_dir, f'{model_name.lower()}_{feature_name}.json'), result)

    for model_name in ['GCN', 'GIN', 'GraphSAGE']:
        result = {
            'experiment': f'{model_name}_{variant}_moderate',
            'feature_variant': variant,
            'model': model_name,
            'dataset_path': args.dataset_path,
            'indices_path': args.indices_path,
            'train_samples': len(train_idx),
            'test_samples': len(test_idx),
            'node_feature_dim': int(data_list[0].x.shape[1]),
            'index_metadata': moderate_meta,
            **extra_meta,
        }
        try:
            result['results'] = train_graph_model(model_name, data_list, train_idx, test_idx, variant, signal_X, llm_X, args.epochs, args.batch_size)
        except Exception as e:
            result['skipped'] = True
            result['reason'] = repr(e)
            print(f'SKIP {model_name}/{variant}: {e!r}')
        save_json(os.path.join(variant_dir, f'{model_name.lower()}.json'), result)

    xgb_result = {
        'experiment': f'XGBoost_{variant}_moderate',
        'feature_variant': variant,
        'model': 'XGBoost',
        'skipped': True,
        'reason': 'xgboost is not installed in the current remote environment',
    }
    try:
        import xgboost as xgb
        X0 = base_features['graph_x']
        X = X0 if suffix_X is None else np.hstack([X0, suffix_X])
        xgb_result.pop('skipped', None)
        xgb_result.pop('reason', None)
        xgb_result['feature_source'] = 'graph_x'
        xgb_result['feature_dim'] = int(X.shape[1])
        xgb_result['results'] = run_sklearn_model('XGBoost/graph_x/' + variant, xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08, eval_metric='mlogloss', n_jobs=8, random_state=42), X, y, train_idx, test_idx)
    except Exception as e:
        xgb_result['reason'] = repr(e)
    save_json(os.path.join(variant_dir, 'xgboost_graph_x.json'), xgb_result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', default=DATASET_PATH)
    parser.add_argument('--indices-path', default=MODERATE_INDICES)
    parser.add_argument('--master-dataset', default=MASTER_DATASET)
    parser.add_argument('--llm-emb-npy', default=LLM_EMB_NPY)
    parser.add_argument('--llm-emb-json', default=LLM_EMB_JSON)
    parser.add_argument('--output-root', default=OUTPUT_ROOT)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--variants', default='original,one_hot_signal,llm_embedding')
    args = parser.parse_args()

    print('=' * 70)
    print('Moderate Baselines: original / one-hot signal / LLM embedding')
    print('=' * 70)
    data_list, y, train_idx, test_idx, moderate_meta = load_data(args)

    print('Building graph_x features...')
    graph_x = graph_x_matrix(data_list)
    print('Building PGDetector features...')
    pg = pgdetector_matrix(data_list)
    print('Building Ego-Graph WL features...')
    ego = wl_features(data_list)
    base_features = {'graph_x': graph_x, 'pgdetector': pg, 'ego_graph': ego}

    print('Building one-hot signal features from master dataset...')
    signal_X, signal_vocab = signal_matrix(data_list, args.master_dataset)
    print('Loading LLM embeddings...')
    llm_X, llm_meta = llm_embedding_matrix(data_list, args.llm_emb_npy, args.llm_emb_json)

    for variant in [v.strip() for v in args.variants.split(',') if v.strip()]:
        print('\n' + '=' * 70)
        print('Running variant:', variant)
        print('=' * 70)
        run_variant(args, variant, data_list, y, train_idx, test_idx, base_features, signal_X, signal_vocab, llm_X, llm_meta, moderate_meta)

    print('Done!')


if __name__ == '__main__':
    main()
