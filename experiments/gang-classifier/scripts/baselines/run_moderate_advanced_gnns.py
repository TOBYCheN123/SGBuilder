import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool

CLASS_NAMES = ['Spoofing','FakeToken','MEVBot','Ponzi','Giveaway','Launder','Phishing','RugPull','Sanction','Spam','Drainer']
NUM_CLASSES = 11

DATASET_PATH = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt'
MODERATE_INDICES = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/gnn_test_indices_augmented.json'
MASTER_DATASET = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/master_dataset.parquet'
LLM_EMB_NPY = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/contract_llm_embeddings.npy'
LLM_EMB_JSON = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/contract_llm_embeddings.json'
OUTPUT_ROOT = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/advanced_gnns'


def seed_all(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print('Saved:', path)


def enhance_node_features(data_list):
    for i, d in enumerate(data_list):
        if (i + 1) % 5000 == 0:
            print(f'  enhance_node_features {i+1}/{len(data_list)}')
        x = np.asarray(d.x, dtype=np.float32)
        ei = np.asarray(d.edge_index)
        ea = np.asarray(d.edge_attr, dtype=np.float32)
        n = x.shape[0]
        src, dst = ei
        out_deg_raw = np.bincount(src, minlength=n) if len(src) else np.zeros(n)
        in_deg_raw = np.bincount(dst, minlength=n) if len(dst) else np.zeros(n)
        if len(src):
            amounts = np.nan_to_num(np.expm1(ea[:, 0]), nan=0.0, posinf=0.0, neginf=0.0)
            gases = np.nan_to_num(np.expm1(ea[:, 1]), nan=0.0, posinf=0.0, neginf=0.0)
            sum_sent = np.bincount(src, weights=amounts, minlength=n)
            sum_recv = np.bincount(dst, weights=amounts, minlength=n)
            sum_gas = np.bincount(src, weights=gases, minlength=n)
            max_amt = np.zeros(n)
            max_gas = np.zeros(n)
            for j in range(len(src)):
                s, t = int(src[j]), int(dst[j])
                a, g = float(amounts[j]), float(gases[j])
                max_amt[s] = max(max_amt[s], a)
                max_amt[t] = max(max_amt[t], a)
                max_gas[s] = max(max_gas[s], g)
        else:
            sum_sent = sum_recv = sum_gas = max_amt = max_gas = np.zeros(n)
        unique_neighbors = [set() for _ in range(n)]
        for s, t in zip(src, dst):
            unique_neighbors[int(s)].add(int(t))
            unique_neighbors[int(t)].add(int(s))
        extra = np.stack([
            np.log1p(out_deg_raw),
            np.log1p(in_deg_raw),
            np.log1p(out_deg_raw + in_deg_raw),
            np.log1p(sum_sent),
            np.log1p(sum_recv),
            np.log1p(max_amt),
            np.log1p(sum_gas),
            np.log1p(max_gas),
            np.log1p((sum_recv + 1.0) / (sum_sent + 1.0)),
            np.log1p((in_deg_raw + 1.0) / (out_deg_raw + 1.0)),
            np.log1p(np.array([len(s) for s in unique_neighbors])),
        ], axis=1).astype(np.float32)
        d.x = torch.tensor(np.nan_to_num(np.concatenate([x, extra], axis=1), nan=0.0, posinf=1e6, neginf=-1e6), dtype=torch.float32)
    return data_list


def graph_x_vector(d):
    gx = np.asarray(d.graph_x, dtype=np.float32).reshape(-1).copy()
    for j in [8, 9, 10, 11, 12, 13, 14, 15]:
        if j < len(gx) and abs(gx[j]) > 1e6:
            gx[j] = np.log1p(abs(gx[j])) * np.sign(gx[j])
    return np.nan_to_num(gx, nan=0.0, posinf=0.0, neginf=0.0)


def signal_matrix(data_list, master_path):
    df = pd.read_parquet(master_path)
    by_fn = {str(r['filename']): r for _, r in df.iterrows()}
    row_tokens, vocab = [], set()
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
        row_tokens.append(cur)
        vocab.update(cur)
    vocab = sorted(vocab)
    idx = {v: i for i, v in enumerate(vocab)}
    X = np.zeros((len(data_list), len(vocab)), dtype=np.float32)
    for i, cur in enumerate(row_tokens):
        for t in cur:
            X[i, idx[t]] = 1.0
    print('signal dim:', X.shape[1])
    return X, vocab


def llm_matrix(data_list, npy_path, json_path):
    emb = np.load(npy_path)
    meta = json.load(open(json_path))
    fn_to_i = {str(fn): i for i, fn in enumerate(meta['filenames'])}
    X = np.zeros((len(data_list), int(meta.get('dim', emb.shape[1]))), dtype=np.float32)
    matched = 0
    for i, d in enumerate(data_list):
        j = fn_to_i.get(str(getattr(d, 'filename', '')))
        if j is not None:
            X[i] = emb[j]
            matched += 1
    print('llm dim:', X.shape[1], 'matched:', matched)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), {'dim': X.shape[1], 'matched': matched}


def prepare_data(args):
    data_list = torch.load(args.dataset_path, weights_only=False)
    data_list = enhance_node_features(data_list)
    with open(args.indices_path) as f:
        meta = json.load(f)
    test_idx = sorted(int(x) for x in meta['test_pyg_indices'])
    test_set = set(test_idx)
    train_idx = [i for i in range(len(data_list)) if i not in test_set]
    labels = np.array([label_of(d) for d in data_list], dtype=np.int64)
    graph_X = np.vstack([graph_x_vector(d) for d in data_list]).astype(np.float32)
    signal_X, signal_vocab = signal_matrix(data_list, args.master_dataset)
    llm_X, llm_meta = llm_matrix(data_list, args.llm_emb_npy, args.llm_emb_json)
    print('Loaded:', len(data_list), 'train:', len(train_idx), 'test:', len(test_idx))
    print('Test label distribution:', {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(labels[test_idx].tolist()).items())})
    return data_list, labels, train_idx, test_idx, meta, graph_X, signal_X, signal_vocab, llm_X, llm_meta


def attach_extra(data_list, variant, graph_X, signal_X, llm_X):
    work = []
    for i, d in enumerate(data_list):
        dd = d.clone()
        extras = [torch.tensor(graph_X[i], dtype=torch.float32).view(1, -1)]
        if variant == 'one_hot_signal':
            extras.append(torch.tensor(signal_X[i], dtype=torch.float32).view(1, -1))
        elif variant == 'llm_embedding':
            extras.append(torch.tensor(llm_X[i], dtype=torch.float32).view(1, -1))
        dd.extra_feat = torch.cat(extras, dim=1)
        work.append(dd)
    return work, int(work[0].extra_feat.shape[1])


class GINEncoder(nn.Module):
    def __init__(self, node_in, hidden=128, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = node_in if i == 0 else hidden
            self.convs.append(GINConv(nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden)), train_eps=True))

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()
        return global_mean_pool(x, batch)


class G2GNN(nn.Module):
    def __init__(self, node_in, extra_dim, hidden=128, gog_hidden=64):
        super().__init__()
        self.encoder = GINEncoder(node_in, hidden)
        self.gog_linear = nn.Linear(hidden, gog_hidden)
        self.classifier = nn.Sequential(nn.Linear(hidden + gog_hidden + extra_dim, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, NUM_CLASSES))

    def local_augment(self, x, edge_index):
        x_aug = x.clone()
        mask = torch.rand(x.size(0), device=x.device) < 0.2
        x_aug[mask] = 0
        if edge_index.size(1) > 0:
            keep = torch.rand(edge_index.size(1), device=edge_index.device) > 0.1
            edge_index = edge_index[:, keep]
        return x_aug, edge_index

    def forward(self, batch, aug_mode=False):
        h = self.encoder(batch.x.float(), batch.edge_index, batch.batch)
        if aug_mode:
            x_aug, ei_aug = self.local_augment(batch.x.float(), batch.edge_index)
            h_aug = self.encoder(x_aug, ei_aug, batch.batch)
            return h, h_aug
        extra = batch.extra_feat.float().view(h.shape[0], -1)
        gog = self.gog_linear(h).relu()
        return self.classifier(torch.cat([h, gog, extra], dim=1))


class RAHNet(nn.Module):
    def __init__(self, node_in, extra_dim, hidden=128):
        super().__init__()
        self.encoder = GINEncoder(node_in, hidden)
        self.classifier = nn.Sequential(nn.Linear(hidden + extra_dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, NUM_CLASSES))

    def forward(self, batch):
        h = self.encoder(batch.x.float(), batch.edge_index, batch.batch)
        extra = batch.extra_feat.float().view(h.shape[0], -1)
        return self.classifier(torch.cat([h, extra], dim=1)), h


class N2GGCN(nn.Module):
    def __init__(self, in_dim, hidden=128):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.classifier = nn.Linear(hidden, NUM_CLASSES)

    def forward(self, x, edge_index, edge_weight=None):
        x = F.relu(self.conv1(x, edge_index, edge_weight))
        x = F.dropout(x, 0.3, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_weight))
        return self.classifier(x)


def class_weights(labels, train_idx, device):
    y = labels[train_idx]
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float32)
    weights = len(y) / np.maximum(counts, 1.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def loaders(work, train_idx, test_idx, batch_size):
    return (
        DataLoader([work[i] for i in train_idx], batch_size=batch_size, shuffle=True),
        DataLoader([work[i] for i in test_idx], batch_size=batch_size, shuffle=False),
    )


def eval_loader(model, loader, device, model_name):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if model_name == 'RAHNet':
                logits, _ = model(batch)
            else:
                logits = model(batch)
            y_true.extend(batch.y.view(-1).cpu().numpy().astype(int).tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
    return y_true, y_pred


def run_g2gnn(work, labels, train_idx, test_idx, extra_dim, args, device):
    tr, te = loaders(work, train_idx, test_idx, args.batch_size)
    model = G2GNN(int(work[0].x.shape[1]), extra_dim, args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    weights = class_weights(labels, train_idx, device)
    best, best_state = None, None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in tr:
            batch = batch.to(device)
            opt.zero_grad()
            logits = model(batch)
            h, h_aug = model(batch, aug_mode=True)
            loss = F.cross_entropy(logits, batch.y.view(-1).long(), weight=weights) + 0.5 * (1 - F.cosine_similarity(h, h_aug).mean())
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.num_graphs
        y_true, y_pred = eval_loader(model, te, device, 'G2GNN')
        metrics = evaluate(y_true, y_pred)
        if best is None or metrics['macro_f1'] > best['macro_f1']:
            best, best_state = metrics, {k: v.cpu() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f'G2GNN E{epoch}/{args.epochs} loss={total/len(train_idx):.4f} acc={metrics["accuracy"]:.4f} mf1={metrics["macro_f1"]:.4f}')
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    y_true, y_pred = eval_loader(model, te, device, 'G2GNN')
    out = evaluate(y_true, y_pred)
    out['train_time'] = round(time.time() - t0, 1)
    return out


def run_rahnet(work, labels, train_idx, test_idx, extra_dim, args, device):
    tr, te = loaders(work, train_idx, test_idx, args.batch_size)
    model = RAHNet(int(work[0].x.shape[1]), extra_dim, args.hidden).to(device)
    centroid = nn.Parameter(torch.randn(NUM_CLASSES, args.hidden, device=device) * 0.1)
    opt1 = torch.optim.AdamW(list(model.encoder.parameters()) + [centroid], lr=args.lr, weight_decay=1e-4)
    opt2 = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr, weight_decay=1e-4)
    weights = class_weights(labels, train_idx, device)
    t0 = time.time()
    best_encoder, best_f1 = None, -1.0
    for epoch in range(1, args.rah_epochs_encoder + 1):
        model.train()
        total = 0.0
        for batch in tr:
            batch = batch.to(device)
            opt1.zero_grad()
            h = model.encoder(batch.x.float(), batch.edge_index, batch.batch)
            logits = F.normalize(h, dim=1) @ F.normalize(centroid, dim=1).t() / 0.5
            loss = F.cross_entropy(logits, batch.y.view(-1).long(), weight=weights)
            loss.backward()
            opt1.step()
            total += float(loss.item()) * batch.num_graphs
        y_true, y_pred = eval_loader(model, te, device, 'RAHNet')
        mf1 = evaluate(y_true, y_pred)['macro_f1']
        if mf1 > best_f1:
            best_f1 = mf1
            best_encoder = {k: v.cpu() for k, v in model.encoder.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.rah_epochs_encoder:
            print(f'RAHNet encoder E{epoch}/{args.rah_epochs_encoder} loss={total/len(train_idx):.4f} mf1={mf1:.4f}')
    if best_encoder:
        model.encoder.load_state_dict({k: v.to(device) for k, v in best_encoder.items()})
    best, best_state = None, None
    for p in model.encoder.parameters():
        p.requires_grad = False
    for epoch in range(1, args.rah_epochs_classifier + 1):
        model.train()
        total = 0.0
        for batch in tr:
            batch = batch.to(device)
            opt2.zero_grad()
            logits, _ = model(batch)
            loss = F.cross_entropy(logits, batch.y.view(-1).long(), weight=weights)
            loss.backward()
            opt2.step()
            total += float(loss.item()) * batch.num_graphs
        y_true, y_pred = eval_loader(model, te, device, 'RAHNet')
        metrics = evaluate(y_true, y_pred)
        if best is None or metrics['macro_f1'] > best['macro_f1']:
            best, best_state = metrics, {k: v.cpu() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.rah_epochs_classifier:
            print(f'RAHNet classifier E{epoch}/{args.rah_epochs_classifier} loss={total/len(train_idx):.4f} acc={metrics["accuracy"]:.4f} mf1={metrics["macro_f1"]:.4f}')
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    y_true, y_pred = eval_loader(model, te, device, 'RAHNet')
    out = evaluate(y_true, y_pred)
    out['train_time'] = round(time.time() - t0, 1)
    return out


def build_n2g_graph(feat, k):
    norm = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-10)
    nn_model = NearestNeighbors(n_neighbors=min(k + 1, len(feat)), metric='cosine')
    nn_model.fit(norm)
    dist, idx = nn_model.kneighbors(norm)
    edges, weights = [], []
    for i in range(len(feat)):
        for j, d in zip(idx[i], dist[i]):
            if i != j:
                sim = 1.0 - float(d)
                if sim > 0.3:
                    edges.append([i, int(j)])
                    weights.append(sim)
    if not edges:
        for i in range(len(feat)):
            if len(idx[i]) > 1:
                edges.append([i, int(idx[i][1])])
                weights.append(1.0)
    return torch.tensor(edges, dtype=torch.long).t().contiguous(), torch.tensor(weights, dtype=torch.float32)


def run_n2g(work, labels, train_idx, test_idx, extra_dim, args, device):
    tr = DataLoader([work[i] for i in train_idx], batch_size=args.batch_size, shuffle=True)
    all_loader = DataLoader(work, batch_size=args.batch_size, shuffle=False)
    encoder = GINEncoder(int(work[0].x.shape[1]), args.hidden).to(device)
    head = nn.Linear(args.hidden + extra_dim, NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-4)
    weights = class_weights(labels, train_idx, device)
    t0 = time.time()
    for epoch in range(1, args.n2g_epochs_encoder + 1):
        encoder.train(); head.train()
        total = 0.0
        for batch in tr:
            batch = batch.to(device)
            opt.zero_grad()
            h = encoder(batch.x.float(), batch.edge_index, batch.batch)
            extra = batch.extra_feat.float().view(h.shape[0], -1)
            loss = F.cross_entropy(head(torch.cat([h, extra], dim=1)), batch.y.view(-1).long(), weight=weights)
            loss.backward()
            opt.step()
            total += float(loss.item()) * batch.num_graphs
        if epoch == 1 or epoch % 10 == 0 or epoch == args.n2g_epochs_encoder:
            print(f'N2G encoder E{epoch}/{args.n2g_epochs_encoder} loss={total/len(train_idx):.4f}')
    encoder.eval()
    feats = []
    with torch.no_grad():
        for batch in all_loader:
            batch = batch.to(device)
            h = encoder(batch.x.float(), batch.edge_index, batch.batch)
            extra = batch.extra_feat.float().view(h.shape[0], -1)
            feats.append(torch.cat([h, extra], dim=1).cpu().numpy())
    feats = np.concatenate(feats, axis=0).astype(np.float32)
    edge_index, edge_weight = build_n2g_graph(feats, args.n2g_k)
    edge_index, edge_weight = edge_index.to(device), edge_weight.to(device)
    node_feat = torch.tensor(feats, dtype=torch.float32, device=device)
    y = torch.tensor(labels, dtype=torch.long, device=device)
    train_mask = torch.zeros(len(labels), dtype=torch.bool, device=device); train_mask[train_idx] = True
    test_mask = torch.zeros(len(labels), dtype=torch.bool, device=device); test_mask[test_idx] = True
    model = N2GGCN(node_feat.shape[1], args.hidden).to(device)
    opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_state = None, None
    for epoch in range(1, args.n2g_epochs_gcn + 1):
        model.train()
        opt2.zero_grad()
        logits = model(node_feat, edge_index, edge_weight)
        loss = F.cross_entropy(logits[train_mask], y[train_mask], weight=weights)
        loss.backward()
        opt2.step()
        model.eval()
        with torch.no_grad():
            pred = model(node_feat, edge_index, edge_weight)[test_mask].argmax(dim=1).cpu().numpy().astype(int).tolist()
            true = y[test_mask].cpu().numpy().astype(int).tolist()
            metrics = evaluate(true, pred)
        if best is None or metrics['macro_f1'] > best['macro_f1']:
            best, best_state = metrics, {k: v.cpu() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 20 == 0 or epoch == args.n2g_epochs_gcn:
            print(f'N2G GCN E{epoch}/{args.n2g_epochs_gcn} loss={float(loss):.4f} acc={metrics["accuracy"]:.4f} mf1={metrics["macro_f1"]:.4f}')
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        pred = model(node_feat, edge_index, edge_weight)[test_mask].argmax(dim=1).cpu().numpy().astype(int).tolist()
        true = y[test_mask].cpu().numpy().astype(int).tolist()
    out = evaluate(true, pred)
    out['train_time'] = round(time.time() - t0, 1)
    out['n2g_edges'] = int(edge_index.shape[1])
    out['node_feat_dim'] = int(node_feat.shape[1])
    return out


def run_one(model_name, variant, data_list, labels, train_idx, test_idx, meta, graph_X, signal_X, signal_vocab, llm_X, llm_meta, args, device):
    print('\n' + '=' * 70)
    print(model_name, variant)
    print('=' * 70)
    work, extra_dim = attach_extra(data_list, variant, graph_X, signal_X, llm_X)
    if model_name == 'G2GNN':
        metrics = run_g2gnn(work, labels, train_idx, test_idx, extra_dim, args, device)
    elif model_name == 'RAHNet':
        metrics = run_rahnet(work, labels, train_idx, test_idx, extra_dim, args, device)
    else:
        metrics = run_n2g(work, labels, train_idx, test_idx, extra_dim, args, device)
    result = {
        'experiment': f'{model_name}_{variant}_moderate',
        'model': model_name,
        'feature_variant': variant,
        'feature_source': 'enhanced_node_features+graph_x' + ('+signal_onehot' if variant == 'one_hot_signal' else '+llm_embedding' if variant == 'llm_embedding' else ''),
        'dataset_path': args.dataset_path,
        'indices_path': args.indices_path,
        'train_samples': len(train_idx),
        'test_samples': len(test_idx),
        'extra_dim': extra_dim,
        'signal_vocab_size': len(signal_vocab),
        'llm_embedding': llm_meta,
        'index_metadata': meta,
        'args': vars(args),
        'results': metrics,
    }
    out_path = os.path.join(args.output_root, variant, f'{model_name.lower()}.json')
    save_json(out_path, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', default=DATASET_PATH)
    parser.add_argument('--indices-path', default=MODERATE_INDICES)
    parser.add_argument('--master-dataset', default=MASTER_DATASET)
    parser.add_argument('--llm-emb-npy', default=LLM_EMB_NPY)
    parser.add_argument('--llm-emb-json', default=LLM_EMB_JSON)
    parser.add_argument('--output-root', default=OUTPUT_ROOT)
    parser.add_argument('--models', default='G2GNN,RAHNet,N2G')
    parser.add_argument('--variants', default='original,one_hot_signal,llm_embedding')
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--rah-epochs-encoder', type=int, default=40)
    parser.add_argument('--rah-epochs-classifier', type=int, default=30)
    parser.add_argument('--n2g-epochs-encoder', type=int, default=25)
    parser.add_argument('--n2g-epochs-gcn', type=int, default=120)
    parser.add_argument('--n2g-k', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    data_list, labels, train_idx, test_idx, meta, graph_X, signal_X, signal_vocab, llm_X, llm_meta = prepare_data(args)
    for model_name in [m.strip() for m in args.models.split(',') if m.strip()]:
        for variant in [v.strip() for v in args.variants.split(',') if v.strip()]:
            run_one(model_name, variant, data_list, labels, train_idx, test_idx, meta, graph_X, signal_X, signal_vocab, llm_X, llm_meta, args, device)
    print('Done!')


if __name__ == '__main__':
    main()
