"""
PGDetector 特征 + Contract Text TF-IDF 基线
在 PGDetector 的 22 维图拓扑特征基础上拼接 contract text TF-IDF
"""
import sys, os, json, argparse, time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/baselines/
from common import *

# PGDetector feature functions (copied from pgdetector_features/run.py)
def extract_individual_features(d):
    x = d.x.numpy()
    ei = d.edge_index.numpy()
    ea = d.edge_attr.numpy()
    n_nodes = x.shape[0]
    n_edges = ei.shape[1]
    src, dst = ei
    out_deg = Counter(src)
    in_deg = Counter(dst)
    feats = {
        'n_nodes': n_nodes, 'n_edges': n_edges,
        'density': 2 * n_edges / max(n_nodes * (n_nodes - 1), 1),
        'avg_deg': (n_edges * 2) / max(n_nodes, 1),
        'max_out_deg': max(out_deg.values()) if out_deg else 0,
        'max_in_deg': max(in_deg.values()) if in_deg else 0,
        'deg_std': np.std(list(out_deg.values()) + list(in_deg.values())) if n_nodes > 0 else 0,
        'avg_amount': float(ea[:, 0].mean()) if n_edges > 0 else 0,
        'std_amount': float(ea[:, 0].std()) if n_edges > 0 else 0,
        'avg_gas': float(ea[:, 1].mean()) if n_edges > 0 else 0,
        'std_gas': float(ea[:, 1].std()) if n_edges > 0 else 0,
        'n_unique_amounts': len(set(ea[:, 0].round(4))) if n_edges > 0 else 0,
    }
    all_deg = [out_deg.get(i, 0) + in_deg.get(i, 0) for i in range(n_nodes)]
    if all_deg:
        deg_arr = np.array(all_deg)
        feats['gini_coeff'] = float(
            (2 * np.sum(np.sort(deg_arr) * np.arange(1, len(deg_arr) + 1))
             / (len(deg_arr) * np.sum(deg_arr)) - (len(deg_arr) + 1) / len(deg_arr))
            if np.sum(deg_arr) > 0 else 0)
        feats['skew_deg'] = float(abs(np.mean(deg_arr) - np.median(deg_arr)) / max(np.std(deg_arr), 1e-8))
    else:
        feats['gini_coeff'] = 0
        feats['skew_deg'] = 0
    return feats

def extract_pair_features(d):
    ei = d.edge_index.numpy()
    ea = d.edge_attr.numpy()
    n_edges = ei.shape[1]
    edge_set = set()
    symmetric_count = 0
    for i in range(n_edges):
        u, v = ei[0, i], ei[1, i]
        if (v, u) in edge_set:
            symmetric_count += 1
        edge_set.add((u, v))
    src, dst = ei
    out_amounts, in_amounts = {}, {}
    for i in range(n_edges):
        u, v, amt = src[i], dst[i], ea[i, 0]
        out_amounts[u] = out_amounts.get(u, 0) + np.expm1(amt)
        in_amounts[v] = in_amounts.get(v, 0) + np.expm1(amt)
    asymmetry = 0
    for node in set(list(src) + list(dst)):
        out_a = out_amounts.get(node, 0)
        in_a = in_amounts.get(node, 0)
        if out_a + in_a > 0:
            asymmetry += abs(out_a - in_a) / (out_a + in_a)
    n_unique = len(set(list(src) + list(dst)))
    asymmetry = asymmetry / max(n_unique, 1)
    return {
        'symmetric_ratio': symmetric_count / max(n_edges, 1),
        'amount_asymmetry': float(asymmetry),
        'n_unique_edges': len(edge_set),
        'edge_repeat_ratio': 1 - len(edge_set) / max(n_edges, 1),
    }

def extract_highorder_features(d):
    ei = d.edge_index.numpy()
    n_nodes = d.x.shape[0]
    n_edges = ei.shape[1]
    adj = {i: set() for i in range(n_nodes)}
    src, dst = ei
    for i in range(n_edges):
        adj[src[i]].add(dst[i])
        adj[dst[i]].add(src[i])
    triangle_count = 0
    max_tri = min(n_nodes, 200)
    sampled_nodes = list(range(min(n_nodes, max_tri)))
    for u in sampled_nodes:
        for v in adj[u]:
            if v > u and v in adj:
                common = adj[u] & adj[v]
                triangle_count += len(common)
    triangle_count //= 2
    hub_threshold = max(5, n_edges / max(n_nodes, 1) * 2)
    hub_count = sum(1 for i in range(n_nodes) if len(adj[i]) >= hub_threshold)
    chain_nodes = sum(1 for i in range(n_nodes) if len(adj[i]) == 2)
    isolated = sum(1 for i in range(n_nodes) if len(adj[i]) == 0)
    return {
        'triangle_count': triangle_count,
        'triangle_density': triangle_count / max(n_nodes, 1),
        'hub_count': hub_count,
        'hub_ratio': hub_count / max(n_nodes, 1),
        'chain_nodes': chain_nodes,
        'chain_ratio': chain_nodes / max(n_nodes, 1),
        'isolated_ratio': isolated / max(n_nodes, 1),
    }

def extract_pgdetector_features(data_list):
    print('Extracting PGDetector 3-level features...')
    n = len(data_list)
    all_feats = []
    for i, d in enumerate(data_list):
        if (i + 1) % 5000 == 0:
            print(f'  Processing {i+1}/{n}...')
        indiv = extract_individual_features(d)
        pair = extract_pair_features(d)
        high = extract_highorder_features(d)
        combined = {**indiv, **pair, **high}
        all_feats.append(combined)
    feature_names = list(all_feats[0].keys())
    X = np.array([[f[name] for name in feature_names] for f in all_feats], dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1e-8] = 1
    X = (X - mean) / std
    print(f'  Features: {X.shape}, dims: {len(feature_names)}')
    return X, feature_names


def load_contract_texts(parquet_path):
    """Load parquet and build filename → contract_text mapping."""
    print(f'Loading contract texts from: {parquet_path}')
    df = pd.read_parquet(parquet_path)
    fname_to_text = dict(zip(df['filename'], df['contract_text'].fillna('')))
    print(f'  Loaded {len(fname_to_text)} contract texts')
    return fname_to_text, df


def build_filename_index(data_list):
    """Build pyg_idx → filename mapping from Data.filename."""
    idx_to_filename = {}
    for i, d in enumerate(data_list):
        fn = getattr(d, 'filename', None)
        if fn is not None:
            idx_to_filename[i] = fn
    print(f'  Built filename index for {len(idx_to_filename)}/{len(data_list)} samples')
    return idx_to_filename


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', type=str, default=REMOTE_DATASET)
    parser.add_argument('--indices-path', type=str, default=REMOTE_INDICES)
    parser.add_argument('--parquet-path', type=str,
                        default='/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2a_full_extracts.parquet')
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    print('=' * 60)
    print('PGDetector + Contract Text TF-IDF Baseline')
    print('=' * 60)

    # 1. Load PyG dataset
    data_list = load_dataset(args.dataset_path)
    labels = np.array([d.y.item() for d in data_list])

    # 2. Build filename → pyg_idx mapping
    idx_to_filename = build_filename_index(data_list)

    # 3. Load contract texts
    fname_to_text, text_df = load_contract_texts(args.parquet_path)

    # 4. Build text matrix aligned with PyG indices
    print('\nBuilding contract text matrix aligned with PyG indices...')
    texts_in_order = []
    missing = 0
    for i in range(len(data_list)):
        fn = idx_to_filename.get(i)
        if fn and fn in fname_to_text:
            texts_in_order.append(fname_to_text[fn])
        else:
            texts_in_order.append('')
            missing += 1
    if missing > 0:
        print(f'  Warning: {missing} samples missing contract text')

    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    X_text = vec.fit_transform(texts_in_order)
    print(f'  TF-IDF matrix: {X_text.shape}')

    # 5. Extract PGDetector features
    t0 = time.time()
    X_pgd, feat_names = extract_pgdetector_features(data_list)
    print(f'  PGDetector extraction time: {time.time()-t0:.1f}s')

    # 6. Split
    test_indices_set = load_test_indices(args.indices_path)
    train_idx = [i for i in range(len(data_list)) if i not in test_indices_set]
    test_idx = sorted(test_indices_set)

    X_pgd_train, X_pgd_test = X_pgd[train_idx], X_pgd[test_idx]
    X_text_train = X_text[train_idx]
    X_text_test = X_text[test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]

    print(f'\nTrain: {len(train_idx)}, Test: {len(test_idx)}')
    print(f'  PGDetector: {X_pgd_train.shape}, Text: {X_text_train.shape}')

    # 7. Combine features
    X_train_combined = hstack([csr_matrix(X_pgd_train), X_text_train])
    X_test_combined = hstack([csr_matrix(X_pgd_test), X_text_test])
    print(f'  Combined: {X_train_combined.shape}')

    # 8. Train classifiers
    results = {}
    for name in ['RandomForest', 'XGBoost', 'LogisticRegression']:
        print(f'\n--- {name} ---')
        t1 = time.time()

        if name == 'RandomForest':
            clf = RandomForestClassifier(n_estimators=300, max_depth=16, n_jobs=8, random_state=42, class_weight='balanced')
            clf.fit(X_train_combined, y_train)
        elif name == 'XGBoost':
            import xgboost as xgb
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            clf = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.1,
                                    eval_metric='mlogloss', random_state=42, n_jobs=8)
            clf.fit(X_train_combined, le.fit_transform(y_train))
            y_pred = le.inverse_transform(clf.predict(X_test_combined))
            metrics = evaluate(y_test.tolist(), y_pred.tolist())
            metrics['time'] = round(time.time() - t1, 1)
            print_summary(f'PGDetector+Text + {name}', metrics)
            results[name] = {**metrics, 'method': f'PGDetector+Text + {name}',
                            'n_features': X_train_combined.shape[1]}
            continue
        elif name == 'LogisticRegression':
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(max_iter=2000, multi_class='multinomial', C=1.0, random_state=42, n_jobs=8)
            clf.fit(X_train_combined, y_train)

        y_pred = clf.predict(X_test_combined)
        metrics = evaluate(y_test.tolist(), y_pred.tolist())
        metrics['time'] = round(time.time() - t1, 1)
        print_summary(f'PGDetector+Text + {name}', metrics)
        results[name] = {**metrics, 'method': f'PGDetector+Text + {name}',
                        'n_features': X_train_combined.shape[1]}

    # 9. Save
    summary = {
        'experiment': 'pgdetector_with_contract_text',
        'description': 'PGDetector 22 graph features + contract text TF-IDF',
        'dataset': args.dataset_path.split('/')[-1],
        'train_samples': len(train_idx),
        'test_samples': len(test_idx),
        'pgdetector_features': len(feat_names),
        'tfidf_features': X_text.shape[1],
        'results': results,
    }
    out_path = os.path.join(args.output_dir, 'pgdetector_with_text.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved: {out_path}')
    print('Done!')


if __name__ == '__main__':
    run()