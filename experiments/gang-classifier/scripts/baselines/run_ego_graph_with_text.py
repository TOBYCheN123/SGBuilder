"""
Ego-Graph Embedding + Contract Text TF-IDF 基线
在 Ego-Graph 的 WL 子树模式特征基础上拼接 contract text TF-IDF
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


def discretize_features(x, n_bins=5):
    if x.shape[0] == 0:
        return np.array([], dtype=int)
    labels = np.zeros(x.shape[0], dtype=int)
    for feat_idx in range(x.shape[1]):
        col = x[:, feat_idx]
        if col.std() < 1e-8:
            continue
        bins = np.percentile(col, np.linspace(0, 100, n_bins + 1))
        bins[-1] += 1e-6
        digitized = np.digitize(col, bins[:-1]) - 1
        labels = labels * n_bins + digitized
    return labels


def weisfeiler_lehman_coloring(labels, edge_index, n_iters=3):
    n_nodes = len(labels)
    current = labels.copy()
    all_patterns = [Counter(current)]
    for it in range(n_iters):
        new_labels = current.copy()
        src, dst = edge_index
        for v in range(n_nodes):
            neighbors = src[dst == v]
            if len(neighbors) > 0:
                neighbor_labels = tuple(sorted(current[neighbors]))
                new_labels[v] = hash((current[v], neighbor_labels)) % (2 ** 31)
        current = new_labels
        all_patterns.append(Counter(current))
    return all_patterns


def extract_wl_features(data_list, n_bins=5, wl_iters=2):
    print(f'Extracting WL features: n_bins={n_bins}, wl_iters={wl_iters}')
    all_pattern_sets = []
    for i, d in enumerate(data_list):
        if (i + 1) % 5000 == 0:
            print(f'  Processing {i+1}/{len(data_list)}...')
        x = d.x.numpy()
        edge_index = d.edge_index.numpy()
        node_labels = discretize_features(x, n_bins=n_bins)
        pattern_counts = weisfeiler_lehman_coloring(node_labels, edge_index, n_iters=wl_iters)
        merged = Counter()
        for pc in pattern_counts:
            merged += pc
        all_pattern_sets.append(merged)

    all_patterns = Counter()
    for ps in all_pattern_sets:
        all_patterns += ps
    top_patterns = [p for p, _ in all_patterns.most_common(5000)]
    print(f'  Total unique patterns: {len(all_patterns)}, using top {len(top_patterns)}')

    pattern_to_idx = {p: i for i, p in enumerate(top_patterns)}
    X = np.zeros((len(data_list), len(top_patterns)), dtype=np.float32)
    for i, ps in enumerate(all_pattern_sets):
        for p, c in ps.items():
            if p in pattern_to_idx:
                X[i, pattern_to_idx[p]] = c

    df = (X > 0).sum(axis=0)
    idf = np.log((len(data_list) + 1) / (df + 1)) + 1
    X = X * idf[np.newaxis, :]
    X = np.log1p(X)
    print(f'  Feature matrix: {X.shape}')
    return X


def load_contract_texts(parquet_path):
    print(f'Loading contract texts from: {parquet_path}')
    df = pd.read_parquet(parquet_path)
    fname_to_text = dict(zip(df['filename'], df['contract_text'].fillna('')))
    print(f'  Loaded {len(fname_to_text)} contract texts')
    return fname_to_text


def build_filename_index(data_list):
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
    parser.add_argument('--n-bins', type=int, default=5)
    parser.add_argument('--wl-iters', type=int, default=2)
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    print('=' * 60)
    print('Ego-Graph + Contract Text TF-IDF Baseline')
    print('=' * 60)

    # 1. Load PyG dataset
    data_list = load_dataset(args.dataset_path)
    labels = np.array([d.y.item() for d in data_list])

    # 2. Build filename → pyg_idx mapping
    idx_to_filename = build_filename_index(data_list)

    # 3. Load contract texts
    fname_to_text = load_contract_texts(args.parquet_path)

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

    # 5. Extract WL features
    t0 = time.time()
    X_wl = extract_wl_features(data_list, n_bins=args.n_bins, wl_iters=args.wl_iters)
    print(f'  WL extraction time: {time.time()-t0:.1f}s')

    # 6. Split
    test_indices_set = load_test_indices(args.indices_path)
    train_idx = [i for i in range(len(data_list)) if i not in test_indices_set]
    test_idx = sorted(test_indices_set)

    X_wl_train, X_wl_test = X_wl[train_idx], X_wl[test_idx]
    X_text_train = X_text[train_idx]
    X_text_test = X_text[test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]

    print(f'\nTrain: {len(train_idx)}, Test: {len(test_idx)}')

    # 7. Combine features
    X_train_combined = hstack([csr_matrix(X_wl_train), X_text_train])
    X_test_combined = hstack([csr_matrix(X_wl_test), X_text_test])
    print(f'  Combined: {X_train_combined.shape}')

    # 8. Train classifiers
    results = {}
    for name in ['RandomForest', 'XGBoost']:
        print(f'\n--- {name} ---')
        t1 = time.time()

        if name == 'RandomForest':
            clf = RandomForestClassifier(n_estimators=300, max_depth=20, n_jobs=8, random_state=42, class_weight='balanced')
            clf.fit(X_train_combined, y_train)
            y_pred = clf.predict(X_test_combined)
        elif name == 'XGBoost':
            import xgboost as xgb
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            clf = xgb.XGBClassifier(n_estimators=500, max_depth=8, learning_rate=0.1,
                                    subsample=0.8, colsample_bytree=0.8,
                                    eval_metric='mlogloss', random_state=42, n_jobs=8)
            clf.fit(X_train_combined, le.fit_transform(y_train))
            y_pred = le.inverse_transform(clf.predict(X_test_combined))

        metrics = evaluate(y_test.tolist(), y_pred.tolist())
        metrics['time'] = round(time.time() - t1, 1)
        print_summary(f'Ego-Graph+Text + {name}', metrics)
        results[name] = {**metrics, 'method': f'Ego-Graph+Text + {name}',
                        'n_features': X_train_combined.shape[1],
                        'feature_params': f'WL(n_bins={args.n_bins}, iters={args.wl_iters}) + TF-IDF({X_text.shape[1]})'}

    # 9. Save
    summary = {
        'experiment': 'ego_graph_with_contract_text',
        'description': 'Ego-Graph WL features + contract text TF-IDF',
        'dataset': args.dataset_path.split('/')[-1],
        'train_samples': len(train_idx),
        'test_samples': len(test_idx),
        'wl_params': {'n_bins': args.n_bins, 'wl_iters': args.wl_iters},
        'tfidf_features': X_text.shape[1],
        'results': results,
    }
    out_path = os.path.join(args.output_dir, 'ego_graph_with_text.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved: {out_path}')
    print('Done!')


if __name__ == '__main__':
    run()