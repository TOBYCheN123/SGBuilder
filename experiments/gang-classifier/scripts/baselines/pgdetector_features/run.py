"""
PGDetector 特征基线
基于 Liu et al. (IEEE TIFS 2024) 的以太坊钓鱼团伙检测特征工程

提取 3 层面特征:
1. 个体层面: 交易频率/金额/Gas/时间
2. 配对层面: 交易对称性/互惠性
3. 高阶模式: 三角形/星型/链式结构密度

用法:
  conda activate llm && python scripts/baselines/pgdetector_features/run.py
"""
import sys, os, json, argparse, time
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import *


def extract_individual_features(d):
    """个体层面: 节点统计特征."""
    x = d.x.numpy()
    ei = d.edge_index.numpy()
    ea = d.edge_attr.numpy()
    n_nodes = x.shape[0]
    n_edges = ei.shape[1]

    src, dst = ei
    out_deg = Counter(src)
    in_deg = Counter(dst)

    feats = {
        'n_nodes': n_nodes,
        'n_edges': n_edges,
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

    # Degree distribution features
    all_deg = [out_deg.get(i, 0) + in_deg.get(i, 0) for i in range(n_nodes)]
    if all_deg:
        deg_arr = np.array(all_deg)
        feats['gini_coeff'] = float(
            (2 * np.sum(np.sort(deg_arr) * np.arange(1, len(deg_arr) + 1))
             / (len(deg_arr) * np.sum(deg_arr)) - (len(deg_arr) + 1) / len(deg_arr))
            if np.sum(deg_arr) > 0 else 0
        )
        feats['skew_deg'] = float(abs(np.mean(deg_arr) - np.median(deg_arr)) / max(np.std(deg_arr), 1e-8))
    else:
        feats['gini_coeff'] = 0
        feats['skew_deg'] = 0

    return feats


def extract_pair_features(d):
    """配对层面: 交易对称性, 互惠性."""
    ei = d.edge_index.numpy()
    ea = d.edge_attr.numpy()
    n_edges = ei.shape[1]

    # 双向边比例 (互惠性)
    edge_set = set()
    symmetric_count = 0
    for i in range(n_edges):
        u, v = ei[0, i], ei[1, i]
        if (v, u) in edge_set:
            symmetric_count += 1
        edge_set.add((u, v))

    # 金额不对称性
    src, dst = ei
    out_amounts = {}
    in_amounts = {}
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
    """高阶模式: 三角形/星型/链式结构检测."""
    ei = d.edge_index.numpy()
    n_nodes = d.x.shape[0]
    n_edges = ei.shape[1]

    # 构建邻接表
    adj = {i: set() for i in range(n_nodes)}
    src, dst = ei
    for i in range(n_edges):
        adj[src[i]].add(dst[i])
        adj[dst[i]].add(src[i])

    # 三角形计数 (简单采样)
    triangle_count = 0
    max_tri = min(n_nodes, 200)  # 采样加速
    sampled_nodes = list(range(min(n_nodes, max_tri)))
    for u in sampled_nodes:
        for v in adj[u]:
            if v > u and v in adj:
                common = adj[u] & adj[v]
                triangle_count += len(common)
    triangle_count //= 2

    # 星型结构: 高度数节点数
    hub_threshold = max(5, n_edges / max(n_nodes, 1) * 2)
    hub_count = sum(1 for i in range(n_nodes) if len(adj[i]) >= hub_threshold)

    # 链式结构: 度=2 的节点数 (线性路径)
    chain_nodes = sum(1 for i in range(n_nodes) if len(adj[i]) == 2)

    # 孤立节点数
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
    """综合提取 PGDetector 3 层面特征."""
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

    # Convert to numpy array
    feature_names = list(all_feats[0].keys())
    X = np.array([[f[name] for name in feature_names] for f in all_feats], dtype=np.float32)

    # 处理 NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # 标准化
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1
    X = (X - mean) / std

    print(f'  Features: {X.shape}, dims: {len(feature_names)}')
    print(f'  Feature names: {feature_names}')
    return X, feature_names


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', type=str, default=REMOTE_DATASET)
    parser.add_argument('--indices-path', type=str, default=REMOTE_INDICES)
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    print('=' * 60)
    print('PGDetector Feature Baseline (Liu et al., TIFS 2024)')
    print('=' * 60)

    # 1. Load data
    data_list = load_dataset(args.dataset_path)
    labels = np.array([d.y.item() for d in data_list])

    # 2. Split
    test_indices_set = load_test_indices(args.indices_path)
    train_idx = [i for i in range(len(data_list)) if i not in test_indices_set]
    test_idx = sorted(test_indices_set)

    # 3. Extract features
    t0 = time.time()
    X_all, feat_names = extract_pgdetector_features(data_list)
    print(f'  Extraction time: {time.time()-t0:.1f}s')

    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]
    print(f'  Train: {X_train.shape}, Test: {X_test.shape}')

    # 4. Train classifiers
    results = {}

    for name in ['RandomForest', 'XGBoost', 'LogisticRegression']:
        print(f'\n--- {name} ---')
        t1 = time.time()

        if name == 'RandomForest':
            clf = RandomForestClassifier(n_estimators=300, max_depth=16, n_jobs=8, random_state=42)
            clf.fit(X_train, y_train)
        elif name == 'XGBoost':
            import xgboost as xgb
            clf = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.1,
                                    eval_metric='mlogloss', random_state=42, n_jobs=8)
            clf.fit(X_train, y_train)
        elif name == 'LogisticRegression':
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(max_iter=2000, multi_class='multinomial', C=1.0, random_state=42, n_jobs=8)
            clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        metrics = evaluate(y_test.tolist(), y_pred.tolist())
        metrics['time'] = round(time.time() - t1, 1)
        print_summary(f'PGDetector + {name}', metrics)
        results[name] = {**metrics, 'method': f'PGDetector Features + {name}', 'n_features': len(feat_names)}

    # 5. Save
    summary = {
        'experiment': 'baseline_pgdetector_features',
        'reference': 'Liu et al., TIFS 2024 (feature adaptation)',
        'dataset': args.dataset_path.split('/')[-1],
        'train_samples': len(train_idx),
        'test_samples': len(test_idx),
        'n_features': len(feat_names),
        'feature_names': feat_names,
        'results': results,
    }
    out_path = os.path.join(args.output_dir, 'pgdetector_features.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()