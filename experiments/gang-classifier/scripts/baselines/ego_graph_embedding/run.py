"""
Ego-Graph Embedding Baseline
基于 Xia et al. (IEEE TCAS-II 2022) 的以太坊钓鱼检测方法

核心步骤:
1. 属性重标节点 (Attribute-based Relabeling): 将节点连续特征离散化为标签
2. WL 子树模式提取: 运行 Weisfeiler-Lehman 着色, 统计模式频次
3. 图嵌入: Bag-of-WL-patterns 作为图特征
4. 分类器: XGBoost / RF / SVM

用法:
  conda activate llm && python scripts/baselines/ego_graph_embedding/run.py
"""
import sys, os, json, argparse, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import *


def discretize_features(x, n_bins=5):
    """将连续节点特征离散化为整数标签 (属性重标)."""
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
    """运行 WL 着色迭代, 返回每轮的模式计数."""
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
                # 使用字符串拼接作为新的颜色 (WL standard)
                new_labels[v] = hash((current[v], neighbor_labels)) % (2 ** 31)
        current = new_labels
        all_patterns.append(Counter(current))

    return all_patterns


def extract_wl_features(data_list, n_bins=5, wl_iters=2):
    """对全量图进行 WL 特征提取."""
    print(f'Extracting WL features: n_bins={n_bins}, wl_iters={wl_iters}')

    all_pattern_sets = []
    for i, d in enumerate(data_list):
        if (i + 1) % 5000 == 0:
            print(f'  Processing {i+1}/{len(data_list)}...')

        x = d.x.numpy()
        edge_index = d.edge_index.numpy()
        # Step 1: 属性重标
        node_labels = discretize_features(x, n_bins=n_bins)
        # Step 2: WL 着色
        pattern_counts = weisfeiler_lehman_coloring(node_labels, edge_index, n_iters=wl_iters)
        # 合并所有轮次的模式为一个字典
        merged = Counter()
        for pc in pattern_counts:
            merged += pc
        all_pattern_sets.append(merged)

    # Build vocabulary (top K patterns)
    all_patterns = Counter()
    for ps in all_pattern_sets:
        all_patterns += ps
    top_patterns = [p for p, _ in all_patterns.most_common(5000)]

    print(f'  Total unique patterns: {len(all_patterns)}, using top {len(top_patterns)}')

    # Build feature matrix
    pattern_to_idx = {p: i for i, p in enumerate(top_patterns)}
    X = np.zeros((len(data_list), len(top_patterns)), dtype=np.float32)
    for i, ps in enumerate(all_pattern_sets):
        for p, c in ps.items():
            if p in pattern_to_idx:
                X[i, pattern_to_idx[p]] = c

    # TF-IDF scaling
    df = (X > 0).sum(axis=0)
    idf = np.log((len(data_list) + 1) / (df + 1)) + 1
    X = X * idf[np.newaxis, :]

    # Log-transform counts
    X = np.log1p(X)

    print(f'  Feature matrix: {X.shape}')
    return X


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', type=str, default=REMOTE_DATASET)
    parser.add_argument('--indices-path', type=str, default=REMOTE_INDICES)
    parser.add_argument('--n-bins', type=int, default=5, help='离散化分箱数')
    parser.add_argument('--wl-iters', type=int, default=2, help='WL 迭代次数')
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    print('=' * 60)
    print('Ego-Graph Embedding Baseline (Xia et al. 2022)')
    print('=' * 60)

    # 1. 加载数据
    data_list = load_dataset(args.dataset_path)
    labels = [d.y.item() for d in data_list]

    # 2. 加载测试集索引
    test_indices_set = load_test_indices(args.indices_path)
    train_data, test_data = train_test_split(data_list, test_indices_set)

    train_idx = [i for i in range(len(data_list)) if i not in test_indices_set]
    test_idx = sorted(test_indices_set)

    # 3. 提取 WL 特征
    t0 = time.time()
    X_all = extract_wl_features(data_list, n_bins=args.n_bins, wl_iters=args.wl_iters)
    print(f'  Feature extraction time: {time.time()-t0:.1f}s')

    X_train = X_all[train_idx]
    X_test = X_all[test_idx]
    y_train = np.array([labels[i] for i in train_idx])
    y_test = np.array([labels[i] for i in test_idx])

    print(f'  X_train: {X_train.shape}, X_test: {X_test.shape}')

    # 4. 训练分类器
    results = {}
    classifiers = {
        'RandomForest': RandomForestClassifier(n_estimators=300, max_depth=20, n_jobs=8, random_state=42),
        'XGBoost': None,
    }

    for name, clf in classifiers.items():
        print(f'\n--- {name} ---')
        t1 = time.time()

        if name == 'XGBoost':
            import xgboost as xgb
            clf = xgb.XGBClassifier(
                n_estimators=500, max_depth=8, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric='mlogloss', random_state=42, n_jobs=8
            )
            clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        else:
            clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        metrics = evaluate(y_test.tolist(), y_pred.tolist())
        metrics['time'] = round(time.time() - t1, 1)
        print_summary(f'Ego-Graph + {name}', metrics)
        results[name] = {
            'method': f'Ego-Graph Embedding + {name}',
            'features': f'WL(n_bins={args.n_bins}, iters={args.wl_iters}, dim={X_train.shape[1]})',
            **metrics,
        }

    # 5. 保存
    summary = {
        'experiment': 'baseline_ego_graph_embedding',
        'reference': 'Xia et al., TCAS-II 2022',
        'dataset': args.dataset_path.split('/')[-1],
        'train_samples': len(train_idx),
        'test_samples': len(test_idx),
        'feature_params': {'n_bins': args.n_bins, 'wl_iters': args.wl_iters},
        'results': results,
    }
    out_path = os.path.join(args.output_dir, 'ego_graph_embedding.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()