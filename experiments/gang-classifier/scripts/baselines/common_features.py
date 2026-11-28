"""
增强节点特征模块: 为 GNN 类 baseline 添加结构性节点特征
原始节点特征 (16维) 中只有 dims 0-1 (入度/出度) 非零

添加的特征:
- 度特征: in_deg, out_deg, total_deg (log1p)
- 金额特征: sum_sent, sum_received, avg_amount, max_amount, min_amount (log1p)
- Gas 特征: avg_gas, max_gas, total_gas (log1p)
- 拓扑特征: clustering_coeff (局部聚集系数)
- 衍生特征: in_out_amount_ratio, in_out_deg_ratio, unique_neighbors
"""
import numpy as np
import torch


def extract_node_degrees(edge_index, n_nodes):
    """Extract degree features per node (transaction count, includes multi-edges)."""
    src, dst = edge_index
    out_deg = np.bincount(src, minlength=n_nodes)
    in_deg = np.bincount(dst, minlength=n_nodes)
    total_deg = out_deg + in_deg
    return np.log1p(out_deg), np.log1p(in_deg), np.log1p(total_deg)


def extract_amount_features(edge_index, edge_attr, n_nodes):
    """Extract amount/gas features per node (O(E) implementation).

    Returns tuple of log1p-transformed arrays:
    sum_sent, sum_recv, max_amt, min_amt, avg_amt, sum_gas, max_gas
    """
    src, dst = edge_index
    amounts = np.expm1(edge_attr[:, 0])
    gases = np.expm1(edge_attr[:, 1])

    sum_sent = np.bincount(src, weights=amounts, minlength=n_nodes)
    sum_recv = np.bincount(dst, weights=amounts, minlength=n_nodes)
    max_amt = np.zeros(n_nodes)
    min_amt = np.full(n_nodes, np.inf)
    sum_gas = np.bincount(src, weights=gases, minlength=n_nodes)
    max_gas = np.zeros(n_nodes)
    out_cnt = np.bincount(src, minlength=n_nodes)
    in_cnt = np.bincount(dst, minlength=n_nodes)

    for i in range(len(src)):
        a, g = amounts[i], gases[i]
        s, t = src[i], dst[i]
        if a > max_amt[s]: max_amt[s] = a
        if a > max_amt[t]: max_amt[t] = a
        if a < min_amt[s]: min_amt[s] = a
        if a < min_amt[t]: min_amt[t] = a
        if g > max_gas[s]: max_gas[s] = g

    min_amt = np.nan_to_num(min_amt, nan=0.0, posinf=0.0, neginf=0.0)
    avg_amt = np.divide(sum_sent, np.maximum(out_cnt, 1))
    return (np.log1p(sum_sent), np.log1p(sum_recv), np.log1p(max_amt),
            np.log1p(min_amt + 1), np.log1p(avg_amt + 1),
            np.log1p(sum_gas), np.log1p(max_gas))


def extract_ratio_features(edge_index, n_nodes, sum_sent_raw, sum_recv_raw):
    """Extract ratio and diversity features."""
    src, dst = edge_index
    out_deg_raw = np.bincount(src, minlength=n_nodes)
    in_deg_raw = np.bincount(dst, minlength=n_nodes)

    in_out_amt_ratio = np.divide(sum_recv_raw + 1, sum_sent_raw + 1)  # smooth ratio
    in_out_deg_ratio = np.divide(in_deg_raw + 1, out_deg_raw + 1)

    # Unique neighbors
    out_neighbors = [set() for _ in range(n_nodes)]
    in_neighbors = [set() for _ in range(n_nodes)]
    for i in range(len(src)):
        out_neighbors[src[i]].add(dst[i])
        in_neighbors[dst[i]].add(src[i])
    unique_total = np.array([len(out_neighbors[i] | in_neighbors[i]) for i in range(n_nodes)])

    return (np.log1p(in_out_amt_ratio), np.log1p(in_out_deg_ratio),
            np.log1p(unique_total))


def extract_clustering(edge_index, n_nodes, max_graph_nodes=2000):
    """Clustering coefficient per node. Skip large graphs for speed."""
    if n_nodes > max_graph_nodes:
        return np.zeros(n_nodes)

    adj = [set() for _ in range(n_nodes)]
    src, dst = edge_index
    for i in range(len(src)):
        adj[src[i]].add(dst[i])
        adj[dst[i]].add(src[i])

    coeffs = np.zeros(n_nodes)
    for v in range(n_nodes):
        neighbors = adj[v]
        k = len(neighbors)
        if k < 2:
            continue
        triangles = sum(1 for u in neighbors for w in neighbors if u < w and w in adj[u])
        coeffs[v] = 2 * triangles / (k * (k - 1))
    return coeffs


def enhance_node_features(data_list):
    """为全量数据集添加增强节点特征.

    返回新的 node feature 维度 (原有16 + 新增N).
    """
    print('Enhancing node features...')
    extra_dims = 0
    enhanced_list = []

    for i, d in enumerate(data_list):
        if (i + 1) % 5000 == 0:
            print(f'  Processing {i+1}/{len(data_list)}...')

        x = d.x.numpy()
        ei = d.edge_index.numpy()
        ea = d.edge_attr.numpy()
        n = x.shape[0]

        # Compute enhanced features
        out_deg, in_deg, total_deg = extract_node_degrees(ei, n)
        sum_sent, sum_recv, max_amt, min_amt, avg_amt, sum_gas, max_gas = extract_amount_features(ei, ea, n)
        in_out_amt_r, in_out_deg_r, unique_nbrs = extract_ratio_features(ei, n, sum_sent, sum_recv)
        clustering = extract_clustering(ei, n)

        # Stack features (15 total)
        extra = np.stack([
            out_deg, in_deg, total_deg,           # degree (3)
            sum_sent, sum_recv, max_amt, min_amt, avg_amt,  # amount (5)
            sum_gas, max_gas,                      # gas (2)
            in_out_amt_r, in_out_deg_r, unique_nbrs,  # ratio/diversity (3)
            clustering                             # topology (1)
        ], axis=1)

        extra_dims = extra.shape[1]
        x_enhanced = np.concatenate([x, extra], axis=1)
        x_enhanced = np.nan_to_num(x_enhanced, nan=0.0, posinf=1e6, neginf=-1e6)

        # Update in-place
        d.x = torch.tensor(x_enhanced, dtype=torch.float)
        enhanced_list.append(d)

    print(f'  Node features: {x.shape[1]} → {x.shape[1] + extra_dims}')
    return enhanced_list