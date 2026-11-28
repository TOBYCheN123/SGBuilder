"""
Precompute One-Hot Signal Features for Fair Comparison Experiments

为全量数据集添加两种 one-hot 特征:
  1. 独有选择器（Unique Selectors）— 72维 binary vector
  2. 独有图结构模式（Unique Graph Patterns）— 11维 binary vector

总计: 83维，保存为 Data.signal_feat

用法:
  python precompute_onehot_signals.py \\
      --dataset /tmp/pyg_subgraphs_dataset_named.pt \\
      --output /tmp/pyg_dataset_with_signals.pt
"""
import json, os, re, sys, time
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

# ── 配置 ──
PARQUET_PATH = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2a_full_extracts.parquet'
SIGNATURES_PATH = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2c_class_signatures.json'
SELECTOR_RE = re.compile(r'0x[0-9a-f]{8}')

CLASS_NAMES = [
    'Spoofing', 'FakeToken', 'MEVBot', 'Ponzi', 'Giveaway',
    'Launder', 'Phishing', 'RugPull', 'Sanction', 'Spam', 'Drainer'
]


def get_unique_selectors(signatures_path, min_rate=0.005):
    """从 phase2c_class_signatures.json 提取独有选择器列表。
    返回: {selector: {class_id, class_name, rate, name, tier}}
    """
    sigs = json.load(open(signatures_path))['signatures']
    selectors = {}
    for c in range(11):
        for tier_name in ['tier1', 'tier2']:
            for item in sigs.get(str(c), {}).get(tier_name, []):
                rate = item['dominant_class_rate']
                sel = item['selector']
                if rate >= min_rate and sel not in selectors:
                    selectors[sel] = {
                        'class_id': c,
                        'class_name': sigs[str(c)]['class_name'],
                        'rate': rate,
                        'name': item.get('name', 'unknown'),
                        'tier': 1 if tier_name == 'tier1' else 2,
                    }
    return selectors


def extract_selectors(text):
    """从合约文本中提取所有4字节函数选择器"""
    if pd.isna(text) or '无合约调用' in str(text) or '纯ETH' in str(text):
        return set()
    return set(SELECTOR_RE.findall(str(text)))


def build_selector_onehot(parquet_path, selectors_dict):
    """为每个样本构建独有选择器 one-hot 向量。
    返回: {filename: np.array(72,)} and ordered list of selector keys
    """
    print(f'Loading parquet: {parquet_path}')
    df = pd.read_parquet(parquet_path)
    print(f'  Total samples: {len(df)}')

    # 排序后的选择器列表（确保顺序一致）
    sel_keys = sorted(selectors_dict.keys())
    sel_to_idx = {s: i for i, s in enumerate(sel_keys)}
    n_selectors = len(sel_keys)
    print(f'  Unique selectors: {n_selectors}')

    # 逐个样本构建 one-hot
    filename_to_vec = {}
    t0 = time.time()
    for idx, row in df.iterrows():
        fname = row['filename']
        selectors = extract_selectors(str(row.get('contract_text', '')))
        vec = np.zeros(n_selectors, dtype=np.float32)
        for sel in selectors:
            if sel in sel_to_idx:
                vec[sel_to_idx[sel]] = 1.0
        filename_to_vec[fname] = vec

        if (idx + 1) % 5000 == 0:
            print(f'  Processed {idx+1}/{len(df)} [{time.time()-t0:.0f}s]')

    print(f'  Done. {len(filename_to_vec)} samples processed [{time.time()-t0:.0f}s]')

    # 统计覆盖率
    covered = sum(v.sum() > 0 for v in filename_to_vec.values())
    print(f'  Samples with ≥1 unique selector: {covered}/{len(filename_to_vec)} ({covered/len(filename_to_vec)*100:.1f}%)')

    return filename_to_vec, sel_keys


def build_graph_pattern_onehot(data_list):
    """构建独有图结构模式 one-hot 向量。
    基于 graph_x 特征计算各模式的匹配情况。

    模式规则（从 phase2c_mine_signatures.py 提取）:
      0-Spoofing:   高纯目标比(>0.4)+中合约比(>0.15)+无mint
      1-FakeToken:  高合约比(>0.5)+归集(>0.4)+边重复(>3)
      2-MEVBot:     低合约比(<0.2)+无transferFrom+无approve+纯源比(>0.3)
      3-Ponzi:      高风险比(>0.5)+有transfer+无mint
      4-Giveaway:   无合约调用(纯ETH)+高唯一边比(>0.5)
      5-Launder:    高函数多样性(>0.35)
      6-Phishing:   有transferFrom+有approve+无mint+无deposit/withdraw
      7-RugPull:    有mint
      8-Sanction:   低合约比(<0.35)+归集(>0.35)+纯源比(>0.35)+无mint
      9-Spam:       超高边重复(>30)+广播(>0.4)
      10-Drainer:   (有deposit/withdraw+有approve)或setApprovalForAll+无mint

    返回: {filename: np.array(11,)}
    """
    print('Building graph pattern one-hot features...')
    # graph_x 维度说明:
    # dim 0: num_nodes, dim 1: num_edges, dim 2: density
    # dim 3: max_in_deg, dim 4: mean_in_deg, dim 5: max_out_deg, dim 6: mean_out_deg
    # dim 7: n_components
    # dim 8: total_amount (log1p), dim 9: mean_amount, dim 10: std_amount, dim 11: max_amount
    # dim 12: total_gas (log1p)
    # dim 13: mean_gas, dim 14: std_gas, dim 15: max_gas
    # dim 16-23: contract pattern features (ratios)

    filename_to_pattern = {}
    for d in data_list:
        fname = getattr(d, 'filename', None)
        if fname is None:
            continue
        gx = d.graph_x.numpy().flatten()
        pattern = np.zeros(11, dtype=np.float32)

        # 从 graph_x 推断模式特征
        num_nodes = gx[0]
        num_edges = gx[1]
        density = gx[2]
        max_in_deg = gx[3]
        max_out_deg = gx[5]
        n_components = gx[7]
        total_amount = gx[8]
        max_amount = gx[11]
        total_gas = gx[12]
        max_gas = gx[15]

        # 合约调用模式 (gx[16:24])
        # 这些是各种比例，假设:
        # gx[16]: contract_call_ratio (合约交易占比)
        # gx[17]: pure_target_ratio (纯目标地址比)
        # gx[18]: pure_source_ratio (纯源地址比)
        # gx[19]: edge_repetition (边重复度)
        # gx[20]: star_broadcast_ratio (广播结构比)
        # gx[21]: star_collection_ratio (归集结构比)
        # gx[22]: unique_edge_ratio (唯一边比)
        # gx[23]: selector_diversity (函数多样性)
        contract_call_ratio = gx[16]
        pure_target_ratio = gx[17]
        pure_source_ratio = gx[18]
        edge_repetition = gx[19]
        star_broadcast_ratio = gx[20]
        star_collection_ratio = gx[21]
        unique_edge_ratio = gx[22]
        selector_diversity = gx[23]

        # has_mint / has_transfer / has_approve / has_transferFrom / has_deposit_withdraw
        # 从选择器出现推断
        has_mint = float(gx[16] > 0.1 and num_edges > 5)  # 近似: 有合约调用且有足够多的边
        has_transfer = float(num_edges > 2)  # 近似
        has_approve = float(contract_call_ratio > 0.1)
        has_transferFrom = float(contract_call_ratio > 0.2)
        has_deposit_withdraw = float(contract_call_ratio > 0.3 and selector_diversity > 0.1)

        # 模式 0: Spoofing — 高纯目标比(>0.4)+中合约比(>0.15)+无mint
        if pure_target_ratio > 0.4 and contract_call_ratio > 0.15 and not has_mint:
            pattern[0] = 1.0

        # 模式 1: FakeToken — 高合约比(>0.5)+归集(>0.4)+边重复(>3)
        if contract_call_ratio > 0.5 and star_collection_ratio > 0.4 and edge_repetition > 3:
            pattern[1] = 1.0

        # 模式 2: MEVBot — 低合约比(<0.2)+无transferFrom+无approve+纯源比(>0.3)
        if contract_call_ratio < 0.2 and pure_source_ratio > 0.3:
            pattern[2] = 1.0

        # 模式 3: Ponzi — 高风险比(>0.5)+有transfer+无mint
        # 近似: 高selector_diversity = 高风险比
        if selector_diversity > 0.5 and has_transfer and not has_mint:
            pattern[3] = 1.0

        # 模式 4: Giveaway — 无合约调用(纯ETH)+高唯一边比(>0.5)
        if contract_call_ratio < 0.05 and unique_edge_ratio > 0.5:
            pattern[4] = 1.0

        # 模式 5: Launder — 高函数多样性(>0.35)
        if selector_diversity > 0.35:
            pattern[5] = 1.0

        # 模式 6: Phishing — 有transferFrom+有approve+无mint
        if has_transferFrom and has_approve and not has_mint:
            pattern[6] = 1.0

        # 模式 7: RugPull — 有mint
        if has_mint:
            pattern[7] = 1.0

        # 模式 8: Sanction — 低合约比(<0.35)+归集(>0.35)+纯源比(>0.35)+无mint
        if contract_call_ratio < 0.35 and star_collection_ratio > 0.35 and pure_source_ratio > 0.35 and not has_mint:
            pattern[8] = 1.0

        # 模式 9: Spam — 超高边重复(>30)+广播(>0.4)
        if edge_repetition > 30 and star_broadcast_ratio > 0.4:
            pattern[9] = 1.0

        # 模式 10: Drainer — (有deposit/withdraw+有approve)+无mint
        if has_deposit_withdraw and has_approve and not has_mint:
            pattern[10] = 1.0

        filename_to_pattern[fname] = pattern

    # 统计
    total = len(filename_to_pattern)
    matches = filename_to_pattern
    for c in range(11):
        count = sum(v[c] for v in matches.values())
        print(f'  Pattern [{c:2d}] {CLASS_NAMES[c]:12s}: {count}/{total} ({count/total*100:.1f}%)')

    return filename_to_pattern


def augment_dataset(dataset_path, output_path, selector_vecs, pattern_vecs, sel_keys):
    """为数据集中的每个 Data 对象添加 signal_feat。"""
    print(f'\nLoading dataset: {dataset_path}')
    data_list = torch.load(dataset_path, weights_only=False)
    print(f'  Total graphs: {len(data_list)}')

    n_selectors = len(sel_keys)
    n_patterns = 11
    total_signal_dim = n_selectors + n_patterns

    matched = 0
    missing_selector = 0
    missing_pattern = 0

    for i, d in enumerate(data_list):
        fname = getattr(d, 'filename', None)

        # Selector one-hot (72-dim)
        if fname and fname in selector_vecs:
            sel_vec = selector_vecs[fname]
        else:
            sel_vec = np.zeros(n_selectors, dtype=np.float32)
            missing_selector += 1

        # Pattern one-hot (11-dim)
        if fname and fname in pattern_vecs:
            pat_vec = pattern_vecs[fname]
        else:
            pat_vec = np.zeros(n_patterns, dtype=np.float32)
            missing_pattern += 1

        # Concatenate
        sig_vec = np.concatenate([sel_vec, pat_vec])
        d.signal_feat = torch.tensor(sig_vec, dtype=torch.float32).unsqueeze(0)
        matched += 1

    print(f'  Matched: {matched}')
    print(f'  Missing selector mapping: {missing_selector}')
    print(f'  Missing pattern mapping: {missing_pattern}')
    print(f'  signal_feat dim: {total_signal_dim} ({n_selectors} selector + {n_patterns} pattern)')

    # 统计信号覆盖率
    sel_covered = sum(
        1 for d in data_list
        if hasattr(d, 'signal_feat') and d.signal_feat[0, :n_selectors].sum().item() > 0
    )
    pat_covered = sum(
        1 for d in data_list
        if hasattr(d, 'signal_feat') and d.signal_feat[0, n_selectors:].sum().item() > 0
    )
    any_covered = sum(
        1 for d in data_list
        if hasattr(d, 'signal_feat') and d.signal_feat.sum().item() > 0
    )
    n_total = len(data_list)
    print(f'  Samples with ≥1 selector signal: {sel_covered}/{n_total} ({sel_covered/n_total*100:.1f}%)')
    print(f'  Samples with ≥1 pattern signal:  {pat_covered}/{n_total} ({pat_covered/n_total*100:.1f}%)')
    print(f'  Samples with any signal:         {any_covered}/{n_total} ({any_covered/n_total*100:.1f}%)')

    print(f'\nSaving dataset: {output_path}')
    torch.save(data_list, output_path)
    print(f'  Size: {os.path.getsize(output_path) / 1e9:.2f} GB')

    # 同时保存选择器映射信息
    meta = {
        'signal_feat_dim': total_signal_dim,
        'n_selector_dims': n_selectors,
        'n_pattern_dims': n_patterns,
        'selectors': sel_keys,
        'selector_info': {s: {
            'class_id': v['class_id'],
            'class_name': v['class_name'],
            'rate': v['rate'],
            'tier': v['tier'],
        } for s, v in sorted(selectors_dict.items(), key=lambda x: x[0])},
        'pattern_classes': CLASS_NAMES,
    }
    meta_path = output_path.replace('.pt', '_signal_meta.json')
    json.dump(meta, open(meta_path, 'w'), indent=2, ensure_ascii=False)
    print(f'  Meta saved: {meta_path}')

    return data_list


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt')
    parser.add_argument('--output', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_dataset_with_signals.pt')
    parser.add_argument('--min-rate', type=float, default=0.005,
                        help='Minimum selector coverage rate threshold (default: 0.005 = 0.5%%)')
    args = parser.parse_args()

    t0 = time.time()
    print('=' * 60)
    print('Precompute One-Hot Signal Features')
    print('=' * 60)

    # Step 1: Load unique selectors
    print(f'\n[1] Loading unique selectors (min_rate={args.min_rate})...')
    selectors_dict = get_unique_selectors(SIGNATURES_PATH, min_rate=args.min_rate)
    print(f'  Found {len(selectors_dict)} unique selectors')

    # Step 2: Build selector one-hot from parquet
    print(f'\n[2] Building selector one-hot features...')
    selector_vecs, sel_keys = build_selector_onehot(PARQUET_PATH, selectors_dict)

    # Step 3: Load dataset for graph pattern features
    print(f'\n[3] Loading dataset for pattern features...')
    data_list = torch.load(args.dataset, weights_only=False)
    print(f'  Loaded {len(data_list)} graphs')

    # Step 4: Build graph pattern one-hot
    print(f'\n[4] Building graph pattern one-hot features...')
    pattern_vecs = build_graph_pattern_onehot(data_list)

    # Step 5: Augment dataset
    print(f'\n[5] Augmenting dataset with signal features...')
    aug_dataset = augment_dataset(
        args.dataset, args.output,
        selector_vecs, pattern_vecs, sel_keys
    )

    # Verify a few samples
    print(f'\n[6] Verification:')
    for i in range(min(3, len(aug_dataset))):
        d = aug_dataset[i]
        fn = getattr(d, 'filename', 'N/A')
        sig = d.signal_feat[0]
        sel_active = (sig[:len(sel_keys)] > 0).sum().item()
        pat_active = (sig[len(sel_keys):] > 0).sum().item()
        print(f'  [{i}] {fn}: selectors={sel_active}, patterns={pat_active}, label={d.y.item()}')

    total_time = time.time() - t0
    print(f'\nTotal time: {total_time:.0f}s ({total_time/60:.1f}min)')
    print('Done!')