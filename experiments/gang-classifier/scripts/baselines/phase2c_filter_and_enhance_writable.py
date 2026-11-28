"""
Phase 2c Step 2+3: 全量保留样本 + 增强文本标注.

流程:
1. 加载 phase2c_class_signatures.json 和 cleaned parquet
2. 对每个样本检查是否含有其类别的独有信号
3. 保留所有样本；未命中规则的样本写入显式无信号文本
4. 在 contract_text 中追加结构化信号标注
5. 输出: phase2c_enhanced_texts_full.parquet

用法:
  python3 scripts/phase2c_filter_and_enhance.py
"""
import json, os, re, sys
import numpy as np
import pandas as pd
from collections import defaultdict

sys.path.insert(0, '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier')

REMOTE_BASE = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier'
INPUT_DIR = os.path.join(REMOTE_BASE, 'phase2_output')
OUTPUT_DIR = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/phase2_full'

CLASS_SHORT = ['Spoofing','FakeToken','MEVBot','Ponzi','Giveaway',
               'Launder','Phishing','RugPull','Sanction','Spam','Drainer']

SELECTOR_RE = re.compile(r'0x[0-9a-f]{8}')

KNOWN = {
    '0xa9059cbb': 'transfer', '0x23b872dd': 'transferFrom', '0x095ea7b3': 'approve',
    '0xa22cb465': 'setApprovalForAll', '0x0e5c50dc': 'approveMAX', '0x40c10f19': 'mint',
    '0xab834bab': 'atomicMatch', '0x15dacbea': 'approveMAX2', '0x2d8bf0c5': 'drainer_sig',
    '0xe19c2253': 'batchTransfer', '0xb645048a': 'setWhitelist',
    '0xa32fe0a1': 'toPMM', '0x13d98d13': 'sanction_sig2',
    '0x5266c492': 'mevbot_sig3', '0x12514bba': 'spoofing_unique',
    '0xe7acab24': 'fulfillAdvancedOrder',
    '0xc9c65396': 'phishing_sig', '0xded9382a': 'phishing_sig2',
    '0x0752881a': 'sanction_sig3', '0xe2d73ccd': 'mevbot_sig4',
    '0xe26d7a70': 'mevbot_sig5', '0x55f804b3': 'rugpull_sig3',
    '0xa8a41c70': 'rugpull_sig4', '0x0c7ef932': 'drainer_sig4',
    '0x624fbfdc': 'sanction_sig5', '0x28090abb': 'sanction_sig6',
    '0x3c18d318': 'sanction_sig7', '0x5ae401dc': 'sanction_sig',
    '0x6b3ec416': 'mevbot_sig', '0xf09a4016': 'mevbot_sig2',
}


def extract_selectors(text):
    if pd.isna(text) or '无合约调用' in str(text) or '纯ETH' in str(text):
        return []
    return SELECTOR_RE.findall(str(text))


def build_signal_lookup(signatures):
    """
    从 signatures JSON 构建快速查找:
    - selector_to_class: selector -> [(class_id, tier, rate)]
    - class_signals: class_id -> [(selector, tier, rate)]
    """
    selector_to_class = defaultdict(list)
    class_signals = defaultdict(list)

    for c_str, sig in signatures.items():
        c = int(c_str)
        for tier_name in ['tier1', 'tier2', 'tier3']:
            tier_num = {'tier1': 1, 'tier2': 2, 'tier3': 3}[tier_name]
            for item in sig.get(tier_name, []):
                sel = item['selector']
                rate = item['dominant_class_rate']
                selector_to_class[sel].append((c, tier_num, rate))
                class_signals[c].append((sel, tier_num, rate, item.get('name', 'unknown')))

    return dict(selector_to_class), dict(class_signals)


def check_sample_signals(selectors, sample_class, selector_to_class, class_signals):
    """
    检查样本是否含有其类别的信号.
    返回: (has_signal, matched_signal_name, tier, conflicting_signals)
    """
    matched = None
    matched_tier = 99
    conflicting = []

    # 检查每个选择器
    for sel in set(selectors):
        if sel in selector_to_class:
            for c, tier, rate in selector_to_class[sel]:
                if c == sample_class:
                    if tier < matched_tier:
                        matched = (sel, tier, rate)
                        matched_tier = tier
                else:
                    if tier <= 2:  # 只有Tier1/Tier2的其他类信号算冲突
                        name = KNOWN.get(sel, sel)
                        conflicting.append((c, CLASS_SHORT[c], tier, sel, name))

    return matched, conflicting


def signal_for_class(sample_class, selectors, row):
    """返回给特定类的综合信号信息: (signal_str, tier)"""
    tier_map = {'tier1': 1, 'tier2': 2, 'tier3': 3, 'pattern': 4}

    # Tier1: 独有选择器
    for sel in set(selectors):
        sel_lower = sel.lower()
        if sample_class == 0 and sel_lower == '0x12514bba':
            return (sel, 1, 'Tier1')
        if sample_class == 2 and sel_lower in ('0xe2d73ccd', '0xe26d7a70', '0x5266c492'):
            return (sel, 2 if sel_lower == '0x5266c492' else 1, 'Tier1' if sel_lower != '0x5266c492' else 'Tier2')
        if sample_class == 6 and sel_lower in ('0xc9c65396', '0xded9382a', '0x791ac947', '0xf2fde38b', '0xf305d719', '0x70a08231', '0xf6303ef5', '0x3aeac4e1', '0x9c68d1e4'):
            return (sel, 1, 'Tier1')
        # +更多已知phishing独有选择器
        if sample_class == 7 and sel_lower == '0xab834bab':
            return (sel, 1, 'Tier1')
        if sample_class == 7 and sel_lower in ('0x55f804b3', '0xa8a41c70'):
            return (sel, 1, 'Tier1')
        if sample_class == 8 and sel_lower in ('0x0752881a', '0x624fbfdc', '0x28090abb', '0x3c18d318', '0x13d98d13'):
            return (sel, 2 if sel_lower == '0x13d98d13' else 1, 'Tier2' if sel_lower == '0x13d98d13' else 'Tier1')
        if sample_class == 9 and sel_lower in ('0xb645048a', '0xe19c2253'):
            return (sel, 1, 'Tier1')
        if sample_class == 10 and sel_lower in ('0xe7acab24', '0x15dacbea', '0x2d8bf0c5', '0x0c7ef932'):
            return (sel, 1, 'Tier1')

    # Tier2: 强占优选择器
    for sel in set(selectors):
        sel_lower = sel.lower()
        if sample_class == 3 and sel_lower == '0xa32fe0a1':
            return (sel, 2, 'Tier2')

    # Pattern-based (for classes without selectors)
    cc_ratio = float(row.get('contract_call_ratio', 0))
    has_tf = bool(row.get('has_transferFrom', False))
    has_app = bool(row.get('has_approve', False))
    has_mint = bool(row.get('has_mint', False))
    has_dep = bool(row.get('has_deposit_withdraw', False))
    has_trans = bool(row.get('has_transfer', False))
    hrisk = float(row.get('high_risk_selector_ratio', 0))
    sel_div = float(row.get('selector_diversity', 0))
    sbr = float(row.get('star_broadcast_ratio', 0))
    scr = float(row.get('star_collection_ratio', 0))
    uer = float(row.get('unique_edge_ratio', 0))
    erep = float(row.get('edge_repetition', 0))
    psr = float(row.get('pure_source_ratio', 0))
    ptr = float(row.get('pure_target_ratio', 0))

    if sample_class == 0:  # Spoofing: pattern fallback
        if ptr > 0.4 and cc_ratio > 0.15 and not has_mint:
            return ('pattern:spoofing_high_pure_target', 4, 'Pattern')
    elif sample_class == 1:  # FakeToken: pattern
        if cc_ratio > 0.5 and scr > 0.4 and erep > 3:
            return ('pattern:faketoken_high_contract+collection', 4, 'Pattern')
    elif sample_class == 2:  # MEVBot: pattern fallback
        if cc_ratio < 0.2 and not has_tf and not has_app and psr > 0.3:
            return ('pattern:mevbot_low_contract+pure_source', 4, 'Pattern')
    elif sample_class == 3:  # Ponzi: pattern
        if hrisk > 0.5 and has_trans and not has_mint:
            return ('pattern:ponzi_high_risk+transfer', 4, 'Pattern')
    elif sample_class == 4:  # Giveaway: pure ETH
        if cc_ratio < 0.05 and uer > 0.5:
            return ('pattern:giveaway_pure_eth', 4, 'Pattern')
    elif sample_class == 5:  # Launder: diversity
        if sel_div > 0.35:
            return ('pattern:launder_high_diversity', 4, 'Pattern')
    elif sample_class == 6:  # Phishing: transferFrom+approve
        if has_tf and has_app and not has_mint and not has_dep:
            return ('pattern:phishing_transferFrom+approve', 4, 'Pattern')
    elif sample_class == 7:  # RugPull: mint
        if has_mint:
            return ('pattern:rugpull_mint', 4, 'Pattern')
    elif sample_class == 8:  # Sanction
        if cc_ratio < 0.35 and scr > 0.35 and psr > 0.35 and not has_mint:
            return ('pattern:sanction_low_contract+collection', 4, 'Pattern')
    elif sample_class == 9:  # Spam: pattern fallback
        if erep > 30 and sbr > 0.4:
            return ('pattern:spam_extreme_repetition', 4, 'Pattern')
    elif sample_class == 10:  # Drainer: pattern fallback
        if (has_dep and has_app) or not has_mint:
            # check setApprovalForAll in text
            ct = str(row.get('contract_text', ''))
            if 'setApprovalForAll' in ct:
                return ('pattern:drainer_setApprovalForAll', 4, 'Pattern')

    return (None, 99, None)


def get_selector_name(sel):
    return KNOWN.get(sel.lower(), 'unknown')


def build_signal_annotation(matched_signal, tier, tier_name, selectors, sample_class, row):
    """构建信号标注文本块."""
    lines = []

    if tier <= 3:
        sel = matched_signal
        sel_name = get_selector_name(sel)
        rate_info = ''
        if tier == 1:
            lines.append(f'【独有选择器】{sel}({sel_name}) — 该函数选择器仅出现在{CLASS_SHORT[sample_class]}类中, 是强判别信号')
        elif tier == 2:
            lines.append(f'【强占优选择器】{sel}({sel_name}) — 该函数选择器>80%集中在{CLASS_SHORT[sample_class]}类')
        else:
            lines.append(f'【区分选择器】{sel}({sel_name}) — 在{CLASS_SHORT[sample_class]}类中高频出现')
    else:
        # Pattern-based annotation
        pattern_descriptions = {
            'pattern:spoofing_high_pure_target': '纯目标节点占比高(>40%)+中合约比+无mint',
            'pattern:faketoken_high_contract+collection': '高合约调用(>50%)+高归集度(>40%)+边重复(>3)',
            'pattern:mevbot_low_contract+pure_source': '低合约调用(<20%)+无transferFrom+无approve',
            'pattern:ponzi_high_risk+transfer': '高风险函数占比高(>50%)+有transfer',
            'pattern:giveaway_pure_eth': '纯ETH转账+无合约调用+高唯一边比',
            'pattern:launder_high_diversity': '极高函数多样性(>35%唯一选择器)',
            'pattern:phishing_transferFrom+approve': '同时存在transferFrom+approve+无mint',
            'pattern:rugpull_mint': '包含mint(增发函数)',
            'pattern:sanction_low_contract+collection': '低合约比+高归集度+高纯源比',
            'pattern:spam_extreme_repetition': '超高边重复(>30x)+广播结构',
            'pattern:drainer_setApprovalForAll': '包含setApprovalForAll(批量授权)',
        }
        desc = pattern_descriptions.get(matched_signal, matched_signal)
        lines.append(f'【模式匹配】{desc} → {CLASS_SHORT[sample_class]}类典型模式')

    # 排除线索
    cc_ratio = float(row.get('contract_call_ratio', 0))
    has_tf = bool(row.get('has_transferFrom', False))
    has_app = bool(row.get('has_approve', False))
    has_mint = bool(row.get('has_mint', False))
    has_dep = bool(row.get('has_deposit_withdraw', False))

    if has_mint:
        lines.append('[排除] 有mint → 排除Drainer/Phishing/Spoofing类(这些类几乎无mint)')
    if cc_ratio < 0.05:
        lines.append('[排除] 纯ETH转账 → 排除所有有合约调用的类(FakeToken/Ponzi/RugPull等)')
    if has_tf and not has_app:
        lines.append('[排除] 有transferFrom但无approve → 非Phishing/Drainer典型模式')
    if has_dep:
        lines.append('[排除] 有deposit/withdraw → 可能为Drainer/混合模式')

    return '\n'.join(lines)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print('=' * 60)
    print('Phase 2c Step 2+3: Signal Filter + Text Enhance')
    print('=' * 60)

    # 加载信号数据库
    print('\n[1] 加载信号...')
    sig_path = os.path.join(INPUT_DIR, 'phase2c_class_signatures.json')
    if os.path.exists(sig_path):
        sig_data = json.load(open(sig_path))
        signatures = sig_data['signatures']
        print(f'  已加载: {sig_path}')
    else:
        # 直接从硬编码规则构建 (如果还没有跑 Step 1)
        print('  未找到信号文件, 使用硬编码信号规则')
        signatures = None

    # 加载pattern-cleaned数据
    print('\n[2] 加载清洗后数据...')
    cleaned = pd.read_parquet(os.path.join(INPUT_DIR, 'phase2a_cleaned_texts.parquet'))
    print(f'  共 {len(cleaned)} 样本')

    # 对每个样本检查信号
    print('\n[3] 检查信号...')
    kept_rows = []
    removed_rows = []
    class_stats = defaultdict(lambda: {'total': 0, 'kept': 0, 'tier1': 0, 'tier2': 0, 'tier3': 0, 'pattern': 0})

    for idx, row in cleaned.iterrows():
        c = int(row['label'])
        class_stats[c]['total'] += 1
        ct = str(row.get('contract_text', ''))
        selectors = extract_selectors(ct)

        matched_signal, matched_tier, tier_name = signal_for_class(c, selectors, row)

        if matched_signal:
            class_stats[c]['kept'] += 1
            class_stats[c][tier_name.lower()] += 1
            annotation = build_signal_annotation(matched_signal, matched_tier, tier_name, selectors, c, row)
            enhanced_ct = ct + '\n\n' + annotation
        else:
            removed_rows.append({
                'filename': row['filename'],
                'label': c,
                'contract_text_preview': ct[:100],
            })
            annotation = '【关键信号检测】未检测到该类别的独有选择器、强占优选择器或预定义图结构模式。'
            enhanced_ct = ct + '\n\n' + annotation
            matched_signal = ''
            tier_name = 'None'

        gt = str(row.get('graph_text', ''))
        graph_extra = []

        sbr = float(row.get('star_broadcast_ratio', 0))
        scr = float(row.get('star_collection_ratio', 0))
        erep = float(row.get('edge_repetition', 0))
        uer = float(row.get('unique_edge_ratio', 0))
        has_inter = bool(row.get('has_intermediate_nodes', False))

        if sbr > 0.3 and scr > 0.3 and erep > 5:
            graph_extra.append('[图结构判读] 同时归集+分发+高重复 → Ponzi/RugPull资金流特征')
        if sbr > 0.3 and scr < 0.1:
            graph_extra.append('[图结构判读] 纯广播分发结构 → Spam/空投/钓鱼分发特征')
        if scr > 0.3 and sbr < 0.1:
            graph_extra.append('[图结构判读] 纯归集结构 → 资金归集, Giveaway/Sanction/洗钱特征')
        if not has_inter and scr > 0.3:
            graph_extra.append('[图结构判读] 无中转+归集 → 简单资金归集')
        if erep > 30:
            graph_extra.append(f'[图结构判读] 超高边重复({erep:.0f}x) → Spam类典型')

        enhanced_gt = gt
        if graph_extra:
            enhanced_gt = gt + '\n' + '\n'.join(graph_extra)

        kept_rows.append({
            'filename': row['filename'],
            'label': c,
            'label_name': CLASS_SHORT[c],
            'contract_text': ct,
            'enhanced_contract_text': enhanced_ct,
            'graph_text': gt,
            'enhanced_graph_text': enhanced_gt,
            'matched_signal': matched_signal,
            'signal_tier': tier_name,
            'has_phase2c_signal': bool(matched_signal),
            'contract_call_ratio': float(row.get('contract_call_ratio', 0)),
            'selector_diversity': float(row.get('selector_diversity', 0)),
            'high_risk_selector_ratio': float(row.get('high_risk_selector_ratio', 0)),
            'has_transfer': int(row.get('has_transfer', 0)),
            'has_transferFrom': int(row.get('has_transferFrom', 0)),
            'has_approve': int(row.get('has_approve', 0)),
            'has_mint': int(row.get('has_mint', 0)),
            'has_swap': int(row.get('has_swap', 0)),
            'has_deposit_withdraw': int(row.get('has_deposit_withdraw', 0)),
            'star_broadcast_ratio': float(row.get('star_broadcast_ratio', 0)),
            'star_collection_ratio': float(row.get('star_collection_ratio', 0)),
            'unique_edge_ratio': float(row.get('unique_edge_ratio', 0)),
            'edge_repetition': float(row.get('edge_repetition', 0)),
            'pure_source_ratio': float(row.get('pure_source_ratio', 0)),
            'pure_target_ratio': float(row.get('pure_target_ratio', 0)),
            'has_intermediate_nodes': int(row.get('has_intermediate_nodes', 0)),
            'source_to_target_ratio': float(row.get('source_to_target_ratio', 0)),
        })

    # 输出统计
    print('\n[4] 全量增强统计:')
    total_kept = len(kept_rows)
    total_removed = len(removed_rows)
    print(f'  输出样本: {total_kept}')
    print(f'  命中信号: {total_kept - total_removed}, 未命中信号: {total_removed}')
    print(f'  信号命中率: {(total_kept-total_removed)/total_kept:.1%}')

    print('\n  各类别:')
    for c in range(11):
        s = class_stats[c]
        if s['total'] == 0: continue
        rate = s['kept'] / s['total']
        sig_detail = []
        if s['tier1']: sig_detail.append(f'T1={s["tier1"]}')
        if s['tier2']: sig_detail.append(f'T2={s["tier2"]}')
        if s['pattern']: sig_detail.append(f'P={s["pattern"]}')
        print(f'    [{c}] {CLASS_SHORT[c]:12s}: {s["kept"]}/{s["total"]} ({rate:.0%}) {", ".join(sig_detail)}')

    # 保存
    print('\n[5] 保存增强数据...')
    kept_df = pd.DataFrame(kept_rows)
    out_path = os.path.join(OUTPUT_DIR, 'phase2c_enhanced_texts_full.parquet')
    kept_df.to_parquet(out_path, index=False)
    print(f'  → {out_path} ({len(kept_df)} samples)')

    # 保存未命中报告
    removed_path = os.path.join(OUTPUT_DIR, 'phase2c_no_signal_samples.json')
    json.dump(removed_rows, open(removed_path, 'w'), indent=2, ensure_ascii=False)
    print(f'  → {removed_path} ({len(removed_rows)} no signal)')

    # 统计汇总
    stat_summary = {str(c): dict(class_stats[c]) for c in range(11)}
    stat_summary['_total'] = {'samples': total_kept, 'with_signal': total_kept - total_removed, 'without_signal': total_removed}
    json.dump(stat_summary, open(os.path.join(OUTPUT_DIR, 'phase2c_full_stats.json'), 'w'), indent=2)

    print('\n[6] 样例展示:')
    for c in range(11):
        samples = [r for r in kept_rows if r['label'] == c]
        if not samples: continue
        s = samples[0]
        print(f'\n  === {CLASS_SHORT[c]} ({s["signal_tier"]}: {s["matched_signal"]}) ===')
        print(f'  Contract: {s["enhanced_contract_text"][:200]}...')
        print(f'  Graph:    {s["enhanced_graph_text"][:120]}...')

    print('\nDone!')


if __name__ == '__main__':
    main()