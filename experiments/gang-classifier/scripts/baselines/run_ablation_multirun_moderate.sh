#!/bin/bash
# 多轮消融实验 - moderate 179 dataset, 4 轮
# 在远程 .95 上运行:
#   cd /path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines
#   nohup bash run_ablation_multirun_moderate.sh > output/moderate/ablation/run_multirun.log 2>&1 &

BASE=/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines
cd $BASE

echo "=== Ablation Multi-Run on Moderate 179 ==="
echo "Started: $(date)"
echo "Variants: B_no_contract,C_no_graph,D_no_rules,E_raw_text"
echo ""

# 第1轮 seed42（第一轮已在之前单独跑完，这里只记录日志中的结果）

# 第2轮 seed43
RUN_ID="seed43"
echo "--- Round: ${RUN_ID} ---"
echo "Start: $(date)"
python -u run_moderate_ablation.py \
    --workers 8 --max-retries 2 \
    --variants B_no_contract,C_no_graph,D_no_rules,E_raw_text \
    --run-id ${RUN_ID}
echo "End: $(date), Exit: $?"
echo ""

# 第3轮 seed44
RUN_ID="seed44"
echo "--- Round: ${RUN_ID} ---"
echo "Start: $(date)"
python -u run_moderate_ablation.py \
    --workers 8 --max-retries 2 \
    --variants B_no_contract,C_no_graph,D_no_rules,E_raw_text \
    --run-id ${RUN_ID}
echo "End: $(date), Exit: $?"
echo ""

# 第4轮 seed45
RUN_ID="seed45"
echo "--- Round: ${RUN_ID} ---"
echo "Start: $(date)"
python -u run_moderate_ablation.py \
    --workers 8 --max-retries 2 \
    --variants B_no_contract,C_no_graph,D_no_rules,E_raw_text \
    --run-id ${RUN_ID}
echo "End: $(date), Exit: $?"
echo ""

echo "=== All rounds complete ==="
echo "Finished: $(date)"

# 编译多轮汇总
python3 -c "
import json, os, numpy as np

output_dir = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/ablation'
rounds = ['seed42', 'seed43', 'seed44', 'seed45']
variants = ['B_no_contract', 'C_no_graph', 'D_no_rules', 'E_raw_text']
variant_desc = {
    'B_no_contract': 'w/o Contract Signals',
    'C_no_graph': 'w/o Graph Structure',
    'D_no_rules': 'w/o Confusion Rules',
    'E_raw_text': 'Raw Text Only',
}

A_full = {
    'accuracy': 0.9330,
    'macro_f1': 0.9035,
    'balanced_accuracy': 0.9417,
    'weighted_f1': 0.9391,
}

per_variant = {v: {'accuracy': [], 'macro_f1': [], 'balanced_accuracy': [], 'weighted_f1': []} for v in variants}

# 第一轮(seed42)用已有结果
first_round_file = os.path.join(output_dir, 'moderate_ablation_summary.json')
if os.path.exists(first_round_file):
    d = json.load(open(first_round_file))
    for v in variants:
        if v in d.get('variants', {}):
            r = d['variants'][v]
            per_variant[v]['accuracy'].append(r['accuracy'])
            per_variant[v]['macro_f1'].append(r['macro_f1'])
            per_variant[v]['balanced_accuracy'].append(r.get('balanced_accuracy', 0))
            per_variant[v]['weighted_f1'].append(r.get('weighted_f1', 0))

# 后续轮次
for rid in ['seed43', 'seed44', 'seed45']:
    sf = os.path.join(output_dir, f'round_{rid}', 'moderate_ablation_summary.json')
    if os.path.exists(sf):
        d = json.load(open(sf))
        for v in variants:
            if v in d.get('variants', {}):
                r = d['variants'][v]
                per_variant[v]['accuracy'].append(r['accuracy'])
                per_variant[v]['macro_f1'].append(r['macro_f1'])
                per_variant[v]['balanced_accuracy'].append(r.get('balanced_accuracy', 0))
                per_variant[v]['weighted_f1'].append(r.get('weighted_f1', 0))

# 打印多轮汇总
print()
print('=' * 80)
print('  Ablation Multi-Run Summary (4 rounds: seed42-45)')
print('=' * 80)
print(f'{\"Variant\":<30s} {\"Metric\":<10s} {\"Mean\":<10s} {\"Std\":<10s} {\"Min\":<10s} {\"Max\":<10s} {\"Runs\":<6s}')
print('-' * 80)

summary_variants = {}
for v in variants:
    vals = per_variant[v]
    n = len(vals['accuracy'])
    if n == 0:
        print(f'{variant_desc[v]:<30s} no data')
        continue
    for metric in ['accuracy', 'macro_f1']:
        arr = np.array(vals[metric])
        mean_v = np.mean(arr)
        std_v = np.std(arr)
        min_v = np.min(arr)
        max_v = np.max(arr)
        print(f'{variant_desc[v]:<30s} {metric:<10s} {mean_v:<10.4f} {std_v:<10.4f} {min_v:<10.4f} {max_v:<10.4f} {n}')
    summary_variants[v] = {
        'description': variant_desc.get(v, v),
        'n_rounds': n,
        'accuracy': {
            'mean': round(float(np.mean(vals['accuracy'])), 4),
            'std': round(float(np.std(vals['accuracy'])), 4),
            'min': round(float(np.min(vals['accuracy'])), 4),
            'max': round(float(np.max(vals['accuracy'])), 4),
            'all': [round(float(x), 4) for x in vals['accuracy']],
        },
        'macro_f1': {
            'mean': round(float(np.mean(vals['macro_f1'])), 4),
            'std': round(float(np.std(vals['macro_f1'])), 4),
            'min': round(float(np.min(vals['macro_f1'])), 4),
            'max': round(float(np.max(vals['macro_f1'])), 4),
            'all': [round(float(x), 4) for x in vals['macro_f1']],
        },
    }

print('-' * 80)
for v in variants:
    if v in summary_variants:
        acc_mean = summary_variants[v]['accuracy']['mean']
        mf1_mean = summary_variants[v]['macro_f1']['mean']
        acc_drop = A_full['accuracy'] - acc_mean
        mf1_drop = A_full['macro_f1'] - mf1_mean
        print(f'{variant_desc[v]:<30s} drop_acc={acc_drop:.4f} drop_mf1={mf1_drop:.4f}')

summary = {
    'experiment': 'moderate_phase2c_ablation_multirun_4rounds',
    'model': 'deepseek-ai/DeepSeek-V4-Flash',
    'n_rounds': 4,
    'rounds': rounds,
    'n_samples': 179,
    'dataset': '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/phase2c_pipeline_dataset.parquet',
    'full_reference': A_full,
    'variants': summary_variants,
}
out_path = os.path.join(output_dir, 'moderate_ablation_multirun_summary.json')
json.dump(summary, open(out_path, 'w'), indent=2, ensure_ascii=False)
print(f'Saved: {out_path}')
"