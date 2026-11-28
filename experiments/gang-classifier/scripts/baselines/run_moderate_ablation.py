import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier')
from llm.call_api import call_api

CLASS_NAMES = ['Spoofing', 'FakeToken', 'MEVBot', 'Ponzi', 'Giveaway', 'Launder', 'Phishing', 'RugPull', 'Sanction', 'Spam', 'Drainer']
PIPELINE_DATASET = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/phase2c_pipeline_dataset.parquet'
FULL_RESULT_PATH = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/our_pipeline_phase2c/llm_on_phase2c_pipeline_moderate.json'
OUTPUT_DIR = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/ablation'
MODEL = 'deepseek-ai/DeepSeek-V4-Flash'

SYSTEM_FULL = """You are an expert blockchain security analyst specialized in classifying Ethereum fraud gangs.

You will receive contract call analysis and transaction graph structure of a suspicious address cluster.

Analyze using a three-step reasoning process:
1. Identify contract signals: Check for [SIGNAL] markers that directly indicate a specific fraud type
2. Analyze graph structure: Verify if graph patterns are consistent with the signal-indicated class
3. Final decision: Cross-validate and output your classification"""

SYSTEM_NO_CONTRACT = """你是一名以太坊黑产交易图分类专家。你的任务是基于交易图结构的分析, 进行精确分类。

【三步推理法】

步骤1: 分析图结构
  检查交易图的节点数、边数、转账模式、出入度分布等特征

步骤2: 识别统计模式
  检查交易金额、Gas消耗、时间分布等统计特征

步骤3: 综合决策
  综合图结构和统计特征后进行判断

【输出格式】
必须输出JSON: {"class_id": <0-10>, "class_name": "<英文类名>", "confidence": <0-1>, "reasoning": "<2-3句推理>"}"""

SYSTEM_NO_GRAPH = """You are an expert blockchain security analyst specialized in classifying Ethereum fraud gangs.

Classify the suspicious address cluster using only contract-call evidence, function selectors, call-type patterns, token approval behavior, and contract signal markers. Do not rely on graph topology or fund-flow structure.

Output a valid JSON object only: {"label": <0-10>, "label_name": "<class_name>", "confidence": <0.0-1.0>, "reasoning": "<brief reasoning>"}."""

SYSTEM_NO_RULES = """You are an expert blockchain security analyst specialized in classifying Ethereum fraud gangs.

You will receive contract call analysis and transaction graph structure of a suspicious address cluster. Identify contract signals, analyze graph structure, and make a final classification. Do not use any explicit confusion-avoidance rules between similar classes; decide from the evidence directly.

Output a valid JSON object only: {"label": <0-10>, "label_name": "<class_name>", "confidence": <0.0-1.0>, "reasoning": "<brief reasoning>"}."""

SYSTEM_RAW = """You are an expert blockchain security analyst. Classify the given Ethereum address cluster into one of 11 fraud types.

Output a valid JSON object only: {"label": <0-10>, "label_name": "<class_name>", "confidence": <0.0-1.0>, "reasoning": "<brief reasoning>"}."""

VARIANTS = {
    'B_no_contract': {
        'description': 'w/o Contract Signals',
        'system': SYSTEM_NO_CONTRACT,
        'contract_col': None,
        'graph_col': 'enhanced_graph_text',
        'rules': False,
    },
    'C_no_graph': {
        'description': 'w/o Graph Structure',
        'system': SYSTEM_NO_GRAPH,
        'contract_col': 'enhanced_contract_text',
        'graph_col': None,
        'rules': False,
    },
    'D_no_rules': {
        'description': 'w/o Confusion Rules',
        'system': SYSTEM_NO_RULES,
        'contract_col': 'enhanced_contract_text',
        'graph_col': 'enhanced_graph_text',
        'rules': False,
    },
    'E_raw_text': {
        'description': 'Raw Text Only',
        'system': SYSTEM_RAW,
        'contract_col': 'contract_text',
        'graph_col': 'graph_text',
        'rules': False,
    },
}

RULES = """## Classification Rules
- [SIGNAL] markers indicate exclusive function selectors and are strong evidence
- [TIER2] markers indicate strongly dominant selectors (>80% concentration)
- If a signal directly maps to a class, that class should be preferred
- Cross-validate with graph structure to avoid false positives
- For pure ETH transfers: simple star-like graph suggests Giveaway; complex intermediate-node graph suggests Sanction
"""

LABEL_TEXT = """Where labels are:
0=Spoofing, 1=FakeToken, 2=MEVBot, 3=Ponzi, 4=Giveaway, 5=Launder,
6=Phishing, 7=RugPull, 8=Sanction, 9=Spam, 10=Drainer"""


def build_prompt(sample, config):
    sections = ['Analyze this Ethereum address cluster and classify it into one of 11 fraud types.']
    contract_col = config['contract_col']
    graph_col = config['graph_col']
    if contract_col:
        sections.append('## Contract Call Analysis\n' + str(sample.get(contract_col) or ''))
    if graph_col:
        sections.append('## Transaction Graph Structure\n' + str(sample.get(graph_col) or ''))
    if config.get('rules'):
        sections.append(RULES)
    sections.append('## Output Format\nRespond with a valid JSON object ONLY (no other text): {"label": <0-10>, "label_name": "<class_name>", "confidence": <0.0-1.0>, "reasoning": "<brief reasoning>"}')
    sections.append(LABEL_TEXT)
    return '\n\n'.join(sections)


def parse_result(result):
    if result is None:
        return -1, 0.0, ''
    if isinstance(result, str):
        text = result.strip()
        if '{' in text and '}' in text:
            try:
                result = json.loads(text[text.index('{'):text.rindex('}') + 1])
            except Exception:
                return -1, 0.0, text[:300]
        else:
            return -1, 0.0, text[:300]
    if not isinstance(result, dict):
        return -1, 0.0, ''
    label = result.get('label', result.get('class_id', -1))
    try:
        pred = int(label)
    except Exception:
        pred = -1
    if not 0 <= pred <= 10:
        name = str(result.get('label_name', result.get('class_name', '')))
        for i, cname in enumerate(CLASS_NAMES):
            if cname.lower() in name.lower():
                pred = i
                break
    try:
        conf = float(result.get('confidence', 0.0))
    except Exception:
        conf = 0.0
    return pred, conf, str(result.get('reasoning', ''))


def load_samples():
    df = pd.read_parquet(PIPELINE_DATASET).reset_index(drop=True)
    return df.to_dict('records')


def call_one(sample, config, sample_no, variant, max_retries):
    prompt = build_prompt(sample, config)
    messages = [
        {'role': 'system', 'content': config['system']},
        {'role': 'user', 'content': prompt},
    ]
    attempts = []
    for attempt in range(max_retries):
        try:
            result, meta = call_api(messages, temperature=0.1, max_tokens=256)
            pred, conf, reasoning = parse_result(result)
            attempts.append({'attempt': attempt + 1, 'result': result, 'meta': meta, 'pred': pred})
            if pred >= 0:
                return pred, conf, reasoning, {'system_prompt': config['system'], 'user_prompt': prompt, 'attempts': attempts}
        except Exception as e:
            attempts.append({'attempt': attempt + 1, 'error': repr(e)})
            time.sleep(1 + attempt)
    return -1, 0.0, '', {'system_prompt': config['system'], 'user_prompt': prompt, 'attempts': attempts}


def metrics_for(y_true, y_pred):
    valid = [p >= 0 for p in y_pred]
    yt = [t for t, v in zip(y_true, valid) if v]
    yp = [p for p, v in zip(y_pred, valid) if v]
    parse_failures = len(y_pred) - len(yp)
    out = {
        'accuracy': round(accuracy_score(yt, yp), 4) if yt else 0,
        'balanced_accuracy': round(balanced_accuracy_score(yt, yp), 4) if yt else 0,
        'macro_f1': round(f1_score(yt, yp, average='macro'), 4) if yt else 0,
        'weighted_f1': round(f1_score(yt, yp, average='weighted'), 4) if yt else 0,
        'parse_failures': parse_failures,
        'total_samples': len(y_true),
        'valid_samples': len(yt),
        'confusion_matrix': confusion_matrix(yt, yp, labels=range(11)).tolist() if yt else np.zeros((11, 11), dtype=int).tolist(),
    }
    out['per_class'] = {}
    for c, name in enumerate(CLASS_NAMES):
        if yt and np.sum(np.array(yt) == c) > 0:
            out['per_class'][name] = {
                'f1': round(f1_score(yt, yp, labels=[c], average='macro'), 4),
                'precision': round(precision_score(yt, yp, labels=[c], average='macro', zero_division=0), 4),
                'recall': round(recall_score(yt, yp, labels=[c], average='macro', zero_division=0), 4),
            }
    return out


def load_full_reference():
    with open(FULL_RESULT_PATH) as f:
        data = json.load(f)
    return data['results']


def run_variant(name, config, samples, workers, max_retries):
    print('\n' + '=' * 70)
    print(f'{name}: {config["description"]}')
    print('=' * 70)
    y_true = [int(s['label']) for s in samples]
    preds = [-1] * len(samples)
    confs = [0.0] * len(samples)
    reasonings = [''] * len(samples)
    traces = [None] * len(samples)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trace_path = os.path.join(OUTPUT_DIR, f'{name}.trace.jsonl')
    open(trace_path, 'w').close()
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(call_one, sample, config, i + 1, name, max_retries): i for i, sample in enumerate(samples)}
        for future in as_completed(futures):
            i = futures[future]
            pred, conf, reasoning, trace = future.result()
            sample = samples[i]
            preds[i] = pred
            confs[i] = conf
            reasonings[i] = reasoning
            traces[i] = trace
            done += 1
            record = {
                'sample_no': i + 1,
                'filename': str(sample['filename']),
                'true': int(sample['label']),
                'true_name': str(sample['label_name']),
                'pred': pred,
                'pred_name': CLASS_NAMES[pred] if 0 <= pred < len(CLASS_NAMES) else None,
                'conf': conf,
                'correct': pred == int(sample['label']),
                'reasoning': reasoning,
                'trace': trace,
            }
            with open(trace_path, 'a') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
            if done == 1 or done % 10 == 0:
                running = sum(1 for t, p in zip(y_true, preds) if p >= 0 and t == p) / max(sum(1 for p in preds if p >= 0), 1)
                print(f'  [{done}/{len(samples)}] sample={i+1} pred={pred} running_valid_acc={running:.3f} elapsed={time.time()-t0:.0f}s', flush=True)
    result_metrics = metrics_for(y_true, preds)
    result_metrics['total_time'] = round(time.time() - t0, 1)
    result_metrics['seconds_per_sample'] = round(result_metrics['total_time'] / max(len(samples), 1), 2)
    out = {
        'experiment': 'moderate_phase2c_ablation',
        'variant': name,
        'description': config['description'],
        'model': MODEL,
        'pipeline_dataset': PIPELINE_DATASET,
        'results': result_metrics,
        'details': [
            {
                'filename': str(s['filename']),
                'true': int(s['label']),
                'true_name': str(s['label_name']),
                'pred': p,
                'pred_name': CLASS_NAMES[p] if 0 <= p < len(CLASS_NAMES) else None,
                'conf': c,
                'correct': int(s['label']) == p,
                'reasoning': r,
            }
            for s, p, c, r in zip(samples, preds, confs, reasonings)
        ],
    }
    out_path = os.path.join(OUTPUT_DIR, f'{name}.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f'  Accuracy: {result_metrics["accuracy"] * 100:.2f}%')
    print(f'  Macro F1: {result_metrics["macro_f1"]:.4f}')
    print(f'  Saved: {out_path}')
    return out


def write_summary(results):
    full = load_full_reference()
    variants = {
        'A_full': {
            'description': 'Full Pipeline',
            'accuracy': full['accuracy'],
            'balanced_accuracy': full['balanced_accuracy'],
            'macro_f1': full['macro_f1'],
            'weighted_f1': full['weighted_f1'],
            'parse_failures': full.get('parse_failures', 0),
        }
    }
    full_acc = full['accuracy']
    full_mf1 = full['macro_f1']
    for name, data in results.items():
        m = data['results']
        variants[name] = {
            'description': data['description'],
            'accuracy': m['accuracy'],
            'balanced_accuracy': m['balanced_accuracy'],
            'macro_f1': m['macro_f1'],
            'weighted_f1': m['weighted_f1'],
            'parse_failures': m['parse_failures'],
            'accuracy_drop': round(full_acc - m['accuracy'], 4),
            'macro_f1_drop': round(full_mf1 - m['macro_f1'], 4),
        }
    summary = {
        'experiment': 'moderate_phase2c_ablation_summary',
        'model': MODEL,
        'n_samples': full.get('total_samples', 179),
        'pipeline_dataset': PIPELINE_DATASET,
        'full_result_path': FULL_RESULT_PATH,
        'variants': variants,
    }
    out_path = os.path.join(OUTPUT_DIR, 'moderate_ablation_summary.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    rows = []
    for name, item in variants.items():
        rows.append({
            'variant': name,
            'description': item['description'],
            'accuracy': item['accuracy'],
            'balanced_accuracy': item['balanced_accuracy'],
            'macro_f1': item['macro_f1'],
            'weighted_f1': item['weighted_f1'],
            'accuracy_drop': item.get('accuracy_drop', 0.0),
            'macro_f1_drop': item.get('macro_f1_drop', 0.0),
            'parse_failures': item['parse_failures'],
        })
    pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_DIR, 'moderate_ablation_summary.csv'), index=False)
    print('\nAblation Summary')
    print('Variant\tAcc\tMacro-F1\tDrop Acc\tDrop MF1')
    for row in rows:
        print(f'{row["variant"]}\t{row["accuracy"]:.4f}\t{row["macro_f1"]:.4f}\t{row["accuracy_drop"]:.4f}\t{row["macro_f1_drop"]:.4f}')
    print(f'Saved: {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', default='B_no_contract,C_no_graph,D_no_rules,E_raw_text')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-retries', type=int, default=2)
    parser.add_argument('--run-id', type=str, default='',
                        help='Run ID for multi-round support, e.g. seed42')
    args = parser.parse_args()
    run_id = args.run_id.strip() if args.run_id else ''
    if run_id:
        global OUTPUT_DIR
        OUTPUT_DIR = os.path.join(OUTPUT_DIR, f'round_{run_id}')
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f'Output directory: {OUTPUT_DIR}')
    print(f'Run ID: {run_id if run_id else "default"}')
    print(f'Variants: {args.variants}')
    samples = load_samples()
    names = [v.strip() for v in args.variants.split(',') if v.strip()]
    results = {}
    for name in names:
        if name not in VARIANTS:
            print(f'Skip unknown variant: {name}')
            continue
        results[name] = run_variant(name, VARIANTS[name], samples, args.workers, args.max_retries)
        write_summary(results)
    write_summary(results)


if __name__ == '__main__':
    main()
