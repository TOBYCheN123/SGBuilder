"""
Run Our Pipeline on the canonical master dataset moderate split.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier')
try:
    from llm.call_api import call_llm
except ImportError:
    from llm.call_api import call_api

    def call_llm(prompt, system_prompt=None, temperature=0.1, max_tokens=256):
        messages = []
        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})
        messages.append({'role': 'user', 'content': prompt})
        result, meta = call_api(messages, temperature=temperature, max_tokens=max_tokens)
        if isinstance(result, dict):
            return json.dumps(result, ensure_ascii=False), meta
        return result or '', meta

CLASS_NAMES = ['Spoofing','FakeToken','MEVBot','Ponzi','Giveaway','Launder','Phishing','RugPull','Sanction','Spam','Drainer']
MASTER_DATASET = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/master_dataset.parquet'
OUTPUT_DIR = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/our_pipeline_master'

SYSTEM_PROMPT = """You are an expert blockchain security analyst specialized in classifying Ethereum fraud gangs.

You will receive contract call analysis and transaction graph structure of a suspicious address cluster.

Analyze using a three-step reasoning process:
1. Identify contract signals: Check for [SIGNAL] markers that directly indicate a specific fraud type
2. Analyze graph structure: Verify if graph patterns are consistent with the signal-indicated class
3. Final decision: Cross-validate and output your classification"""


def build_prompt(contract_text, graph_text):
    return f"""Analyze this Ethereum address cluster and classify it into one of 11 fraud types.

## Contract Call Analysis
{contract_text}

## Transaction Graph Structure
{graph_text}

## Classification Rules
- [SIGNAL] markers indicate exclusive function selectors - they are strong evidence
- [TIER2] markers indicate strongly dominant selectors (>80% concentration)
- If a signal directly maps to a class, that class should be preferred
- Cross-validate with graph structure to avoid false positives
- For pure ETH transfers (no contract calls): if graph is simple star-like → Giveaway; if complex with intermediate nodes → Sanction

## Output Format
Respond with a valid JSON object ONLY (no other text):
{{"label": <0-10>, "label_name": "<class_name>", "confidence": <0.0-1.0>, "reasoning": "<brief reasoning>"}}

Where labels are:
0=Spoofing, 1=FakeToken, 2=MEVBot, 3=Ponzi, 4=Giveaway, 5=Launder,
6=Phishing, 7=RugPull, 8=Sanction, 9=Spam, 10=Drainer"""


def load_samples():
    df = pd.read_parquet(MASTER_DATASET)
    samples_df = df[df['is_moderate_test']].sort_values('pyg_index').reset_index(drop=True)
    samples = []
    for _, row in samples_df.iterrows():
        contract_text = str(row.get('enhanced_contract_text') or '')
        graph_text = str(row.get('enhanced_graph_text') or '')
        samples.append({
            'pyg_index': int(row['pyg_index']),
            'filename': str(row['filename']),
            'label': int(row['label']),
            'label_name': str(row['label_name']),
            'contract_text': contract_text,
            'graph_text': graph_text,
            'phase2_status': str(row.get('phase2_status', '')),
            'has_phase2a': bool(row.get('has_phase2a', False)),
            'has_phase2c_signal': bool(row.get('has_phase2c_signal', False)),
            'matched_signal': str(row.get('matched_signal') or ''),
            'signal_tier': str(row.get('signal_tier') or ''),
        })
    print(f'Loaded master moderate samples: {len(samples)}')
    print('Phase2 status:', json.dumps(samples_df['phase2_status'].value_counts().to_dict(), ensure_ascii=False))
    print('Label distribution:', json.dumps(samples_df['label_name'].value_counts().to_dict(), ensure_ascii=False))
    return samples


def classify_sample(sample, max_retries=2):
    prompt = build_prompt(sample['contract_text'], sample['graph_text'])
    trace = {
        'system_prompt': SYSTEM_PROMPT,
        'user_prompt': prompt,
        'attempts': [],
    }
    for attempt in range(max_retries):
        attempt_trace = {'attempt': attempt + 1}
        try:
            text, meta = call_llm(prompt, system_prompt=SYSTEM_PROMPT, temperature=0.1, max_tokens=256)
            attempt_trace['raw_response'] = text
            attempt_trace['api_meta'] = meta
            if not text:
                attempt_trace['error'] = 'empty response'
                trace['attempts'].append(attempt_trace)
                continue
            text_clean = text.strip()
            if '{' in text_clean:
                json_start = text_clean.index('{')
                json_end = text_clean.rindex('}') + 1
                result = json.loads(text_clean[json_start:json_end])
                attempt_trace['parsed'] = result
                trace['attempts'].append(attempt_trace)
                return int(result.get('label', -1)), float(result.get('confidence', 0.0)), result.get('reasoning', ''), trace
            attempt_trace['error'] = 'no JSON object found'
        except Exception as e:
            attempt_trace['error'] = repr(e)
            if attempt < max_retries - 1:
                time.sleep(1)
        trace['attempts'].append(attempt_trace)
    return -1, 0.0, '', trace


def run():
    print('=' * 60)
    print('Our Pipeline on Master Moderate Test Set')
    print('=' * 60)

    samples = load_samples()
    n = len(samples)

    all_preds = []
    all_confs = []
    all_true = [s['label'] for s in samples]
    all_reasoning = []
    all_traces = []

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trace_path = os.path.join(OUTPUT_DIR, 'llm_on_moderate_master.trace.jsonl')
    open(trace_path, 'w').close()

    t0 = time.time()
    for i, sample in enumerate(samples):
        pred, conf, reasoning, trace = classify_sample(sample)
        all_preds.append(pred)
        all_confs.append(conf)
        all_reasoning.append(reasoning)
        all_traces.append(trace)
        correct = pred == sample['label']
        record = {
            'sample_no': i + 1,
            'total_samples': n,
            'pyg_index': sample['pyg_index'],
            'filename': sample['filename'],
            'true': sample['label'],
            'true_name': sample['label_name'],
            'pred': pred,
            'pred_name': CLASS_NAMES[pred] if 0 <= pred < len(CLASS_NAMES) else None,
            'conf': conf,
            'correct': correct,
            'reasoning': reasoning,
            'phase2_status': sample['phase2_status'],
            'has_phase2a': sample['has_phase2a'],
            'has_phase2c_signal': sample['has_phase2c_signal'],
            'matched_signal': sample['matched_signal'],
            'signal_tier': sample['signal_tier'],
            'trace': trace,
        }
        with open(trace_path, 'a') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            f.flush()
        marker = '✓' if correct else '✗'
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - t0
            running_acc = sum(1 for t, p in zip(all_true[:len(all_preds)], all_preds) if t == p) / len(all_preds)
            print(f'  [{i+1}/{n}] {marker} true={sample["label_name"]}({sample["label"]}) pred={pred} conf={conf:.2f} running_acc={running_acc:.3f} [{elapsed:.0f}s]')

    valid_mask = [p >= 0 for p in all_preds]
    valid_true = [t for t, v in zip(all_true, valid_mask) if v]
    valid_pred = [p for p, v in zip(all_preds, valid_mask) if v]
    parse_fails = sum(1 for p in all_preds if p < 0)
    total_time = time.time() - t0

    acc = accuracy_score(valid_true, valid_pred) if valid_true else 0
    metrics = {
        'accuracy': round(acc, 4),
        'balanced_accuracy': round(balanced_accuracy_score(valid_true, valid_pred), 4) if valid_true else 0,
        'macro_f1': round(f1_score(valid_true, valid_pred, average='macro'), 4) if valid_true else 0,
        'weighted_f1': round(f1_score(valid_true, valid_pred, average='weighted'), 4) if valid_true else 0,
        'parse_failures': parse_fails,
        'total_samples': n,
        'valid_samples': len(valid_true),
        'total_time': round(total_time, 1),
        'seconds_per_sample': round(total_time / max(n, 1), 2),
    }

    cm = confusion_matrix(valid_true, valid_pred, labels=range(11)) if valid_true else np.zeros((11, 11), dtype=int)
    per_class = {}
    for c in range(11):
        if np.sum(np.array(valid_true) == c) > 0:
            per_class[CLASS_NAMES[c]] = {
                'f1': round(f1_score(valid_true, valid_pred, labels=[c], average='macro'), 4),
                'precision': round(precision_score(valid_true, valid_pred, labels=[c], average='macro', zero_division=0), 4),
                'recall': round(recall_score(valid_true, valid_pred, labels=[c], average='macro', zero_division=0), 4),
            }
    metrics['per_class'] = per_class
    metrics['confusion_matrix'] = cm.tolist()

    out = {
        'experiment': 'our_pipeline_master_moderate_test_set',
        'model': 'deepseek-v4-flash',
        'prompt': 'phase2c_signal_enhanced_master_dataset',
        'master_dataset': MASTER_DATASET,
        'results': metrics,
        'details': [
            {
                'pyg_index': sample['pyg_index'],
                'filename': sample['filename'],
                'true': t,
                'pred': p,
                'conf': c,
                'correct': t == p,
                'reasoning': r,
                'phase2_status': sample['phase2_status'],
                'has_phase2a': sample['has_phase2a'],
                'has_phase2c_signal': sample['has_phase2c_signal'],
                'matched_signal': sample['matched_signal'],
                'signal_tier': sample['signal_tier'],
                'trace': trace,
            }
            for sample, t, p, c, r, trace in zip(samples, all_true, all_preds, all_confs, all_reasoning, all_traces)
        ],
    }

    out_path = os.path.join(OUTPUT_DIR, 'llm_on_moderate_master.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print('\n' + '=' * 50)
    print(f'  Accuracy: {metrics["accuracy"] * 100:.2f}%')
    print(f'  Balanced Acc: {metrics["balanced_accuracy"] * 100:.2f}%')
    print(f'  Macro F1: {metrics["macro_f1"]:.4f}')
    print(f'  Weighted F1: {metrics["weighted_f1"]:.4f}')
    print(f'  Parse failures: {parse_fails}/{n}')
    print(f'  Total time: {total_time:.0f}s ({metrics["seconds_per_sample"]:.1f}s/sample)')
    print(f'Saved: {out_path}')
    print(f'Trace: {trace_path}')
    print('Done!')


if __name__ == '__main__':
    run()
