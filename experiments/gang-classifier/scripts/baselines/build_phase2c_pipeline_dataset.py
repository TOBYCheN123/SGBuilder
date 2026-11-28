import argparse
import json
import os
from collections import Counter

import pandas as pd
import torch

CLASS_NAMES = ['Spoofing','FakeToken','MEVBot','Ponzi','Giveaway','Launder','Phishing','RugPull','Sanction','Spam','Drainer']


def as_label(y):
    return int(y.item() if hasattr(y, 'item') else y)


def load_parquet_by_filename(path):
    df = pd.read_parquet(path)
    df['filename'] = df['filename'].astype(str)
    df = df.drop_duplicates(subset=['filename'], keep='first')
    return df, {row['filename']: row for _, row in df.iterrows()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt')
    parser.add_argument('--old_indices', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/phase3_output/gnn_test_indices.json')
    parser.add_argument('--moderate_indices', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/gnn_test_indices_augmented.json')
    parser.add_argument('--old_phase2c', default='/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2c_enhanced_texts.parquet')
    parser.add_argument('--full_phase2c', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/phase2_full/phase2c_enhanced_texts_full.parquet')
    parser.add_argument('--output', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/phase2c_pipeline_dataset.parquet')
    parser.add_argument('--preview', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/phase2c_pipeline_dataset_preview.csv')
    parser.add_argument('--report', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/phase2c_pipeline_dataset_report.json')
    args = parser.parse_args()

    data_list = torch.load(args.dataset, weights_only=False)
    with open(args.old_indices) as f:
        old_idx = json.load(f)
    with open(args.moderate_indices) as f:
        moderate_idx = json.load(f)

    old_phase2c_df, old_phase2c_by_fn = load_parquet_by_filename(args.old_phase2c)
    full_phase2c_df, full_phase2c_by_fn = load_parquet_by_filename(args.full_phase2c)

    pyg_by_filename = {}
    for i, d in enumerate(data_list):
        pyg_by_filename[str(getattr(d, 'filename'))] = {
            'pyg_index': i,
            'pyg_label': as_label(d.y),
            'pyg_label_name': CLASS_NAMES[as_label(d.y)],
        }

    old_test_filenames = [str(x) for x in old_idx.get('test_filenames', [])]
    old_test_pyg_indices = [int(x) for x in old_idx.get('test_pyg_indices', [])]
    old_zip_pairs = list(zip(old_test_filenames, old_test_pyg_indices))
    old_zip_filenames = [fn for fn, _ in old_zip_pairs]

    moderate_indices = [int(x) for x in moderate_idx.get('test_pyg_indices', [])]
    old_index_set = set(old_test_pyg_indices)
    added_indices = [i for i in moderate_indices if i not in old_index_set]
    added_filenames = [str(getattr(data_list[i], 'filename')) for i in added_indices]

    rows = []
    missing_old = []
    missing_added = []

    def make_row(filename, split_source, preferred_source, old_pyg_index=None, moderate_pyg_index=None):
        row = None
        text_source = None
        if preferred_source == 'old_phase2c' and filename in old_phase2c_by_fn:
            row = old_phase2c_by_fn[filename]
            text_source = 'old_phase2c'
        elif filename in full_phase2c_by_fn:
            row = full_phase2c_by_fn[filename]
            text_source = 'full_phase2c'
        elif filename in old_phase2c_by_fn:
            row = old_phase2c_by_fn[filename]
            text_source = 'old_phase2c'
        if row is None:
            return None

        label = int(row.get('label'))
        label_name = str(row.get('label_name'))
        pyg = pyg_by_filename.get(filename, {})
        return {
            'sample_id': filename,
            'filename': filename,
            'label': label,
            'label_name': label_name,
            'old_zip_pyg_index': old_pyg_index if old_pyg_index is not None else -1,
            'current_pyg_index': int(pyg.get('pyg_index', moderate_pyg_index if moderate_pyg_index is not None else -1)),
            'current_pyg_label': int(pyg.get('pyg_label', -1)),
            'current_pyg_label_name': str(pyg.get('pyg_label_name', '')),
            'label_matches_current_pyg': bool(pyg and int(pyg.get('pyg_label')) == label),
            'split_source': split_source,
            'text_source': text_source,
            'is_pipeline_original_test': split_source == 'pipeline_original',
            'is_pipeline_moderate_test': True,
            'contract_text': str(row.get('contract_text', '')),
            'graph_text': str(row.get('graph_text', '')),
            'enhanced_contract_text': str(row.get('enhanced_contract_text', row.get('contract_text', ''))),
            'enhanced_graph_text': str(row.get('enhanced_graph_text', row.get('graph_text', ''))),
            'has_phase2c_signal': bool(row.get('has_phase2c_signal', False)) if 'has_phase2c_signal' in row else True,
            'matched_signal': str(row.get('matched_signal', '')),
            'signal_tier': str(row.get('signal_tier', '')),
        }

    for fn, old_pyg_idx in old_zip_pairs:
        rec = make_row(fn, 'pipeline_original', 'old_phase2c', old_pyg_index=int(old_pyg_idx))
        if rec is None:
            missing_old.append(fn)
        else:
            rows.append(rec)

    seen = set(r['filename'] for r in rows)
    for pyg_idx, fn in zip(added_indices, added_filenames):
        if fn in seen:
            continue
        rec = make_row(fn, 'moderate_added', 'full_phase2c', moderate_pyg_index=int(pyg_idx))
        if rec is None:
            missing_added.append(fn)
        else:
            rows.append(rec)
            seen.add(fn)

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out.to_parquet(args.output, index=False)
    out.head(200).to_csv(args.preview, index=False)

    report = {
        'paths': {
            'dataset': args.dataset,
            'old_indices': args.old_indices,
            'moderate_indices': args.moderate_indices,
            'old_phase2c': args.old_phase2c,
            'full_phase2c': args.full_phase2c,
            'output': args.output,
            'preview': args.preview,
        },
        'counts': {
            'old_test_filenames': len(old_test_filenames),
            'old_test_pyg_indices': len(old_test_pyg_indices),
            'old_zip_pairs_used': len(old_zip_pairs),
            'moderate_indices': len(moderate_indices),
            'moderate_added_indices': len(added_indices),
            'rows_output': len(out),
            'missing_old_phase2c_original': len(missing_old),
            'missing_added_full_phase2c': len(missing_added),
            'label_matches_current_pyg': int(out['label_matches_current_pyg'].sum()) if len(out) else 0,
        },
        'label_distribution': {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(out['label'].astype(int).tolist()).items())} if len(out) else {},
        'split_source_counts': {str(k): int(v) for k, v in out['split_source'].value_counts().to_dict().items()} if len(out) else {},
        'text_source_counts': {str(k): int(v) for k, v in out['text_source'].value_counts().to_dict().items()} if len(out) else {},
        'missing_old_examples': missing_old[:50],
        'missing_added_examples': missing_added[:50],
        'added_indices': added_indices,
        'added_filenames': added_filenames,
        'old_index_metadata': old_idx,
        'moderate_metadata': moderate_idx,
    }

    with open(args.report, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
