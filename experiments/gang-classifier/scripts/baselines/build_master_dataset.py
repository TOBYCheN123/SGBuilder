import argparse
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import torch

CLASS_NAMES = ['Spoofing','FakeToken','MEVBot','Ponzi','Giveaway','Launder','Phishing','RugPull','Sanction','Spam','Drainer']


def as_label(y):
    return int(y.item() if hasattr(y, 'item') else y)


def load_optional_parquet(path):
    if not path or not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df['filename'] = df['filename'].astype(str)
    return df.drop_duplicates(subset=['filename'], keep='first')


def load_embedding_mapping(path):
    if not path or not os.path.exists(path):
        return {}, None
    with open(path) as f:
        meta = json.load(f)
    filenames = [str(x) for x in meta.get('filenames', [])]
    return {fn: i for i, fn in enumerate(filenames)}, meta


def load_indices(path):
    if not path or not os.path.exists(path):
        return {}, {}
    with open(path) as f:
        data = json.load(f)
    idxs = data.get('test_pyg_indices', [])
    return set(int(x) for x in idxs), data


def series_value(row, key, default=None):
    if row is None:
        return default
    value = row.get(key, default)
    if pd.isna(value):
        return default
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt')
    parser.add_argument('--phase2a', default='/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2a_full_extracts.parquet')
    parser.add_argument('--phase2c', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/phase2_full/phase2c_enhanced_texts_full.parquet')
    parser.add_argument('--old_phase2c', default='/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2c_enhanced_texts.parquet')
    parser.add_argument('--embedding_meta', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/contract_llm_embeddings.json')
    parser.add_argument('--original_indices', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/phase3_output/gnn_test_indices.json')
    parser.add_argument('--moderate_indices', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/moderate/gnn_test_indices_augmented.json')
    parser.add_argument('--output', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/master_dataset.parquet')
    parser.add_argument('--report', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/master_dataset_report.json')
    parser.add_argument('--preview', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/master_dataset/master_dataset_preview.csv')
    args = parser.parse_args()

    data_list = torch.load(args.dataset, weights_only=False)
    phase2a = load_optional_parquet(args.phase2a)
    phase2c = load_optional_parquet(args.phase2c)
    old_phase2c = load_optional_parquet(args.old_phase2c)
    emb_index, emb_meta = load_embedding_mapping(args.embedding_meta)
    original_idx, original_meta = load_indices(args.original_indices)
    moderate_idx, moderate_meta = load_indices(args.moderate_indices)

    phase2a_by_fn = {row['filename']: row for _, row in phase2a.iterrows()} if phase2a is not None else {}
    phase2c_by_fn = {row['filename']: row for _, row in phase2c.iterrows()} if phase2c is not None else {}
    old_phase2c_by_fn = {row['filename']: row for _, row in old_phase2c.iterrows()} if old_phase2c is not None else {}

    rows = []
    duplicate_filenames = []
    seen = set()

    for i, d in enumerate(data_list):
        filename = str(getattr(d, 'filename'))
        label = as_label(d.y)
        if filename in seen:
            duplicate_filenames.append(filename)
        seen.add(filename)

        p2a = phase2a_by_fn.get(filename)
        p2c = phase2c_by_fn.get(filename)
        old_p2c = old_phase2c_by_fn.get(filename)

        has_phase2a = p2a is not None
        has_phase2c_source = p2c is not None
        has_old_phase2c = old_p2c is not None
        phase2c_signal = bool(series_value(p2c, 'has_phase2c_signal', False)) if has_phase2c_source else False

        if has_phase2c_source and series_value(p2c, 'enhanced_contract_text', ''):
            enhanced_contract_text = str(series_value(p2c, 'enhanced_contract_text', ''))
            enhanced_graph_text = str(series_value(p2c, 'enhanced_graph_text', ''))
        elif has_phase2a:
            enhanced_contract_text = str(series_value(p2a, 'contract_text', ''))
            enhanced_graph_text = str(series_value(p2a, 'graph_text', ''))
        else:
            enhanced_contract_text = ''
            enhanced_graph_text = ''

        if not has_phase2a:
            phase2_status = 'missing_phase2a'
        elif not has_phase2c_source:
            phase2_status = 'phase2a_only'
        elif phase2c_signal:
            phase2_status = 'phase2c_signal'
        else:
            phase2_status = 'phase2c_no_signal'

        graph_x = getattr(d, 'graph_x', None)
        graph_x_list = None
        if graph_x is not None:
            arr = graph_x.detach().cpu().numpy() if hasattr(graph_x, 'detach') else np.asarray(graph_x)
            graph_x_list = arr.reshape(-1).astype(float).tolist()

        row = {
            'sample_id': filename,
            'pyg_index': i,
            'filename': filename,
            'label': label,
            'label_name': CLASS_NAMES[label],
            'num_nodes': int(getattr(d, 'num_nodes', 0) or 0),
            'num_edges': int(d.edge_index.size(1)) if hasattr(d, 'edge_index') else 0,
            'graph_x': graph_x_list,
            'contract_text': str(series_value(p2a, 'contract_text', '')) if has_phase2a else '',
            'graph_text': str(series_value(p2a, 'graph_text', '')) if has_phase2a else '',
            'enhanced_contract_text': enhanced_contract_text,
            'enhanced_graph_text': enhanced_graph_text,
            'has_phase2a': has_phase2a,
            'has_phase2c_source': has_phase2c_source,
            'has_old_phase2c': has_old_phase2c,
            'has_phase2c_signal': phase2c_signal,
            'matched_signal': str(series_value(p2c, 'matched_signal', '')) if has_phase2c_source else '',
            'signal_tier': str(series_value(p2c, 'signal_tier', 'None')) if has_phase2c_source else 'Missing',
            'phase2_status': phase2_status,
            'llm_embedding_index': emb_index.get(filename, -1),
            'has_llm_embedding': filename in emb_index,
            'is_original_test': i in original_idx,
            'is_moderate_test': i in moderate_idx,
        }

        if has_old_phase2c:
            row['old_phase2c_label'] = int(series_value(old_p2c, 'label', -1))
            row['old_phase2c_label_name'] = str(series_value(old_p2c, 'label_name', ''))
        else:
            row['old_phase2c_label'] = -1
            row['old_phase2c_label_name'] = ''

        rows.append(row)

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out.to_parquet(args.output, index=False)
    out.head(200).to_csv(args.preview, index=False)

    def label_dist(mask):
        c = Counter(out.loc[mask, 'label'].astype(int).tolist())
        return {CLASS_NAMES[k]: int(v) for k, v in sorted(c.items())}

    phase2a_set = set(phase2a_by_fn)
    phase2c_set = set(phase2c_by_fn)
    old_phase2c_set = set(old_phase2c_by_fn)
    pyg_set = set(out['filename'])

    report = {
        'paths': {
            'dataset': args.dataset,
            'phase2a': args.phase2a,
            'phase2c': args.phase2c,
            'old_phase2c': args.old_phase2c,
            'embedding_meta': args.embedding_meta,
            'original_indices': args.original_indices,
            'moderate_indices': args.moderate_indices,
            'output': args.output,
            'preview': args.preview,
        },
        'counts': {
            'n_pyg_samples': int(len(out)),
            'n_unique_pyg_filenames': int(out['filename'].nunique()),
            'n_duplicate_pyg_filenames': int(len(duplicate_filenames)),
            'n_phase2a_rows': int(len(phase2a)) if phase2a is not None else 0,
            'n_phase2c_rows': int(len(phase2c)) if phase2c is not None else 0,
            'n_old_phase2c_rows': int(len(old_phase2c)) if old_phase2c is not None else 0,
            'n_with_phase2a': int(out['has_phase2a'].sum()),
            'n_with_phase2c_source': int(out['has_phase2c_source'].sum()),
            'n_with_old_phase2c': int(out['has_old_phase2c'].sum()),
            'n_with_phase2c_signal': int(out['has_phase2c_signal'].sum()),
            'n_with_llm_embedding': int(out['has_llm_embedding'].sum()),
            'n_original_test': int(out['is_original_test'].sum()),
            'n_moderate_test': int(out['is_moderate_test'].sum()),
        },
        'coverage': {
            'phase2a_missing_from_pyg': sorted(pyg_set - phase2a_set)[:50],
            'phase2a_extra_not_in_pyg': sorted(phase2a_set - pyg_set)[:50],
            'phase2c_missing_from_pyg': sorted(pyg_set - phase2c_set)[:50],
            'phase2c_extra_not_in_pyg': sorted(phase2c_set - pyg_set)[:50],
            'old_phase2c_overlap_with_pyg': int(len(old_phase2c_set & pyg_set)),
        },
        'phase2_status_counts': {str(k): int(v) for k, v in out['phase2_status'].value_counts().to_dict().items()},
        'label_distribution_all': label_dist([True] * len(out)),
        'label_distribution_original_test': label_dist(out['is_original_test']),
        'label_distribution_moderate_test': label_dist(out['is_moderate_test']),
        'original_meta': original_meta,
        'moderate_meta': moderate_meta,
        'embedding_meta_summary': {
            'model': emb_meta.get('model') if emb_meta else None,
            'dim': emb_meta.get('dim') if emb_meta else None,
            'num_texts': emb_meta.get('num_texts') if emb_meta else None,
            'parquet_source': emb_meta.get('parquet_source') if emb_meta else None,
        },
        'duplicate_pyg_filenames_examples': duplicate_filenames[:50],
    }

    with open(args.report, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
