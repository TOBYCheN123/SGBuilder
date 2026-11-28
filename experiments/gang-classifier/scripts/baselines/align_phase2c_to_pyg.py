import argparse
import json

import pandas as pd
import torch

CLASS_SHORT = ['Spoofing','FakeToken','MEVBot','Ponzi','Giveaway',
               'Launder','Phishing','RugPull','Sanction','Spam','Drainer']


def default_value(column, filename, label):
    if column == 'filename':
        return filename
    if column == 'label':
        return label
    if column == 'label_name':
        return CLASS_SHORT[label]
    if column in {'contract_text', 'graph_text'}:
        return ''
    if column == 'enhanced_contract_text':
        return '【关键信号检测】无 phase2a 文本记录；未检测到该类别的独有选择器、强占优选择器或预定义图结构模式。'
    if column == 'enhanced_graph_text':
        return '【图结构判读】无 phase2a 文本记录。'
    if column == 'matched_signal':
        return ''
    if column == 'signal_tier':
        return 'None'
    if column == 'has_phase2c_signal':
        return False
    if column.startswith('has_'):
        return 0
    return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt')
    parser.add_argument('--texts', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/phase2_full/phase2c_enhanced_texts_full.parquet')
    parser.add_argument('--output', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/phase2_full/phase2c_enhanced_texts_full_pyg_aligned.parquet')
    parser.add_argument('--report', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output/phase2_full/phase2c_pyg_alignment_report.json')
    args = parser.parse_args()

    data_list = torch.load(args.dataset, weights_only=False)
    df = pd.read_parquet(args.texts)
    df['filename'] = df['filename'].astype(str)
    df = df.drop_duplicates(subset=['filename'], keep='first')
    rows_by_filename = {row['filename']: row.to_dict() for _, row in df.iterrows()}
    columns = list(df.columns)

    rows = []
    missing = []
    duplicate_pyg = []
    seen_pyg = set()

    for d in data_list:
        filename = str(getattr(d, 'filename'))
        label = int(d.y.item() if hasattr(d.y, 'item') else d.y)
        if filename in seen_pyg:
            duplicate_pyg.append(filename)
        seen_pyg.add(filename)
        if filename in rows_by_filename:
            row = dict(rows_by_filename[filename])
            row['label'] = label
            row['label_name'] = CLASS_SHORT[label]
        else:
            missing.append(filename)
            row = {column: default_value(column, filename, label) for column in columns}
        rows.append(row)

    out = pd.DataFrame(rows, columns=columns)
    out.to_parquet(args.output, index=False)

    text_set = set(rows_by_filename)
    pyg_set = set(str(getattr(d, 'filename')) for d in data_list)
    report = {
        'dataset_path': args.dataset,
        'source_texts_path': args.texts,
        'output_path': args.output,
        'n_pyg_samples': len(data_list),
        'n_source_text_rows': len(df),
        'n_output_rows': len(out),
        'n_missing_filled': len(missing),
        'n_source_extra_ignored': len(text_set - pyg_set),
        'n_duplicate_pyg_filenames': len(duplicate_pyg),
        'missing_filled_examples': missing[:20],
        'source_extra_examples': sorted(text_set - pyg_set)[:20],
        'duplicate_pyg_examples': duplicate_pyg[:20],
    }
    with open(args.report, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
