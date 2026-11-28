import argparse
import json

import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt')
    parser.add_argument('--texts', default='/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2c_enhanced_texts_full.parquet')
    parser.add_argument('--output', default='/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2c_full_coverage.json')
    args = parser.parse_args()

    data_list = torch.load(args.dataset, weights_only=False)
    pyg_filenames = [getattr(d, 'filename', None) for d in data_list]
    pyg_set = set(fn for fn in pyg_filenames if fn)

    df = pd.read_parquet(args.texts)
    text_set = set(df['filename'].astype(str))

    missing = sorted(pyg_set - text_set)
    extra = sorted(text_set - pyg_set)

    report = {
        'dataset_path': args.dataset,
        'texts_path': args.texts,
        'n_pyg_samples': len(data_list),
        'n_pyg_filenames': len(pyg_set),
        'n_text_rows': len(df),
        'n_text_filenames': len(text_set),
        'n_matched_filenames': len(pyg_set & text_set),
        'n_missing_from_texts': len(missing),
        'n_extra_in_texts': len(extra),
        'missing_examples': missing[:20],
        'extra_examples': extra[:20],
    }

    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
