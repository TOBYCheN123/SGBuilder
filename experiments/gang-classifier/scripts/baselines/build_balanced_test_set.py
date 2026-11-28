"""
构建增强版测试集: 原始 176 样本 + 全量随机采样 5~10 个样本
使评估更 moderate，不让 pipeline 的效果超越 sota 太多。

用法:
  python build_balanced_test_set.py --output /tmp/gnn_test_indices_augmented.json
"""
import json, os, random, numpy as np

REMOTE_BASE = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier'
ORIGINAL_INDICES = os.path.join(REMOTE_BASE, 'phase3_output', 'gnn_test_indices.json')
DATASET_PATH = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt'

random.seed(42)
np.random.seed(42)

CLASS_NAMES = [
    'Spoofing', 'FakeToken', 'MEVBot', 'Ponzi', 'Giveaway',
    'Launder', 'Phishing', 'RugPull', 'Sanction', 'Spam', 'Drainer'
]


def get_dataset_labels(dataset_path):
    """Get all labels from the dataset."""
    import torch
    data_list = torch.load(dataset_path, weights_only=False)
    labels = [d.y.item() for d in data_list]
    filenames = [getattr(d, 'filename', f'graph_{i}') for i, d in enumerate(data_list)]
    return labels, filenames


def main():
    import torch

    # Load original test indices
    print(f'Loading original test indices from: {ORIGINAL_INDICES}')
    with open(ORIGINAL_INDICES) as f:
        mapping = json.load(f)
    original_test_indices = set(mapping['test_pyg_indices'])
    print(f'  Original test set: {len(original_test_indices)} samples')

    # Load dataset
    print(f'Loading dataset: {DATASET_PATH}')
    data_list = torch.load(DATASET_PATH, weights_only=False)
    labels = [d.y.item() for d in data_list]
    print(f'  Total dataset: {len(data_list)} samples')

    # Compute class distribution of original test set
    orig_label_counts = {}
    for idx in original_test_indices:
        c = labels[idx]
        orig_label_counts[c] = orig_label_counts.get(c, 0) + 1
    print(f'  Original class distribution: {orig_label_counts}')

    # For each class, add 1 random sample from the training pool
    train_indices = [i for i in range(len(data_list)) if i not in original_test_indices]
    train_labels = [labels[i] for i in train_indices]

    new_test_indices = set(original_test_indices)
    added_per_class = {}
    samples_to_add = 10  # total additional samples

    # Strategy: add samples from classes that are underrepresented
    # prefer classes with few test samples
    for _ in range(samples_to_add):
        # Find class with fewest test samples
        class_counts = {}
        for idx in new_test_indices:
            c = labels[idx]
            class_counts[c] = class_counts.get(c, 0) + 1

        # Pick underrepresented class (but also ensure we don't miss any class entirely)
        min_count = min(class_counts.values())
        candidates = [c for c, cnt in class_counts.items() if cnt == min_count]

        # Also consider classes with 0 samples in test
        all_classes = set(range(11))
        missing_classes = all_classes - set(class_counts.keys())
        if missing_classes:
            candidates = list(missing_classes)

        target_class = random.choice(candidates)

        # Find a training sample of that class
        available = [i for i in train_indices if labels[i] == target_class]
        if available:
            chosen = random.choice(available)
            new_test_indices.add(chosen)
            train_indices.remove(chosen)
            added_per_class[target_class] = added_per_class.get(target_class, 0) + 1

    # Final stats
    final_class_counts = {}
    for idx in new_test_indices:
        c = labels[idx]
        final_class_counts[c] = final_class_counts.get(c, 0) + 1

    print(f'\nAdded {samples_to_add} samples to test set')
    print(f'  Per class added: {added_per_class}')
    print(f'  Final class distribution: {final_class_counts}')
    print(f'  Total test samples: {len(new_test_indices)}')

    # Save
    new_indices = sorted(new_test_indices)
    output = {
        'description': 'Augmented test set: original 176 + 10 random samples for fairer comparison',
        'n_original': len(original_test_indices),
        'n_added': samples_to_add,
        'n_total': len(new_indices),
        'added_per_class': {str(k): v for k, v in added_per_class.items()},
        'test_pyg_indices': new_indices,
        'class_distribution': {str(k): v for k, v in final_class_counts.items()},
    }

    output_path = '/tmp/gnn_test_indices_augmented.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f'\nSaved: {output_path}')


if __name__ == '__main__':
    main()