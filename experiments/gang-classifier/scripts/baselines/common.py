"""
Baseline 实验公共模块: 数据集加载、测试集分割、评估指标
"""
import json, os, torch, numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_score, recall_score, balanced_accuracy_score
from torch_geometric.loader import DataLoader

CLASS_NAMES = [
    'Spoofing', 'FakeToken', 'MEVBot', 'Ponzi', 'Giveaway',
    'Launder', 'Phishing', 'RugPull', 'Sanction', 'Spam', 'Drainer'
]
NUM_CLASSES = 11

# Paths (will be overridden on remote machines)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(BASE_DIR)  # gang_classifier/
DEFAULT_DATASET = os.path.join(PROJECT_DIR, 'pyg_subgraphs_dataset_named.pt')
# Remote paths for .95:
REMOTE_DATASET = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/pyg_subgraphs_dataset_named.pt'
REMOTE_INDICES = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/phase3_output/gnn_test_indices.json'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_dataset(dataset_path=None):
    """Load PyG dataset, return list of Data objects."""
    if dataset_path is None:
        dataset_path = DEFAULT_DATASET
        if not os.path.exists(dataset_path):
            dataset_path = REMOTE_DATASET
    print(f'Loading dataset: {dataset_path}')
    data_list = torch.load(dataset_path, weights_only=False)
    print(f'  Total graphs: {len(data_list)}')
    if len(data_list) > 0:
        d = data_list[0]
        print(f'  Node features: {d.x.shape[-1]}, Edge attr: {d.edge_attr.shape[-1]}, graph_x: {d.graph_x.shape[-1]}')
        counts = torch.bincount(torch.tensor([dd.y.item() for dd in data_list]))
        print(f'  Class distribution: {counts.tolist()}')
    return data_list


def load_test_indices(indices_path=None):
    """Load fixed GNN test indices."""
    if indices_path is None:
        indices_path = REMOTE_INDICES
        if not os.path.exists(indices_path):
            indices_path = os.path.join(PROJECT_DIR, 'phase3_output', 'gnn_test_indices.json')
    if not os.path.exists(indices_path):
        print(f'WARNING: Test indices not found at {indices_path}')
        return None

    mapping = json.load(open(indices_path))
    test_indices = mapping['test_pyg_indices']
    print(f'Fixed test set: {len(test_indices)} samples')
    return set(test_indices)


def train_test_split(data_list, test_indices_set=None, test_ratio=0.2, seed=42):
    """Split dataset, optionally using fixed test indices."""
    if test_indices_set is not None:
        train_idx = [i for i in range(len(data_list)) if i not in test_indices_set]
        test_idx = sorted(test_indices_set)
        print(f'Train: {len(train_idx)}, Test: {len(test_idx)} (fixed split)')
    else:
        from sklearn.model_selection import train_test_split as sk_split
        labels = [d.y.item() for d in data_list]
        train_idx, test_idx = sk_split(
            range(len(data_list)), test_size=test_ratio, random_state=seed, stratify=labels
        )
        train_idx, test_idx = train_idx.tolist(), test_idx.tolist()
        print(f'Train: {len(train_idx)}, Test: {len(test_idx)} (random {test_ratio})')

    train_data = [data_list[i] for i in train_idx]
    test_data = [data_list[i] for i in test_idx]
    return train_data, test_data


def make_loaders(train_data, test_data, batch_size=1024):
    """Create DataLoaders."""
    tr_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    te_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    return tr_loader, te_loader


def evaluate(y_true, y_pred):
    """Compute standard metrics for imbalanced graph classification."""
    acc = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))

    # Per-class metrics
    per_class = {}
    for c in range(NUM_CLASSES):
        mask = np.array(y_true) == c
        if mask.sum() > 0:
            per_class[CLASS_NAMES[c]] = {
                'f1': round(f1_score(y_true, y_pred, labels=[c], average='macro'), 4),
                'precision': round(precision_score(y_true, y_pred, labels=[c], average='macro'), 4),
                'recall': round(recall_score(y_true, y_pred, labels=[c], average='macro'), 4),
            }

    # G-Mean: geometric mean of per-class recall
    per_class_recalls = []
    for c in range(NUM_CLASSES):
        mask = np.array(y_true) == c
        if mask.sum() > 0:
            per_class_recalls.append(recall_score(y_true, y_pred, labels=[c], average='macro'))
    g_mean = round(float(np.exp(np.mean(np.log(np.maximum(per_class_recalls, 1e-10))))), 4) if per_class_recalls else 0.0

    return {
        'accuracy': round(float(acc), 4),
        'balanced_accuracy': round(float(balanced_acc), 4),
        'macro_f1': round(float(macro_f1), 4),
        'weighted_f1': round(float(weighted_f1), 4),
        'g_mean': g_mean,
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
    }


def save_results(results, output_path):
    """Save results to JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'Results saved: {output_path}')


def to_device(batch):
    """Move a batch to device."""
    return batch.to(DEVICE)


def add_graph_features(data_list):
    """Add normalized graph_x (24-dim) as graph_feat to each Data object.

    graph_x contains pre-computed graph-level features from the FLAML pipeline:
    dims 0-7:   graph statistics (num_nodes, num_edges, density, degree stats, components)
    dims 8-12:  amount features (total, mean, std, max) — log1p transformed if >1e6
    dims 13-15: gas features (total, mean, std) — log1p transformed if >1e6
    dims 16-23: contract call pattern features (opcode ratios, selector ratios)
    """
    print('Adding graph_x features...')
    for i, d in enumerate(data_list):
        gx = d.graph_x.numpy().copy()  # shape (1, 24)

        # log1p transform high-value dimensions
        for j in [8, 9, 10, 11, 12, 13, 14, 15]:
            val = gx[0, j]
            if abs(val) > 1e6:
                gx[0, j] = np.log1p(abs(val)) * np.sign(val)

        # Z-score normalize (per-sample normalization since features are heterogeneous)
        mean = gx.mean()
        std = gx.std() + 1e-8
        gx = (gx - mean) / std

        d.graph_feat = torch.tensor(gx, dtype=torch.float32)  # (1, 24)
    print(f'  Added graph_feat (24d) to all {len(data_list)} Data objects')
    return data_list


def add_signal_features(data_list):
    """Add pre-computed one-hot signal features (83-dim) as signal_feat.

    If the dataset already has signal_feat (from precompute_onehot_signals.py),
    use it directly. Otherwise, create a zero vector placeholder.

    signal_feat contains:
      dims 0-71:  unique selector one-hot (72 selectors at >=0.5% coverage)
      dims 72-82: unique graph pattern one-hot (11 classes)
    """
    n_selector = 72
    n_pattern = 11
    total_dim = n_selector + n_pattern  # 83

    has_signal = hasattr(data_list[0], 'signal_feat') if data_list else False
    if has_signal:
        actual_dim = data_list[0].signal_feat.shape[-1]
        print(f'Using existing signal_feat ({actual_dim}d) from dataset')
        return data_list

    print('signal_feat not found, creating zero placeholders...')
    for d in data_list:
        d.signal_feat = torch.zeros(1, total_dim, dtype=torch.float32)
    print(f'  Added zero signal_feat ({total_dim}d) to all {len(data_list)} Data objects')
    return data_list


def add_llm_text_embeddings(data_list, npy_path, json_path):
    """Add pre-computed LLM text embeddings (from generate_llm_embeddings.py) to each Data object.

    LLM embeddings are 3072-dim vectors from text-embedding-3-large.
    Matches by filename between the dataset and the embedding mapping.
    """
    import json
    print(f'Loading LLM text embeddings from: {npy_path}')
    embeddings = np.load(npy_path)
    with open(json_path) as f:
        mapping = json.load(f)

    fname_to_idx = {fn: i for i, fn in enumerate(mapping['filenames'])}
    emb_dim = mapping['dim']
    print(f'  Embedding matrix: {embeddings.shape}')

    matched = 0
    missing = 0
    for d in data_list:
        fn = getattr(d, 'filename', None)
        if fn and fn in fname_to_idx:
            idx = fname_to_idx[fn]
            d.text_feat = torch.tensor(embeddings[idx], dtype=torch.float32).unsqueeze(0)
            matched += 1
        else:
            d.text_feat = torch.zeros(1, emb_dim, dtype=torch.float32)
            missing += 1

    print(f'  Matched: {matched}/{len(data_list)}, missing: {missing}')
    print(f'  Added text_feat ({emb_dim}d) to all Data objects')
    return data_list, emb_dim


def print_summary(method_name, metrics):
    """Pretty print evaluation results."""
    print(f'\n{"="*50}')
    print(f'  {method_name}')
    print(f'{"="*50}')
    print(f'  Accuracy:        {metrics["accuracy"]*100:.2f}%')
    print(f'  Balanced Acc:    {metrics["balanced_accuracy"]*100:.2f}%')
    print(f'  Macro F1:        {metrics["macro_f1"]:.4f}')
    print(f'  Weighted F1:     {metrics["weighted_f1"]:.4f}')
    print(f'  G-Mean:          {metrics["g_mean"]:.4f}')
    print(f'  Per-class (F1 / Precision / Recall):')
    for cname, cm in metrics.get('per_class', {}).items():
        print(f'    {cname:12s}: F1={cm["f1"]:.4f} P={cm["precision"]:.4f} R={cm["recall"]:.4f}')