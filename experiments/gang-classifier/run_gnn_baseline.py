"""
GNN 图分类基线实验框架
========================
支持多种配置模式，自动保存结果到 results/ 目录。

用法:
  python run_gnn_baseline.py --mode v1         # 纯图结构，无权重
  python run_gnn_baseline.py --mode v2         # 融合graph_x + 类别权重
  python run_gnn_baseline.py --mode v2_noweight  # 融合graph_x，无权重
  python run_gnn_baseline.py --mode all        # 跑所有模式

输出:
  results/<mode>_<timestamp>/
    ├── config.json           # 实验配置
    ├── per_epoch_<model>.csv  # 每epoch指标
    ├── best_<model>.json     # 最佳结果 + 预测
    └── summary.json          # 汇总
"""

import os, sys, json, time, argparse, numpy as np
import torch, torch.nn as nn
# CUDA内存优化（EdgeConv需要）
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from torch_geometric.nn import (GCNConv, GATConv, SAGEConv, EdgeConv,
                                 global_mean_pool)
from torch_geometric.loader import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from collections import Counter


# ========== 全局配置 ==========
BATCH_SIZE = 1024
EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN = 128

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_TYPES = ['gcn', 'gat', 'sage', 'edgeconv']


# ========== 模型定义 ==========

class GNNPlain(nn.Module):
    """v1: 纯GNN，只用图结构"""
    def __init__(self, node_in, num_classes, model_type='gcn'):
        super().__init__()
        self.model_type = model_type
        if model_type == 'gcn':
            self.conv1 = GCNConv(node_in, HIDDEN)
            self.conv2 = GCNConv(HIDDEN, HIDDEN)
        elif model_type == 'gat':
            self.conv1 = GATConv(node_in, HIDDEN // 4, heads=4)
            self.conv2 = GATConv(HIDDEN, HIDDEN // 4, heads=4)
        elif model_type == 'sage':
            self.conv1 = SAGEConv(node_in, HIDDEN)
            self.conv2 = SAGEConv(HIDDEN, HIDDEN)
        elif model_type == 'edgeconv':
            self.conv1 = EdgeConv(
                nn.Sequential(nn.Linear(2 * node_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)),
                aggr='mean')
            self.conv2 = EdgeConv(
                nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)),
                aggr='mean')
        self.classifier = nn.Linear(HIDDEN, num_classes)

    def forward(self, x, edge_index, edge_attr, graph_x, batch):
        if self.model_type == 'edgeconv':
            x = self.conv1(x, edge_index).relu()
            x = self.conv2(x, edge_index).relu()
        else:
            x = self.conv1(x, edge_index).relu()
            x = self.conv2(x, edge_index).relu()
        return self.classifier(global_mean_pool(x, batch))


class GNNWithGraphX(nn.Module):
    """v2: GNN + graph_x融合"""
    def __init__(self, node_in, edge_in, graph_x_dim, num_classes, model_type='gcn'):
        super().__init__()
        self.model_type = model_type
        if model_type == 'gcn':
            self.conv1 = GCNConv(node_in, HIDDEN)
            self.conv2 = GCNConv(HIDDEN, HIDDEN)
        elif model_type == 'gat':
            self.conv1 = GATConv(node_in, HIDDEN // 4, heads=4)
            self.conv2 = GATConv(HIDDEN, HIDDEN // 4, heads=4)
        elif model_type == 'sage':
            self.conv1 = SAGEConv(node_in, HIDDEN)
            self.conv2 = SAGEConv(HIDDEN, HIDDEN)
        elif model_type == 'edgeconv':
            self.conv1 = EdgeConv(
                nn.Sequential(nn.Linear(2 * node_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)),
                aggr='mean')
            self.conv2 = EdgeConv(
                nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN)),
                aggr='mean')
        self.graph_mlp = nn.Sequential(
            nn.Linear(graph_x_dim, HIDDEN), nn.BatchNorm1d(HIDDEN), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(HIDDEN, HIDDEN), nn.ReLU())
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(HIDDEN, num_classes))

    def forward(self, x, edge_index, edge_attr, graph_x, batch):
        if self.model_type == 'edgeconv':
            x = self.conv1(x, edge_index).relu()
            x = self.conv2(x, edge_index).relu()
        else:
            x = self.conv1(x, edge_index).relu()
            x = self.conv2(x, edge_index).relu()
        graph_emb = global_mean_pool(x, batch)
        gx_emb = self.graph_mlp(graph_x.squeeze(1))
        return self.classifier(torch.cat([graph_emb, gx_emb], dim=1))


# ========== 训练和评估 ==========

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total = 0, 0
    for batch in loader:
        batch = batch.to(DEVICE)
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.graph_x, batch.batch)
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
        total += batch.num_graphs
    return total_loss / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        batch = batch.to(DEVICE)
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.graph_x, batch.batch)
        preds = out.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch.y.cpu().tolist())
    return {
        'acc': accuracy_score(all_labels, all_preds),
        'macro_f1': f1_score(all_labels, all_preds, average='macro'),
        'weighted_f1': f1_score(all_labels, all_preds, average='weighted'),
        'y_pred': all_preds,
        'y_true': all_labels,
    }


# ========== 核心实验运行 ==========

def run_experiment(mode, data_list, train_data, test_data,
                   node_dim, edge_dim, graph_x_dim, num_classes,
                   unique_labels, class_weights=None, batch_size=BATCH_SIZE):
    """运行所有模型，返回结构化结果"""
    results_summary = {}
    all_epoch_data = {}

    for mtype in MODEL_TYPES:
        model_name = mtype.upper()
        print(f"\n{'=' * 50}")
        print(f"[{mode}] {model_name}")

        # EdgeConv uses smaller batch to avoid OOM
        bs = 256 if mtype == 'edgeconv' else batch_size
        tr_loader = DataLoader(train_data, batch_size=bs, shuffle=True)
        te_loader = DataLoader(test_data, batch_size=bs, shuffle=False)
        if mtype == 'edgeconv':
            print(f"  (EdgeConv: batch_size={bs})")

        # 创建模型
        if mode == 'v1':
            model = GNNPlain(node_dim, num_classes, model_type=mtype).to(DEVICE)
        else:
            model = GNNWithGraphX(node_dim, edge_dim, graph_x_dim, num_classes, model_type=mtype).to(DEVICE)

        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        if class_weights is not None:
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()

        # 训练
        epoch_records = []
        best_f1, best_state, best_metrics = 0, None, None

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_epoch(model, tr_loader, optimizer, criterion)
            metrics = evaluate(model, te_loader)

            if metrics['macro_f1'] > best_f1:
                best_f1 = metrics['macro_f1']
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                best_metrics = {k: v for k, v in metrics.items() if k != 'y_pred'}

            epoch_records.append({
                'epoch': epoch, 'loss': round(train_loss, 4),
                'acc': round(metrics['acc'], 4),
                'macro_f1': round(metrics['macro_f1'], 4),
                'weighted_f1': round(metrics['weighted_f1'], 4),
            })

            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:2d}: Loss={train_loss:.4f}, "
                      f"Acc={metrics['acc']:.4f}, Macro F1={metrics['macro_f1']:.4f}")

        # 用最佳状态重新评估（含预测结果）
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        final = evaluate(model, te_loader)

        results_summary[model_name] = {
            'acc': round(final['acc'], 4),
            'macro_f1': round(final['macro_f1'], 4),
            'weighted_f1': round(final['weighted_f1'], 4),
            'best_epoch': epoch_records[np.argmax([r['macro_f1'] for r in epoch_records])]['epoch'],
        }
        all_epoch_data[model_name] = epoch_records

        print(f"  >>> {model_name} 最佳: Acc={final['acc']:.4f}, "
              f"Macro F1={final['macro_f1']:.4f}")

    return results_summary, all_epoch_data


# ========== 保存结果 ==========

def save_results(mode, results_summary, epoch_data, config, out_dir):
    """保存完整结果到目录"""
    os.makedirs(out_dir, exist_ok=True)

    # 1. 汇总
    summary_path = os.path.join(out_dir, 'summary.json')
    json.dump({
        'mode': mode,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'config': config,
        'results': results_summary,
    }, open(summary_path, 'w'), indent=2, ensure_ascii=False)
    print(f"\n[保存] 汇总 -> {summary_path}")

    # 2. 每epoch指标
    for model_name, records in epoch_data.items():
        csv_path = os.path.join(out_dir, f'{model_name.lower()}_epochs.csv')
        with open(csv_path, 'w') as f:
            f.write('epoch,loss,acc,macro_f1,weighted_f1\n')
            for r in records:
                f.write(f"{r['epoch']},{r['loss']},{r['acc']},{r['macro_f1']},{r['weighted_f1']}\n")
        print(f"[保存] 训练曲线 -> {csv_path}")

    # 3. 汇总CSV (方便横向对比)
    csv_path = os.path.join(out_dir, 'comparison.csv')
    with open(csv_path, 'w') as f:
        f.write('model,acc,macro_f1,weighted_f1,best_epoch\n')
        for name, r in results_summary.items():
            f.write(f"{name},{r['acc']},{r['macro_f1']},{r['weighted_f1']},{r['best_epoch']}\n")
    print(f"[保存] 对比表 -> {csv_path}")

    # 4. 打印汇总
    print(f"\n{'=' * 55}")
    print(f"[{mode}] 结果汇总:")
    print(f"{'Model':<10} {'Acc':>8} {'MacroF1':>9} {'W-F1':>9} {'BestEp':>7}")
    print("-" * 43)
    for name, r in results_summary.items():
        print(f"{name:<10} {r['acc']:>8.4f} {r['macro_f1']:>9.4f} {r['weighted_f1']:>9.4f} {r['best_epoch']:>7d}")


# ========== 主函数 ==========

def main():
    parser = argparse.ArgumentParser(description='GNN 图分类基线实验')
    parser.add_argument('--mode', type=str, default='v1',
                        choices=['v1', 'v2', 'v2_noweight'],
                        help='实验模式: v1=纯图, v2=融合graph_x+权重, v2_noweight=融合graph_x无权重')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='结果输出目录 (默认: results/)')
    args = parser.parse_args()

    mode = args.mode
    out_dir = os.path.join(args.output_dir, f'{mode}_{time.strftime("%m%d_%H%M")}')

    print("=" * 60)
    print(f"GNN 图分类基线实验")
    print(f"模式: {mode}")
    print(f"设备: {DEVICE}")
    print(f"输出: {out_dir}")
    print("=" * 60)

    # 1. 加载数据集
    print("\n[1/5] 加载数据集...")
    data_list = torch.load("pyg_subgraphs_dataset.pt", weights_only=False)
    print(f"  总图数: {len(data_list)}")
    labels = [d.y.item() for d in data_list]
    class_dist = dict(Counter(labels))
    print(f"  类别分布: {class_dist}")

    # 2. 分层分割
    unique_labels = sorted(set(labels))
    label_to_indices = {l: [] for l in unique_labels}
    for i, lbl in enumerate(labels):
        label_to_indices[lbl].append(i)

    train_idx, test_idx = [], []
    for lbl in unique_labels:
        indices = label_to_indices[lbl]
        if len(indices) >= 2:
            tr, te = train_test_split(indices, test_size=0.2, random_state=SEED)
        else:
            tr, te = indices, []
        train_idx.extend(tr)
        test_idx.extend(te)

    print(f"  训练集: {len(train_idx)}, 测试集: {len(test_idx)}")

    train_dataset = [data_list[i] for i in train_idx]
    test_dataset = [data_list[i] for i in test_idx]

    # 3. 维度信息
    node_dim = data_list[0].x.shape[1]
    edge_dim = data_list[0].edge_attr.shape[1]
    graph_x_dim = data_list[0].graph_x.shape[1]
    num_classes = len(unique_labels)
    print(f"\n  节点特征: {node_dim}, 边特征: {edge_dim}, "
          f"graph_x: {graph_x_dim}, 类别: {num_classes}")

    # 4. 类别权重（可选）
    class_weights = None
    weight_type = "无"
    if mode != 'v1' and mode != 'v2_noweight':
        class_weights = torch.tensor([
            len(train_dataset) / (num_classes * Counter([data_list[i].y.item() for i in train_idx])[c])
            for c in unique_labels
        ], dtype=torch.float).to(DEVICE)
        weight_type = "逆频率权重"
    print(f"  权重策略: {weight_type}")
    if class_weights is not None:
        print(f"  权重值: {class_weights.tolist()}")

    # 5. 实验配置
    config = {
        'mode': mode,
        'models': MODEL_TYPES,
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'lr': LR,
        'weight_decay': WEIGHT_DECAY,
        'hidden': HIDDEN,
        'class_weight': weight_type,
        'dataset': {
            'total_graphs': len(data_list),
            'num_classes': num_classes,
            'node_features': node_dim,
            'edge_features': edge_dim,
            'graph_x_dim': graph_x_dim,
            'class_distribution': class_dist,
            'train_size': len(train_dataset),
            'test_size': len(test_dataset),
        }
    }

    # 6. 运行实验
    print(f"\n[3/5] 开始训练 ({len(MODEL_TYPES)} 个模型 x {EPOCHS} epochs)...")
    results_summary, epoch_data = run_experiment(
        mode, data_list, train_dataset, test_dataset,
        node_dim, edge_dim, graph_x_dim, num_classes,
        unique_labels, class_weights)

    # 7. 保存结果
    print(f"\n[4/5] 保存结果...")
    save_results(mode, results_summary, epoch_data, config, out_dir)

    # 8. 对比XGBoost
    print(f"\n[5/5] 与 XGBoost 基线对比:")
    print(f"  {'Model':<12} {'Acc':>8} {'Macro F1':>9}")
    print(f"  {'-'*30}")
    print(f"  {'XGBoost':<12} {0.7993:>8.4f} {0.5415:>9.4f}")
    for name, r in results_summary.items():
        print(f"  {name:<12} {r['acc']:>8.4f} {r['macro_f1']:>9.4f}")

    print(f"\n✅ 实验完成! 结果保存在: {out_dir}/")


if __name__ == '__main__':
    main()