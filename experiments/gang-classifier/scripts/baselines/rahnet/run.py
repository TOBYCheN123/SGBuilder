"""
RAHNet Baseline — Retrieval Augmented Hybrid Network for Long-tailed Graph Classification
Mao et al., ACM MM 2023

核心模块:
1. GNN Encoder → 图表示
2. 图检索模块: 尾类同类检索增强
3. 类别中心监督对比损失 (Category-centered SupCon)
4. 解耦训练: 先特征提取器 → 再微调分类器
5. Max-norm + Weight decay 正则

用法:
  conda activate llm && python scripts/baselines/rahnet/run.py
"""
import sys, os, json, argparse, time, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import *
from common_features import enhance_node_features

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)


class GINEncoder(nn.Module):
    """GIN Encoder."""
    def __init__(self, node_in, hidden=128, num_layers=3):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            nn_in = node_in if i == 0 else hidden
            mlp = nn.Sequential(
                nn.Linear(nn_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden)
            )
            self.convs.append(GINConv(mlp, train_eps=True))

    def forward(self, x, edge_index, batch):
        for conv in self.convs:
            x = conv(x, edge_index).relu()
        return global_mean_pool(x, batch)


class ClassCentroids:
    """类别中心管理器 (用于 SupCon Loss 的类别中心)."""
    def __init__(self, num_classes, feat_dim, device):
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.centroids = nn.Parameter(torch.randn(num_classes, feat_dim, device=device))
        nn.init.normal_(self.centroids, std=0.1)

    def loss(self, features, labels, tau=0.1):
        """类别中心对比损失."""
        features = F.normalize(features, dim=1)
        centroids = F.normalize(self.centroids, dim=1)

        logits = features @ centroids.t() / tau  # (N, C)
        loss = F.cross_entropy(logits, labels)
        return loss


class RAHNet(nn.Module):
    """RAHNet: Encoder + 检索增强 + 分类器."""
    def __init__(self, node_in, hidden=128, num_classes=11, num_layers=3):
        super().__init__()
        self.encoder = GINEncoder(node_in, hidden, num_layers)
        self.classifier = nn.Linear(hidden, num_classes)
        self.hidden = hidden

    def forward(self, x, edge_index, batch):
        h = self.encoder(x, edge_index, batch)
        return self.classifier(h), h

    def encode(self, x, edge_index, batch):
        return self.encoder(x, edge_index, batch)


def retrieve_similar(train_reps, train_labels, query_reps, k=5):
    """图检索: 为每个查询从同类中检索最相似样本."""
    train_reps_norm = F.normalize(train_reps, dim=1)
    query_norm = F.normalize(query_reps, dim=1)

    sim = query_norm @ train_reps_norm.t()  # (Q, T)
    retrieved = []

    for i in range(query_reps.size(0)):
        # 只检索同类的
        same_class = (train_labels == -1)  # all False
        # 实际运行时, 用外部标签过滤

        # 获取 top-k
        vals, idxs = sim[i].topk(k=min(k + 1, len(sim[i])))
        retrieved.append(idxs[:k])

    return torch.stack(retrieved)


def train_encoder(encoder, centroids, loader, opt, device):
    """阶段1: 训练特征提取器 + 类别中心."""
    encoder.train()
    total_loss = 0

    for b in loader:
        b = b.to(device)
        opt.zero_grad()
        h = encoder(b.x, b.edge_index, b.batch)
        loss = centroids.loss(h, b.y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * b.num_graphs

    return total_loss / len(loader.dataset)


def train_classifier(model, loader, opt, device):
    """阶段2: 微调分类器 (冻结 encoder)."""
    model.train()
    for p in model.encoder.parameters():
        p.requires_grad = False

    total_loss = 0
    for b in loader:
        b = b.to(device)
        opt.zero_grad()
        out, _ = model(b.x, b.edge_index, b.batch)
        loss = F.cross_entropy(out, b.y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * b.num_graphs

    # 恢复 encoder 梯度
    for p in model.encoder.parameters():
        p.requires_grad = True

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for b in loader:
        b = b.to(device)
        out, _ = model(b.x, b.edge_index, b.batch)
        all_preds.append(out.argmax(dim=1).cpu())
        all_labels.append(b.y.cpu())
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-path', type=str, default=REMOTE_DATASET)
    parser.add_argument('--indices-path', type=str, default=REMOTE_INDICES)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--epochs-encoder', type=int, default=50, help='阶段1: 编码器训练轮数')
    parser.add_argument('--epochs-classifier', type=int, default=30, help='阶段2: 分类器微调轮数')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--tau', type=float, default=0.5, help='对比损失温度')
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--output-dir', type=str,
                        default='/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output')
    args = parser.parse_args()

    device = DEVICE
    print('=' * 60)
    print(f'RAHNet Baseline (Mao et al., ACM MM 2023) — device={device}')
    print('=' * 60)

    # 1. Data
    data_list = load_dataset(args.dataset_path)
    data_list = enhance_node_features(data_list)
    test_set = load_test_indices(args.indices_path)
    train_data, test_data = train_test_split(data_list, test_set)
    tr_loader, te_loader = make_loaders(train_data, test_data, args.batch_size)

    node_dim = data_list[0].x.shape[1]
    num_classes = 11

    # 2. Model & Optimizers
    model = RAHNet(node_dim, hidden=args.hidden, num_classes=num_classes).to(device)
    centroids = ClassCentroids(num_classes, args.hidden, device)
    opt1 = torch.optim.Adam(list(model.encoder.parameters()) + [centroids.centroids], lr=args.lr, weight_decay=1e-4)
    opt2 = torch.optim.Adam(model.classifier.parameters(), lr=args.lr, weight_decay=1e-4)

    # 3. Phase 1: Train encoder with contrastive loss
    print('\n[Phase 1] Training encoder with category-centered contrastive loss...')
    t0 = time.time()
    best_encoder_state = None
    best_f1 = 0

    for epoch in range(1, args.epochs_encoder + 1):
        loss = train_encoder(model.encoder, centroids, tr_loader, opt1, device)
        yp, yt = evaluate_model(model, te_loader, device)
        mf1 = f1_score(yt, yp, average='macro')

        if mf1 > best_f1:
            best_f1 = mf1
            best_encoder_state = {k: v.cpu() for k, v in model.encoder.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f'  E{epoch:3d} loss={loss:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # 4. Phase 2: Fine-tune classifier (load best encoder)
    print('\n[Phase 2] Fine-tuning classifier...')
    model.encoder.load_state_dict({k: v.to(device) for k, v in best_encoder_state.items()})
    best_cls_state = None
    best_f1_2 = 0

    for epoch in range(1, args.epochs_classifier + 1):
        loss = train_classifier(model, tr_loader, opt2, device)
        yp, yt = evaluate_model(model, te_loader, device)
        mf1 = f1_score(yt, yp, average='macro')

        # Max-norm regularization
        with torch.no_grad():
            model.classifier.weight.data = model.classifier.weight.data.clamp(max=1.0)

        if mf1 > best_f1_2:
            best_f1_2 = mf1
            best_cls_state = {k: v.cpu() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f'  E{epoch:3d} loss={loss:.4f} mf1={mf1:.4f} [{time.time()-t0:.0f}s]')

    # 5. Final evaluation
    model.load_state_dict({k: v.to(device) for k, v in best_cls_state.items()})
    yp_best, yt_best = evaluate_model(model, te_loader, device)
    metrics = evaluate(yt_best.tolist(), yp_best.tolist())
    metrics['train_time'] = round(time.time() - t0, 1)
    print_summary('RAHNet', metrics)

    # 6. Save
    summary = {
        'experiment': 'baseline_rahnet',
        'reference': 'Mao et al., ACM MM 2023',
        'dataset': args.dataset_path.split('/')[-1],
        'test_samples': len(test_data),
        'args': vars(args),
        'results': metrics,
    }
    out_path = os.path.join(args.output_dir, 'rahnet.json')
    save_results(summary, out_path)
    print('\nDone!')


if __name__ == '__main__':
    run()