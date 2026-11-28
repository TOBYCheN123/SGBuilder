"""
一次性预计算增强节点特征并保存到数据集中。
运行一次后，所有 baseline 可跳过 enhance_node_features() 步骤。
用法: python precompute_enhanced_features.py [--dataset-path ...] [--output-path ...]
"""
import os, sys, torch, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'baselines'))
from common_features import enhance_node_features
from common import DEFAULT_DATASET

parser = argparse.ArgumentParser()
parser.add_argument('--dataset-path', type=str, default=DEFAULT_DATASET)
parser.add_argument('--output-path', type=str, default=None)
args = parser.parse_args()

dataset_path = args.dataset_path
output_path = args.output_path or dataset_path  # 默认原地覆盖

print(f'Loading dataset: {dataset_path}')
data_list = torch.load(dataset_path, weights_only=False)
print(f'  Total: {len(data_list)}, current node dim: {data_list[0].x.shape[1]}')

# 检查是否已有增强特征 (30-dim: 16原 + 14增)
if data_list[0].x.shape[1] >= 30:
    print('  Enhanced features already exist, skipping computation')
else:
    data_list = enhance_node_features(data_list)
    print(f'  Enhanced node dim: {data_list[0].x.shape[1]}')

print(f'Saving to: {output_path}')
torch.save(data_list, output_path)
print('Done!')