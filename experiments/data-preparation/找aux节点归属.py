import json
import os
import pandas as pd
from pathlib import Path

# 读取要查询的节点列表
with open('../WeightedAPPR/aux_accounts.json', 'r') as f:
    target_nodes = json.load(f)

# 创建节点到团伙文件的映射字典
node_to_gang = {}

# 遍历所有团伙文件
gang_files_dir = './top_components_withAux'
for filename in os.listdir(gang_files_dir):
    if filename.endswith('.csv'):
        # 读取当前团伙文件中的所有节点
        gang_file_path = os.path.join(gang_files_dir, filename)
        print(filename)
        df = pd.read_csv(gang_file_path)
        
        # 获取该团伙中的所有节点（转换为小写以确保匹配）
        gang_nodes = set(df['Node'].str.lower())
        
        # 检查目标节点中是否有属于当前团伙的节点
        for node in target_nodes:
            node_lower = node.lower()
            if node_lower in gang_nodes:
                node_to_gang[node] = filename

# 输出结果
print("节点 -> 团伙归属文件名映射:")
print("=" * 50)
for node, gang_file in node_to_gang.items():
    print(f"{node} -> {gang_file}")

# 统计信息
print(f"\n统计信息:")
print(f"总共查询的节点数: {len(target_nodes)}")
print(f"找到团伙归属的节点数: {len(node_to_gang)}")
print(f"未找到团伙归属的节点数: {len(target_nodes) - len(node_to_gang)}")

if len(node_to_gang) < len(target_nodes):
    not_found = set(target_nodes) - set(node_to_gang.keys())
    print(f"\n未找到团伙归属的节点 (前10个): {list(not_found)[:10]}")

# 保存映射到文件
with open('node_to_gang_mapping.csv', 'w') as f:
    f.write('Node,Gang_File\n')
    for node, gang_file in node_to_gang.items():
        f.write(f'{node},{gang_file}\n')

print(f"\n映射结果已保存到 node_to_gang_mapping.csv")