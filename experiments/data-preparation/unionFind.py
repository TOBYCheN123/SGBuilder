import os
import csv
import time
import multiprocessing as mp
from collections import defaultdict
import json
csv.field_size_limit(1 * 1024 * 1024 * 1024) # 1G

# 并查集实现（路径压缩 + 按秩合并）
class UnionFind:
    def __init__(self, address_categories):
        self.parent = {}
        self.rank = {}
        self.categories = address_categories  # 存储地址类别信息
    
    def add_node(self, node):
        if node not in self.parent:
            self.parent[node] = node
            self.rank[node] = 0
            
    def find(self, node):
        if self.parent[node] != node:
            self.parent[node] = self.find(self.parent[node])
        return self.parent[node]
    
    def union(self, node1, node2):
        # 检查两个节点的类别是否一致
        category1 = self.categories.get(node1, None)
        category2 = self.categories.get(node2, None)
        
        # 如果都有类别，且类别不一致，则不合并（允许一方无类别）
        if category1 and category2 and category1 != category2:
        # 如果有一方无类别，或类别不一致，则不合并（不允许无类别，直接切开）
        # if category1 is None or category2 is None or category1 != category2:
            return False
            
        self.add_node(node1)
        self.add_node(node2)
        root1 = self.find(node1)
        root2 = self.find(node2)
        
        if root1 == root2:
            return False
            
        # 按秩合并
        if self.rank[root1] > self.rank[root2]:
            self.parent[root2] = root1
        elif self.rank[root1] < self.rank[root2]:
            self.parent[root1] = root2
        else:
            self.parent[root2] = root1
            self.rank[root1] += 1
        return True

import os

# 处理单个CSV文件的函数
def process_file(file_path):
    nodes = set()
    edges = set()
    try:
        with open(file_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                src = row['source']
                # 特殊处理create类型的交易，因为create没有target，需要手动设置
                if row.get('trace_type') == 'create':
                    file_name = os.path.splitext(os.path.basename(file_path))[0]
                    tgt = file_name.lower()  # 使用文件名作为target
                    # 这样做是可以的，有两种情况。
                    # 第一种，该地址create了其他合约，那这里target会被写成它自身。这其实是不对的，但是这条交易接着就会被后面跳过自环的逻辑continue掉，这条交易就不被考虑了
                    # 第二种，该地址被create了，那这里target确实就是它自身。这条交易和刚才那条交易是同一条交易，不会被漏掉。
                else:
                    tgt = row['target']
                # 跳过自环
                if src == tgt:
                    continue
                nodes.update([src, tgt])
                # 边存储为排序元组确保无向性
                edge_tuple = tuple(sorted([src, tgt]))
                edges.add(edge_tuple)
    
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
    
    return nodes, edges

# 读取地址类别信息
def load_address_categories(json_file_path):
    with open(json_file_path, 'r') as f:
        data = json.load(f)
    
    categories = {}
    for address, info in data.items():
        if 'category' in info and info['category'] != "Other": # 如此一来，就把Other也标记成None
        # if 'category' in info:
            categories[address.lower()] = info['category']
        else:
            categories[address.lower()] = None  # 如果没有category字段，标记为None
    
    print(f"加载了 {len(categories)} 个地址的类别信息")
    return categories

# 主处理函数
def main():
    data_dir = r"/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth"
    csv_files = [os.path.join(data_dir, f) 
                for f in os.listdir(data_dir) 
                if f.endswith('.csv')]
    
    print(f"Found {len(csv_files)} CSV files")
    
    # 加载地址类别信息
    json_file_path = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth_sum_OtherSourcesAdded_enriched.json"
    address_categories = load_address_categories(json_file_path)
    
    # 第一阶段：并行处理所有文件提取节点和边
    start = time.time()
    pool = mp.Pool(processes=mp.cpu_count())
    results = pool.map(process_file, csv_files)
    pool.close()
    pool.join()
    
    # 合并结果
    all_nodes = set()
    all_edges = set()
    for nodes, edges in results:
        all_nodes |= nodes
        all_edges |= edges
        
    print(f"【数据统计】节点数: {len(all_nodes):,} | 边数: {len(all_edges):,}")
    print(f"数据加载耗时: {time.time()-start:.2f}秒")

    phish_nodes = set([filename[:-4] for filename in os.listdir(data_dir)])
    
    # 过滤掉没有类别信息的节点
    valid_nodes = set()
    for node in phish_nodes:
        if node.lower() in address_categories and address_categories[node.lower()] is not None:
            valid_nodes.add(node.lower())
    
    print(f"有类别信息的节点数: {len(valid_nodes):,}")
    
    # 第二阶段：使用并查集构建连通分量（只对有类别信息的节点）
    uf = UnionFind(address_categories)
    for node in valid_nodes:
        uf.add_node(node)
        
    start = time.time()
    edge_count = 0
    union_count = 0
    for i, (node1, node2) in enumerate(all_edges):
        node1_lower = node1.lower()
        node2_lower = node2.lower()
        if node1_lower in valid_nodes and node2_lower in valid_nodes:
            if uf.union(node1_lower, node2_lower):
                union_count += 1
        edge_count += 1
        if i % 1_000_000 == 0 and i > 0:
            print(f"已处理 {i//1_000_000}M 条边，成功合并 {union_count} 次...")
    
    print(f"并查集构建耗时: {time.time()-start:.2f}秒")
    print(f"总共尝试处理 {edge_count} 条边，成功合并 {union_count} 次")
    
    # 第三阶段：统计连通分量
    comp_counts = defaultdict(int)
    components = defaultdict(list)
    processed_nodes = set()  # 避免重复统计
    
    for node in valid_nodes:
        root = uf.find(node)
        if node not in processed_nodes:
            comp_counts[root] += 1
            components[root].append(node)
            processed_nodes.add(node)

    # 过滤出至少有2个成员的连通分量
    filtered_components = {root: nodes for root, nodes in components.items() if len(nodes) >= 2}
    filtered_comp_counts = {root: len(nodes) for root, nodes in filtered_components.items()}
    
    print(f"找到 {len(filtered_components)} 个至少包含2个节点的连通分量")
    
    # 保存所有连通分量到单独的CSV文件
    output_dir = r"/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/FrameworkAdjusted/top_components"
    os.makedirs(output_dir, exist_ok=True)
    
    # 按大小排序
    sorted_comps = sorted(filtered_comp_counts.items(), key=lambda x: x[1], reverse=True)
    
    # 保存所有连通分量（至少2个成员的）
    for i, (root, size) in enumerate(sorted_comps):
        # 使用连通分量的大小作为文件名的一部分，确保唯一性
        filename = os.path.join(output_dir, f"Top{str(i+1).rjust(4, '0')}-{root[:12]}_{i:04d}.csv")
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Node", "Category"])  # 写入表头
            for node in filtered_components[root]:
                category = address_categories.get(node, "")
                writer.writerow([node, category])
        print(f"已保存连通分量 #{i+1} (代表节点: {root[:12]}..., 大小: {size}) 到 {filename}")
    
    print(f"总共保存了 {len(sorted_comps)} 个连通分量文件")

if __name__ == "__main__":
    main()