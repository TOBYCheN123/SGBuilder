import os
import csv
import json
import time
import multiprocessing as mp
from collections import defaultdict
csv.field_size_limit(1 * 1024 * 1024 * 1024) # 1G

# 并查集实现（路径压缩 + 按秩合并）
class UnionFind:
    def __init__(self):
        self.parent = {}
        self.rank = {}
    
    def add_node(self, node):
        if node not in self.parent:
            self.parent[node] = node
            self.rank[node] = 0
            
    def find(self, node):
        if self.parent[node] != node:
            self.parent[node] = self.find(self.parent[node])
        return self.parent[node]
    
    def union(self, node1, node2):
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

# 修改后的处理单个CSV文件的函数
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

# 主处理函数
def main():
    # 读取之前生成的JSON文件
    json_file = r"/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/WeightedAPPR/aux_accounts.json"
    with open(json_file, 'r', encoding='utf-8') as f:
        phishing_urls = json.load(f)
    
    print(f"从JSON文件读取到 {len(phishing_urls)} 个钓鱼网站")
    
    # 获取eth目录下的CSV文件
    eth_dir = r"/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth"
    eth_csv_files = [os.path.join(eth_dir, f) 
                    for f in os.listdir(eth_dir) 
                    if f.endswith('.csv')]
    
    # 在tmp目录下查找对应的CSV文件
    tmp_dir = r"/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/tmp"
    tmp_csv_files = []
    for url in phishing_urls:
        csv_filename = url + ".csv"
        csv_path = os.path.join(tmp_dir, csv_filename)
        if os.path.exists(csv_path):
            tmp_csv_files.append(csv_path)
    
    # 合并所有CSV文件
    all_csv_files = eth_csv_files + tmp_csv_files
    print(f"eth目录下找到 {len(eth_csv_files)} 个CSV文件")
    print(f"tmp目录下找到 {len(tmp_csv_files)} 个CSV文件")
    print(f"总共处理 {len(all_csv_files)} 个CSV文件")
    
    # 第一阶段：并行处理所有文件提取节点和边
    start = time.time()
    pool = mp.Pool(processes=mp.cpu_count())
    results = pool.map(process_file, all_csv_files)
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

    # 获取所有钓鱼账号节点（eth目录和tmp目录的）
    phish_nodes = set()
    # eth目录下的文件
    for csv_file in eth_csv_files:
        filename = os.path.splitext(os.path.basename(csv_file))[0]
        phish_nodes.add(filename.lower())
    # tmp目录下的文件
    for csv_file in tmp_csv_files:
        filename = os.path.splitext(os.path.basename(csv_file))[0]
        phish_nodes.add(filename.lower())
    
    # 第二阶段：使用并查集构建连通分量
    uf = UnionFind()
    for node in phish_nodes:
        uf.add_node(node)
        
    start = time.time()
    for i, (node1, node2) in enumerate(all_edges):
        if node1 in phish_nodes and node2 in phish_nodes:
            uf.union(node1, node2)
        if i % 1_000_000 == 0 and i > 0:
            print(f"已处理 {i//1_000_000}M 条边...")
    
    print(f"并查集构建耗时: {time.time()-start:.2f}秒")
    
    # 第三阶段：统计连通分量
    comp_counts = defaultdict(int)
    components = defaultdict(list)
    for node in phish_nodes:
        root = uf.find(node)
        comp_counts[root] += 1
        components[root].append(node)
    
    # 结果分析
    sorted_comps = sorted(comp_counts.items(), key=lambda x: x[1], reverse=True)
    print(f"\n【连通分量统计】")
    print(f"总连通分量数: {len(sorted_comps):,}")
    print("Top 5连通分量:")
    for i, (root, size) in enumerate(sorted_comps[:5]):
        print(f"  #{i+1}: 代表节点 {root[:10]}... 大小={size:,}")

    # 保存所有连通分量到单独的CSV文件
    output_dir = r"/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/top_components_withAux"
    os.makedirs(output_dir, exist_ok=True)
    
    for i, (root, size) in enumerate(sorted_comps):
        filename = os.path.join(output_dir, f"Top{str(i).rjust(2, '0')}-{root}.csv")
        with open(filename, 'w') as f:
            f.write("Node\n")  # 写入表头
            for node in components[root]:
                f.write(f"{node}\n")
        print(f"已保存连通分量 #{i+1} (代表节点: {root}) 到 {filename}")

if __name__ == "__main__":
    main()