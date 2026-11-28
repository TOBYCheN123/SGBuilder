import os
import json

def analyze_expanded_nodes():
    # 加载原始数据
    original_data_path = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth_sum_OtherSourcesAdded_enriched.json"
    
    print("Loading original data...")
    with open(original_data_path, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    
    original_addresses = set(original_data.keys()) if isinstance(original_data, dict) else set()
    print(f"Original addresses loaded: {len(original_addresses)}")
    
    # 加载合并后的expanded数据
    merged_file = 'integrated_aux_0308.json'
    print(f"Loading merged data from {merged_file}...")
    
    with open(merged_file, 'r', encoding='utf-8') as f:
        merged_data = json.load(f)
    
    seed_to_expanded = merged_data.get('seed_to_expanded_nodes', {})
    
    # 收集所有expanded节点
    all_expanded_nodes = set()
    for seed, nodes in seed_to_expanded.items():
        for node in nodes:
            all_expanded_nodes.add(node.lower())
    
    # 排除原始数据中的地址
    expanded_excluding_original = all_expanded_nodes - original_addresses
    
    print(f"\n=== Results ===")
    print(f"Total unique expanded nodes: {len(all_expanded_nodes)}")
    print(f"Unique expanded nodes after excluding original data: {len(expanded_excluding_original)}")
    print(f"Intersection (duplicates): {len(all_expanded_nodes.intersection(original_addresses))}")
    
    return len(expanded_excluding_original)

# 运行分析
if __name__ == "__main__":
    result = analyze_expanded_nodes()
    print(f"\nFinal count of unique expanded nodes (excluding original): {result}")