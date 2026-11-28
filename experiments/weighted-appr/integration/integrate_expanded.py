import os
import json

real_time_expand_dirs = [
    # slave1@node2:/path/to/sgbuilder-data/slave1/SGBuilderExp/expander-0131/real_time_expand/",
    # slave2@node3:/path/to/sgbuilder-data/slave2/SGBuilderExp/expander-0131/real_time_expand/",
    # slave4@node5:/path/to/sgbuilder-data/slave4/SGBuilderExp/expander-0130/real_time_expand/",
    # slave5@node6:/path/to/sgbuilder-data/slave5/SGBuilderExp/expander-0130/real_time_expand/",
    # master@node7:/path/to/sgbuilder-data/SGBuilderExp/expander-0131/real_time_expand/",
    # slave1@node8:/path/to/sgbuilder-data/SGBuilderExp/expander-0131/real_time_expand",
    # slave2@node9:/path/to/sgbuilder-data/SGBuilderExp/expander-0131/real_time_expand/",
    # slave3@node10:/path/to/sgbuilder-data/SGBuilderExp/expander-0130/real_time_expand/",
    # slave4@node11:/path/to/sgbuilder-data/SGBuilderExp/expander-0131/real_time_expand/",
    # slave5@node12:/path/to/sgbuilder-data/SGBuilderExp/expander-0131/real_time_expand/",
    # system1@node13:/path/to/sgbuilder-data/system1/SGBuilderExp/expander-0131/real_time_expand/",
    # system2@node14:/path/to/sgbuilder-data/system2/SGBuilderExp/expander-0131/real_time_expand/",
    # "./to_be_integrated"
    # "./to_be_integrated_exp"
    # "./to_be_integrated_exp_0226"
    "./to_be_integrated_0308"
    # "../comparison_experiment/tmp_ours_0301"
]

def merge_seed_data():
    # 存储合并后的结果
    merged_result = {}
    
    # 遍历每个目录
    for directory in real_time_expand_dirs:
        print(f"Processing directory: {directory}")
        
        # 遍历目录中的所有json文件
        for filename in os.listdir(directory):
            if filename.endswith('.json'):
                filepath = os.path.join(directory, filename)
                
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # 提取seed_to_expanded_nodes字段
                    seed_data = data.get('seed_to_expanded_nodes', {})
                    
                    # 合并到总结果中
                    for seed, nodes in seed_data.items():
                        if seed in merged_result:
                            # 如果seed已存在，合并节点列表（去重）
                            existing_nodes = set(merged_result[seed])
                            new_nodes = set(nodes)
                            merged_result[seed] = list(existing_nodes.union(new_nodes))
                        else:
                            merged_result[seed] = nodes
                    
                    print(f"  Processed: {filename}")
                    
                except Exception as e:
                    print(f"  Error processing {filepath}: {e}")
    
    # 将合并后的结果保存到新文件
    output_data = {
        "seed_to_expanded_nodes": merged_result
    }
    
    # with open('OURS_results_0301.json', 'w', encoding='utf-8') as f:
    with open('integrated_aux_0308.json', 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Merge completed! Total seeds: {len(merged_result)}")
    print("Output saved to: integrated_aux.json")

if __name__ == "__main__":
    merge_seed_data()