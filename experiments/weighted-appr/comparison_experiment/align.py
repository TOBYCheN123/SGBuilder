import json

def filter_appr_by_evaluation_seeds(appr_file, eval_file, output_file):
    # 读取evaluation结果文件
    with open(eval_file, 'r') as f:
        eval_data = json.load(f)
    
    # 提取evaluation文件中的所有seed
    eval_seeds = set()
    for seed_detail in eval_data['per_seed_details']:
        eval_seeds.add(seed_detail['seed'])
    
    print(f"Found {len(eval_seeds)} seeds in evaluation file")
    
    # 读取APPR_result.json文件
    with open(appr_file, 'r') as f:
        appr_data = json.load(f)
    
    # 过滤APPR文件中的seed_to_expanded_nodes，只保留存在于evaluation文件中的seed
    original_count = len(appr_data['seed_to_expanded_nodes'])
    filtered_nodes = {}
    
    for seed, expanded_nodes in appr_data['seed_to_expanded_nodes'].items():
        if seed in eval_seeds:
            filtered_nodes[seed] = expanded_nodes
    
    # 更新APPR数据
    appr_data['seed_to_expanded_nodes'] = filtered_nodes
    
    filtered_count = len(filtered_nodes)
    print(f"Original seeds: {original_count}, Filtered seeds: {filtered_count}")
    
    # 保存过滤后的结果
    with open(output_file, 'w') as f:
        json.dump(appr_data, f, indent=2)
    
    print(f"Filtered result saved to {output_file}")

# 使用示例
if __name__ == "__main__":
    appr_file = "APPR_result.json"
    # appr_file = "BFS_result.json"
    # appr_file = "TTR_result.json"
    # appr_file = "PGDetector_result.json"
    
    eval_file = "evaluation_results_OURS_results_0301.json"
    # eval_file = "evaluation_results_OURS_results_nonStrict.json"
    # eval_file = "evaluation_results_OURS_results_strict.json"
    # eval_file = "evaluation_results_OURS_results_directCC.json"

    output_file = f"{appr_file[:-5]}-under-{eval_file}"
    
    filter_appr_by_evaluation_seeds(appr_file, eval_file, output_file)
