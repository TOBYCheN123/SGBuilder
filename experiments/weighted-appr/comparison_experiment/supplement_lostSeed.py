import json

def merge_json_files(ours_file, pgdetector_file, output_file):
    # 读取两个JSON文件
    with open(ours_file, 'r', encoding='utf-8') as f:
        ours_data = json.load(f)
    
    with open(pgdetector_file, 'r', encoding='utf-8') as f:
        pgdetector_data = json.load(f)
    
    # 获取两个文件中的keys
    ours_keys = set(ours_data.get("seed_to_expanded_nodes", {}).keys())
    pgdetector_keys = set(pgdetector_data.get("seed_to_expanded_nodes", {}).keys())
    
    # 找出PGDetector中有但OURS中缺少的keys
    missing_keys = pgdetector_keys - ours_keys
    
    print(f"OURS keys count: {len(ours_keys)}")
    print(f"PGDetector keys count: {len(pgdetector_keys)}")
    print(f"Missing keys count: {len(missing_keys)}")
    print(f"Missing keys: {missing_keys}")
    
    # 复制OURS数据
    merged_data = ours_data.copy()
    
    # 将缺失的keys添加到merged_data中，值为空列表
    if "seed_to_expanded_nodes" not in merged_data:
        merged_data["seed_to_expanded_nodes"] = {}
    
    for key in missing_keys:
        merged_data["seed_to_expanded_nodes"][key] = []
    
    # 写入新的完整JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)
    
    print(f"Merged JSON saved to {output_file}")

# 使用示例
if __name__ == "__main__":
    ours_file = "OURS_results_0226.json"
    pgdetector_file = "APPR_result-under-evaluation_results_OURS_results_nonStrict.json"
    output_file = "OURS_results_0226.json"
    
    merge_json_files(ours_file, pgdetector_file, output_file)