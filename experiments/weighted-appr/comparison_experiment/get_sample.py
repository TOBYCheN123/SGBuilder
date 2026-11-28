# import json

# def extract_seeds_from_json(json_file_path, output_txt_path):
#     """
#     从JSON文件中提取所有seed地址并写入txt文件
#     """
#     with open(json_file_path, 'r', encoding='utf-8') as f:
#         data = json.load(f)
    
#     # 提取所有seed
#     seeds = [item['seed'] for item in data.get('per_seed_details', []) if 'seed' in item]
    
#     # 写入txt文件
#     with open(output_txt_path, 'w', encoding='utf-8') as f:
#         f.write('\n'.join(seeds) + '\n')
    
#     print(f"Successfully extracted {len(seeds)} seeds to {output_txt_path}")

# # 直接调用函数
# if __name__ == "__main__":
#     # 替换为你的实际文件路径
#     input_json_file = "evaluation_results_OURS_results_step1.json"  # 输入的JSON文件路径
#     output_txt_file = "sampled_addresses-0204.txt"          # 输出的TXT文件路径
    
#     extract_seeds_from_json(input_json_file, output_txt_file)