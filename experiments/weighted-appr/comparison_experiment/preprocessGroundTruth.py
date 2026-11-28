# preprocess_ground_truth.py
import os
import csv
import json

def preprocess_ground_truth(ground_truth_dir):
    """
    预处理ground truth数据，将所有CSV文件整合成一个便于查询的JSON结构
    结构：{
        "address_to_group": {"address": "group_name"},
        "groups": {"group_name": ["address1", "address2", ...]}
    }
    """
    address_to_group = {}
    groups = {}
    
    csv_files = [f for f in os.listdir(ground_truth_dir) if f.endswith('.csv')]
    print(f"Found {len(csv_files)} CSV files to process")
    
    for i, csv_file in enumerate(csv_files):
        if i % 100 == 0:
            print(f"Processing {i}/{len(csv_files)}")
        
        group_name = csv_file.replace('.csv', '')
        csv_path = os.path.join(ground_truth_dir, csv_file)
        
        addresses_in_group = []
        
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'Node' in row:
                    address = row['Node'].strip()
                    if address:
                        address_to_group[address] = group_name
                        addresses_in_group.append(address)
        
        groups[group_name] = addresses_in_group
    
    result = {
        "address_to_group": address_to_group,
        "groups": groups
    }
    
    # 保存预处理结果
    output_file = "ground_truth_nonStrict.json"
    # output_file = "ground_truth_strict.json"
    # output_file = "ground_truth_directCC.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"Preprocessing completed. Results saved to {output_file}")
    print(f"Total addresses in ground truth: {len(address_to_group)}")
    print(f"Total groups: {len(groups)}")
    
    return result

if __name__ == "__main__":
    ground_truth_dir = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/FrameworkAdjusted/top_components"
    # ground_truth_dir = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/FrameworkAdjusted_strict/top_components"
    # ground_truth_dir = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/top_components"
    preprocess_ground_truth(ground_truth_dir)