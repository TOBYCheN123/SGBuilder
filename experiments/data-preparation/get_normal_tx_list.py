import os
import csv
import json
from collections import defaultdict
csv.field_size_limit(1 * 1024 * 1024 * 1024) # 1G

# (1) 读取排除地址
with open('./eth.json', 'r') as f:
    exclude_addrs = set(json.load(f).keys())  # 获取所有key并转为集合

result = defaultdict(dict)  # 存储结果的字典

# (2) 遍历components_csv目录下所有CSV文件
csv_dir = "./components_csv"
for filename in os.listdir(csv_dir):
    if not filename.endswith('.csv'):
        continue
    # if filename.startswith('Top00'): # 不做最大的那个连通分量
    #     continue

    component_name = os.path.splitext(filename)[0]  # 获取不带后缀的文件名
    
    with open(os.path.join(csv_dir, filename), 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        
        for row in reader:
            target_addr = row['target']
            # 跳过需要排除的地址
            if target_addr in exclude_addrs:
                continue
            
            # (3) 保存结果（地址只关联首次出现的组件）
            if target_addr not in result:
                result[target_addr] = {"component": component_name}

# 保存结果到JSON文件
output_file = "normal_address_received_money_0914.json"
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2)

print(f"处理完成! 共收集 {len(result)} 个地址, 结果已保存至 {output_file}")