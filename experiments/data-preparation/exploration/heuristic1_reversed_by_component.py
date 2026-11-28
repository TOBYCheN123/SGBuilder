import os
import json
from collections import defaultdict

# 1. 构建地址到component的映射，并记录每个组件的地址总数
component_address_count = {}  # 组件地址数 {component_name: address_count}
address_to_component = {}    # 地址到组件的映射 {address: component_name}

# 遍历top_components目录下的所有CSV文件
components_dir = "../top_components"
for filename in os.listdir(components_dir):
    if filename.startswith("Top00"): # 不处理top00
        continue

    if not filename.endswith('.csv'):
        continue
    
    component_name = filename[:-4]  # 去除.csv后缀
    filepath = os.path.join(components_dir, filename)
    
    # 统计地址数量
    address_count = 0
    with open(filepath, 'r') as f:
        next(f)  # 跳过标题行"Node"
        for line in f:
            if line.strip():  # 非空行
                address_count += 1
                addr = line.strip().lower()
                # 保存地址到组件的映射
                if addr not in address_to_component:
                    address_to_component[addr] = component_name
    
    component_address_count[component_name] = address_count

print(f"Loaded {len(address_to_component)} addresses from {len(component_address_count)} components")

# 2. 处理conjecture1.txt文件
component_matches = defaultdict(int)  # 每个组件匹配的行数

with open('../conjecture1_phishing.txt', 'r') as f:
    line_count = 0
    matched_line_count = 0
    for line in f:
        line = line.strip()
        if not line:
            continue
        
        # 分割行并处理地址
        parts = line.split(',')
        if len(parts) < 2:
            print(f"Skipping invalid line: {line}")
            continue
        
        addr1 = parts[0].strip().lower()
        addr2 = parts[1].strip().lower()
        line_count += 1
        
        # 检查两个地址是否在同一个组件中
        comp1 = address_to_component.get(addr1)
        comp2 = address_to_component.get(addr2)
        
        if comp1 and comp1 == comp2:
            component_matches[comp1] += 1
            matched_line_count += 1

print(f"Processed {line_count} pairs from conjecture1.txt")

# 3. 计算结果并保存
result = {}

for comp, address_count in component_address_count.items():
    # 获取该组件的匹配行数（如果没有则为0）
    matches = component_matches.get(comp, 0)
    # 计算比率（匹配行数 / 组件地址总数）
    ratio = matches / address_count if address_count > 0 else 0
    result[comp] = (address_count, matches, ratio)

# 保存结果到JSON文件
output_file = "按连通分量满足启发式1比例-只有native.json"
with open(output_file, 'w') as f:
    json.dump(result, f, indent=2, sort_keys=True)

print(f"Analysis complete! Results saved to {output_file}")
print(f"Summary:")
print(f"Total components: {len(component_address_count)}")
print(f"Total pairs matched in same component: {matched_line_count}")
print(f"Top 5 components by address count:")
for comp, (count, matches, ratio) in sorted(result.items(), key=lambda x: x[1][0], reverse=True)[:5]:
    print(f"- {comp}: {count} addresses, {matches} matched pairs ({ratio:.6f} ratio)")