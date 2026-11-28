import os
import json
import csv
from collections import Counter

# 设置路径
components_dir = './top_components_withAux'
enriched_json_path = 'eth_sum_OtherSourcesAdded_enriched.json'
output_file = 'high_purity_components.csv'

# 纯度阈值和最小节点数
purity_threshold = 0.8
min_nodes = 5

# 加载 enriched JSON 数据
with open(enriched_json_path, 'r', encoding='utf-8') as f:
    enriched_data = json.load(f)

# 存储结果
high_purity_components = []

# 遍历所有 CSV 文件
for filename in os.listdir(components_dir):
    if not filename.endswith('.csv'):
        continue

    filepath = os.path.join(components_dir, filename)
    
    addresses = []
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if row:
                addresses.append(row[0])

    if len(addresses) < min_nodes:
        continue

    categories = []
    for addr in addresses:
        info = enriched_data.get(addr)
        if info and 'category' in info:
            categories.append(info['category'])
        else:
            categories.append('Unknown')

    if not categories:
        continue

    counter = Counter(categories)
    total = len(categories)
    most_common_category, count = counter.most_common(1)[0]
    purity = count / total

    if purity >= purity_threshold:
        high_purity_components.append({
            'filename': filename,
            'main_category': most_common_category,
            'purity': round(purity, 4),
            'total_nodes': total
        })

# 输出高纯度连通分量信息到 CSV 文件
with open(output_file, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['filename', 'main_category', 'purity', 'total_nodes'])
    writer.writeheader()
    writer.writerows(high_purity_components)

print(f"[INFO] 分析完成。共找到 {len(high_purity_components)} 个高纯度连通分量（节点数 ≥ {min_nodes} 且纯度 ≥ {purity_threshold}）。")
print(f"[INFO] 结果已保存至 '{output_file}'")