import json
import glob

# 获取所有匹配的JSON文件
files = glob.glob("expanded_phishing_network*.json")

# 读取所有数据并去重
all_urls = set()
for file in files:
    with open(file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        all_urls.update(data)

# 保存合并后的结果
with open('aux_accounts.json', 'w', encoding='utf-8') as f:
    json.dump(list(all_urls), f, ensure_ascii=False, indent=2)

print(f"合并完成！共 {len(all_urls)} 个唯一条目")