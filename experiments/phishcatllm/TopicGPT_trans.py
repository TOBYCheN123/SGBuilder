import json
import re

# 读取原始文件
with open('TopicGPT_gpt5.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 构造输出结构
output = []

for item in data:
    alert_text = item[0].strip()  # 第一个元素是alert文本，去掉首尾空格
    
    # 第二个元素是分类描述
    category_text = item[1]
    
    # 提取[1]和\n之间的内容作为category
    # 使用正则表达式匹配[1]后面的内容直到换行符
    match = re.search(r'\[1\]\s*(.*?)\s*\n', category_text)
    if match:
        category = match.group(1).strip()
    else:
        # 如果没有找到换行符，尝试提取[1]后面的所有内容
        match = re.search(r'\[1\]\s*(.*)$', category_text)
        if match:
            category = match.group(1).strip()
        else:
            category = "Unknown"
    
    # 如果category中包含冒号，只取冒号前的部分
    if ':' in category:
        category = category.split(':', 1)[0].strip()

    output.append({
        "alert": alert_text,
        "category": category
    })

# 写入输出文件
with open('TopicGPT_gpt5_toBeEvaled.json', 'w', encoding='utf-8') as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"处理完成，共处理了 {len(output)} 条记录")