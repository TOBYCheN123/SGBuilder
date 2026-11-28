import json

# 读取JSON文件
with open('./eth_sum_OtherSourcesAdded.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取所有alert字段并去重
alerts = {item['alert'] for item in data.values() if 'alert' in item}

# 写入txt文件
with open('alerts.txt', 'w', encoding='utf-8') as f:
    for alert in alerts:
        if alert:
            alert = alert.replace("\n", " ")
            f.write(alert + '\n')

print(f"共提取到 {len(alerts)} 个唯一的alert")