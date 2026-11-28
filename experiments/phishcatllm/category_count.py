import json
from collections import Counter

def get_category_statistics(json_file_path):
    """
    获取category统计信息，返回Counter对象
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        categories = [item['category'] for item in data if 'category' in item]
        return Counter(categories)
        
    except Exception as e:
        print(f"处理文件时发生错误: {e}")
        return Counter()

# 使用示例
if __name__ == "__main__":
    # 替换为你的JSON文件路径
    stats = get_category_statistics("TopicGPT_toBeEvaled.json")
    
    if stats:
        print(f"不同category种类数: {len(stats)}")
        print("各类别数量:")
        for category, count in stats.most_common():
            print(f"  {category}: {count}")