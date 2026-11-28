import os
import pandas as pd
import numpy as np
import glob
import re
import json
from collections import Counter

# --- 配置路径 ---
subgraphs_dir = './FrameworkAdjusted/components_csv_withAux'
labels_dir = './FrameworkAdjusted/nodes_info'
js_dir = './FrameworkAdjusted/generated_js'

# --- 目标设置 ---
TARGET_COUNT = 5  # 找到几个就停止
TARGET_KEYWORDS = ['poison']  # 优先寻找包含这些关键词的类别

def extract_js_data(js_content):
    match = re.search(r'data\s*=\s*(\{.*\});', js_content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            return None
    return None

def get_main_category(json_file_path):
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        labels = [item['label'] for item in data if item.get('label') != "Expanded"]
        if labels:
            return Counter(labels).most_common(1)[0][0]
    except:
        pass
    return "Unknown"

def check_and_print_frontrunners(subgraph_path, js_path, label_path):
    """
    检查单个文件，如果找到符合条件的地址，直接打印并返回 True
    否则返回 False
    """
    try:
        # 1. 快速加载必要数据
        df = pd.read_csv(subgraph_path, usecols=['source', 'target', 'block']) # 只加载需要的列，加速IO
        if 'block' not in df.columns or df.empty:
            return False

        with open(js_path, 'r', encoding='utf-8') as f:
            js_data = extract_js_data(f.read())
        if not js_data or 'nodes' not in js_data:
            return False

        # 2. 获取团伙成员
        gang_members = set(node['id'].lower() for node in js_data['nodes'] if node.get('label') not in ["Normal"])
        if not gang_members:
            return False

        # 3. 获取类别
        category = get_main_category(label_path)
        is_target_category = any(kw in category.lower() for kw in TARGET_KEYWORDS)

        # 4. 核心检测逻辑
        found_any = False
        grouped = df.groupby(['source', 'target'])

        for (src, tgt), group in grouped:
            if len(group) < 3: continue
            
            src_lower = str(src).lower()
            if src_lower not in gang_members: continue

            # 计算平均区块间隔
            # 注意：这里为了速度，如果数据量极大，可以只取前10个间隔计算均值作为启发式判断
            blocks = group.sort_values('block')['block'].tolist()
            if len(blocks) < 2: continue
            
            # 优化：只计算前5个间隔的平均值，如果已经很大则跳过，避免全量计算
            intervals = [blocks[i+1] - blocks[i] for i in range(min(5, len(blocks)-1))]
            avg_interval = np.mean(intervals)
            
            if avg_interval <= 5:
                if not found_any:
                    print("\n" + "="*70)
                    print(f"【发现目标】")
                    print(f"文件: {os.path.basename(label_path)}")
                    print(f"类型: {category} {'(匹配目标类型)' if is_target_category else ''}")
                    print(f"地址列表:")
                    found_any = True
                
                print(f"  -> {src_lower}")
        
        if found_any:
            print("="*70)
            return True, is_target_category
        return False, is_target_category

    except Exception as e:
        # print(f"Error processing: {e}") # 调试时可打开
        return False, False

def main():
    print(f"开始极速扫描... 目标: 找到 {TARGET_COUNT} 个 Address Poisoning 相关的 Frontrunners")
    print("一旦找到足够数量的目标类型地址，程序将立即停止。\n")

    label_files = glob.glob(os.path.join(labels_dir, "*.json"))
    
    found_count = 0
    target_found_count = 0

    # 打乱文件顺序，避免总是从同一个字母开头的文件开始，增加抽样随机性
    import random
    random.shuffle(label_files)

    for label_file in label_files:
        if target_found_count >= TARGET_COUNT:
            break
            
        filename_no_ext = os.path.basename(label_file).replace('.json', '')
        subgraph_file = os.path.join(subgraphs_dir, f"{filename_no_ext}.csv")
        js_file = os.path.join(js_dir, f"{filename_no_ext}_graph.js")
        
        if not all(os.path.exists(f) for f in [subgraph_file, js_file]):
            continue

        result, is_target = check_and_print_frontrunners(subgraph_file, js_file, label_file)
        
        if result:
            found_count += 1
            if is_target:
                target_found_count += 1
                print(f">>> 进度: 已找到 {target_found_count}/{TARGET_COUNT} 个目标类型团伙")

    print(f"\n扫描结束。共检查了部分文件，找到 {found_count} 个含 Frontrunner 的团伙。")
    if target_found_count > 0:
        print(f"其中 {target_found_count} 个属于目标类型 (Poisoning/Impersonation)。")

if __name__ == "__main__":
    main()