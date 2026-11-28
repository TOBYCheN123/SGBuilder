import json
import os
from pathlib import Path
import csv

def read_csv_lines_without_pandas(file_path):
    """不使用pandas读取CSV文件"""
    lines = []
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for line in reader:
            lines.append(line)
    return lines

def write_csv_without_pandas(file_path, data):
    """不使用pandas写入CSV文件"""
    with open(file_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(data)

def merge_csv_files_no_pandas(directories, requirement_list, output_file):
    """不使用pandas合并CSV文件"""
    requirement_set = set(requirement_list)
    matching_files = []
    
    # 遍历多个目录寻找匹配文件
    for directory in directories:
        dir_path = Path(directory)
        if not dir_path.exists():
            continue
            
        for csv_path in dir_path.glob('*.csv'):
            stem = csv_path.stem
            if stem in requirement_set:
                matching_files.append(csv_path)
                requirement_set.discard(stem)
    
    print(f"找到 {len(matching_files)}/{len(requirement_list)} 个匹配文件")
    if requirement_set:
        print(f"未找到的文件: {list(requirement_set)}")
    
    if not matching_files:
        print("未找到匹配文件")
        return False
    
    # 读取所有CSV文件内容
    all_data = []
    headers = None
    seen_rows = set()  # 用于去重
    
    for file_path in matching_files:
        try:
            lines = read_csv_lines_without_pandas(file_path)
            if not lines:
                continue
                
            # 处理表头
            file_headers = tuple(lines[0])
            if headers is None:
                headers = file_headers
            elif file_headers != headers:
                # 如果表头不同，统一使用第一个表头，跳过后续文件的表头
                lines = lines[1:]
            
            # 添加数据行（去重）
            for row in lines[1:]:
                row_tuple = tuple(row)
                if row_tuple not in seen_rows:
                    seen_rows.add(row_tuple)
                    all_data.append(row)
                    
            print(f"成功读取: {file_path}")
        except Exception as e:
            print(f"读取文件失败 {file_path}: {e}")
    
    if not all_data:
        print("没有成功读取任何数据")
        return False
    
    # 写入合并后的文件
    final_data = [list(headers)] + all_data if headers else all_data
    write_csv_without_pandas(output_file, final_data)
    return True

def build_criminal_groups_subgraphs():
    """根据withAux_ground_truth.json构建团伙子图"""
    # 读取ground truth
    with open('./withAux_ground_truth.json', 'r', encoding='utf-8') as f:
        ground_truth = json.load(f)
    
    # 定义CSV目录
    CSV_DIRS = [
        "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth",
        "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/tmp",
        "/path/to/sgbuilder-data/slave1/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/slave2/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/slave4/SGBuilderExp/expander-0130/tmp",
        "/path/to/sgbuilder-data/slave5/SGBuilderExp/expander-0130/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0130/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/system1/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/system2/SGBuilderExp/expander-0131/tmp",
    ]
    
    # 确保输出目录存在
    os.makedirs("./FrameworkAdjusted/components_csv_withAux", exist_ok=True)
    
    # 为每个组构建子图
    groups = ground_truth.get('groups', {})
    total_groups = len(groups)
    
    print(f"开始处理 {total_groups} 个团伙...")
    
    for i, (group_name, addresses) in enumerate(groups.items(), 1):
        output_file = f"./FrameworkAdjusted/components_csv_withAux/{group_name}.csv"
        
        print(f"[{i}/{total_groups}] 正在处理团伙: {group_name}, 包含 {len(addresses)} 个地址")
        
        success = merge_csv_files_no_pandas(CSV_DIRS, addresses, output_file)
        if success:
            print(f"  ✓ {group_name} 合并成功")
        else:
            print(f"  ✗ {group_name} 合并失败")
    
    print(f"\n处理完成！共处理 {total_groups} 个团伙")

if __name__ == "__main__":
    build_criminal_groups_subgraphs()
