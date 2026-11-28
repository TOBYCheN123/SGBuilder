# get_components_csv_withAux.py
# 根据并查集的结果，去eth目录和指定目录下找到对应账户的交易记录，并将同一个连通分量里的所有账户的交易记录合并到同一个csv中
import os
import pandas as pd
from pathlib import Path

def merge_csv_files(directories, requirement_list, output_file):
    # 将需求列表转为集合（O(1)查找时间）
    requirement_set = set(requirement_list)
    matching_files = []
    
    # 遍历多个目录
    for directory in directories:
        dir_path = Path(directory)
        if not dir_path.exists():
            print(f"目录不存在: {directory}")
            continue
            
        # 在当前目录中查找匹配的文件
        for csv_path in dir_path.glob('*.csv'):
            stem = csv_path.stem  # 获取不带扩展名的文件名
            if stem in requirement_set:
                matching_files.append(csv_path)
                requirement_set.discard(stem)  # 找到后从需求集合中移除，避免重复查找
    
    # 如果还有未找到的文件，在另一个目录中继续查找
    if requirement_set:  # 如果还有未找到的文件
        for directory in directories:
            dir_path = Path(directory)
            if not dir_path.exists():
                continue
                
            for csv_path in dir_path.glob('*.csv'):
                stem = csv_path.stem
                if stem in requirement_set:
                    matching_files.append(csv_path)
                    requirement_set.discard(stem)
    
    # 验证文件存在性
    existing_files = [str(f) for f in matching_files if f.exists()]
    print(f"找到 {len(existing_files)}/{len(requirement_list)} 个匹配文件")
    
    if requirement_set:
        print(f"未找到的文件: {list(requirement_set)}")
    
    # 使用pandas合并文件（自动处理列对齐）
    if existing_files:
        df_list = []
        for file in existing_files:
            try:
                df = pd.read_csv(file)
                df_list.append(df)
                print(f"成功读取: {file}")
            except Exception as e:
                print(f"读取文件失败 {file}: {e}")
        
        if df_list:
            merged_df = pd.concat(df_list, ignore_index=True)

            # 添加去重操作 - 假设所有列都相同才认为是重复记录
            merged_df = merged_df.drop_duplicates()

            merged_df.to_csv(output_file, index=False)
            return True
        else:
            print("没有成功读取任何文件")
            return False
    else:
        print("未找到匹配文件")
        return False

# 示例使用
if __name__ == "__main__":
    # 定义两个目录
    CSV_DIRS = [
        "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth",
        "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/tmp",
        # "/path/to/sgbuilder-data/slave1/SGBuilderExp/expander-0131/tmp/",
        # "/path/to/sgbuilder-data/slave2/SGBuilderExp/expander-0131/tmp/",
        # "/path/to/sgbuilder-data/slave4/SGBuilderExp/expander-0130/tmp/",
        # "/path/to/sgbuilder-data/slave5/SGBuilderExp/expander-0130/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0130/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp/",
        "/path/to/sgbuilder-data/system1/SGBuilderExp/expander-0131/tmp/",
        "/path/to/sgbuilder-data/system2/SGBuilderExp/expander-0131/tmp/",

    ]
    
    # 确保输出目录存在
    os.makedirs("./components_csv_withAux", exist_ok=True)
    
    for component in os.listdir("./top_components_withAux"): 
        REQUIREMENTS = pd.read_csv("./top_components_withAux/" + component)['Node']
        OUTPUT = f"./components_csv_withAux/{component}"
        
        success = merge_csv_files(CSV_DIRS, REQUIREMENTS, OUTPUT)
        if success:
            print(f"{component} 合并成功")
        else:
            print(f"{component} 合并失败")