# 根据并查集的结果，去eth目录下找到对应账户的交易记录，并将同一个连通分量里的所有账户的交易记录合并到同一个csv中
import os
import pandas as pd
from pathlib import Path

def merge_csv_files(directory, requirement_list, output_file):
    # 将需求列表转为集合（O(1)查找时间）
    requirement_set = set(requirement_list)
    matching_files = []
    
    # 使用pathlib高效扫描目录
    dir_path = Path(directory)
    
    # 第一遍扫描：快速识别匹配的文件
    for csv_path in dir_path.glob('*.csv'):
        stem = csv_path.stem  # 获取不带扩展名的文件名
        if stem in requirement_set:
            matching_files.append(csv_path)
    
    # 验证文件存在性
    existing_files = [str(f) for f in matching_files if f.exists()]
    print(f"找到 {len(existing_files)}/{len(requirement_list)} 个匹配文件")
    
    # 使用pandas合并文件（自动处理列对齐）
    if existing_files:
        df_list = []
        for file in existing_files:
            df_list.append(pd.read_csv(file))
        merged_df = pd.concat(df_list, ignore_index=True)

        # 添加去重操作 - 假设所有列都相同才认为是重复记录
        merged_df = merged_df.drop_duplicates()

        merged_df.to_csv(output_file, index=False)
        return True
    else:
        print("未找到匹配文件")
        return False

# 示例使用
if __name__ == "__main__":
    CSV_DIR = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth"
    for component in os.listdir("./top_components_withAux"): 
        # if not component.startswith("Top00"): # 第一个连通分量太大了，单独处理
        #     continue
        REQUIREMENTS = pd.read_csv("./top_components_withAux/" + component)['Node']
        OUTPUT = f"./components_csv_withAux/{component}"
        
        merge_csv_files(CSV_DIR, REQUIREMENTS, OUTPUT)
        print(f"{component} done")