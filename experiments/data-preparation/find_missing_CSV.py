import json
import os
from pathlib import Path
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

def find_missing_files_batch(groups, csv_dirs, batch_size=100):
    """
    批量查找缺失文件 - 更高效的方式
    """
    # 1. 收集所有需要查找的文件名
    all_required_files = set()
    group_to_files = {}
    
    for group_name, addresses in groups.items():
        group_to_files[group_name] = set(addresses)
        all_required_files.update(addresses)
    
    print(f"总共需要查找 {len(all_required_files)} 个不同的文件")
    
    # 2. 在所有目录中预扫描存在的文件
    existing_files = set()
    for csv_dir in csv_dirs:
        dir_path = Path(csv_dir)
        if dir_path.exists():
            # 只保留文件名（不含扩展名）用于匹配
            for csv_file in dir_path.glob('*.csv'):
                existing_files.add(csv_file.stem)
    
    print(f"在指定目录中找到 {len(existing_files)} 个现有文件")
    
    # 3. 快速确定每个组中缺失的文件
    missing_files_all = []
    found_count = 0
    missing_count = 0
    
    for group_name, required_files in group_to_files.items():
        missing_in_group = required_files - existing_files
        if missing_in_group:
            missing_files_all.extend([(group_name, f) for f in missing_in_group])
        
        found_in_group = required_files & existing_files
        found_count += len(found_in_group)
        missing_count += len(missing_in_group)
    
    return missing_files_all, found_count, missing_count

def find_missing_files_parallel(groups, csv_dirs, max_workers=16):
    """
    并行版本 - 如果文件数量特别大时使用
    """
    # 将groups分批处理
    group_items = list(groups.items())
    batch_size = max(len(group_items) // max_workers, 10)  # 至少每批10个
    
    # 分割成批次
    batches = []
    for i in range(0, len(group_items), batch_size):
        batch = dict(group_items[i:i + batch_size])
        batches.append(batch)
    
    def process_batch(batch_groups):
        return find_missing_files_batch(batch_groups, csv_dirs)
    
    # 使用进程池并行处理
    all_missing_files = []
    total_found = 0
    total_missing = 0
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_batch, batch) for batch in batches]
        
        for future in as_completed(futures):
            missing_files, found, missing = future.result()
            all_missing_files.extend(missing_files)
            total_found += found
            total_missing += missing
    
    return all_missing_files, total_found, total_missing

if __name__ == "__main__":
    # 定义CSV目录
    CSV_DIRS = [
        "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth",
        "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0130/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/system1/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/system2/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0131/tmp",
        "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/tmp/tmp_collect",
    ]
    
    # 读取ground truth
    with open('../WeightedAPPR/0129-analyses/withAux_ground_truth.json', 'r', encoding='utf-8') as f:
        ground_truth = json.load(f)
    
    groups = ground_truth.get('groups', {})
    total_groups = len(groups)
    
    print(f"开始统计缺失文件，共 {total_groups} 个团伙...")
    
    # 统计缺失文件（推荐使用单线程版本，通常已经足够快）
    missing_files_all, found_count, missing_count = find_missing_files_batch(groups, CSV_DIRS)
    
    print(f"🔍 统计完成:")
    print(f"   找到文件: {found_count}")
    print(f"   缺失文件: {missing_count}")
    print(f"   总共处理: {found_count + missing_count} 个文件请求")
    
    # 记录未找到的文件到txt
    if missing_files_all:
        with open('./Component_missing_files.txt', 'w', encoding='utf-8') as f:
            for group_name, missing_file in missing_files_all:
                f.write(f"{group_name}: {missing_file}\n")
        print(f"📝 已将 {len(missing_files_all)} 个未找到的文件记录到 ./Component_missing_files.txt")
        
        # 按团伙统计缺失情况
        missing_by_group = defaultdict(int)
        for group_name, missing_file in missing_files_all:
            missing_by_group[group_name] += 1
        
        print("\n📋 按团伙缺失文件统计 (前10个):")
        for group_name, count in sorted(missing_by_group.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"   {group_name}: {count} 个文件缺失")
    else:
        print("✅ 所有文件都找到了，无需记录缺失文件")
    
    print("🎉 缺失文件统计完成！")