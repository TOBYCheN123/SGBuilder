import os
import csv
from pathlib import Path
import multiprocessing as mp
import time
import argparse

def calculate_lifetime(start_idx, end_idx):
    # 定义路径
    graph_data_dir = "/path/to/sgbuilder-data/SGBuilderExp/PGDetector-main/graph_data/"
    output_file = f"./sample1000_life_{start_idx}_{end_idx}.csv"
    
    # 创建输出目录
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    
    # 遍历graph_data目录下的APPR_alpha0.15_epsilon0.0001子目录
    appr_dir = os.path.join(graph_data_dir, "APPR_alpha0.15_epsilon0.0001")
    
    if not os.path.exists(appr_dir):
        print(f"Directory {appr_dir} does not exist")
        return
    
    # 收集所有需要处理的CSV文件
    csv_files = []
    for subdir in os.listdir(appr_dir):
        subdir_path = os.path.join(appr_dir, subdir)
        
        if os.path.isdir(subdir_path):
            # 获取该目录下的CSV文件（不包括importance目录）
            for item in os.listdir(subdir_path):
                item_path = os.path.join(subdir_path, item)
                
                # 如果是CSV文件且不是importance目录
                if (os.path.isfile(item_path) and 
                    item.endswith('.csv') and 
                    item != 'importance'):
                    csv_files.append(item_path)
    
    print(f"Found {len(csv_files)} CSV files in total")
    
    # 根据参数选择要处理的文件范围
    csv_files = csv_files[start_idx:end_idx]
    print(f"Processing files from index {start_idx} to {end_idx-1} (total {len(csv_files)} files)")
    
    if not csv_files:
        print("No files to process in the specified range")
        return
    
    # 使用多进程处理
    MAX_PROCESSES = 16  # 调整为较小的值，因为单进程内存使用量会增加
    manager = mp.Manager()
    result_queue = manager.Queue()
    counter = mp.Value('i', 0)
    
    print(f"🚀 Starting multiprocessing with {MAX_PROCESSES} workers...")
    
    processes = []
    total_files = len(csv_files)
    
    # 启动进程处理CSV文件
    for i, csv_file in enumerate(csv_files):
        # 等待直到进程数小于最大限制
        while len(processes) >= MAX_PROCESSES:
            for p in processes[:]:
                if not p.is_alive():
                    p.join()
                    processes.remove(p)
            time.sleep(0.01)  # 短暂休眠，避免CPU占用过高
        
        # 启动新进程
        p = mp.Process(
            target=worker_process_file,
            args=(csv_file, result_queue, counter, total_files)
        )
        p.start()
        processes.append(p)
        
        # 每启动一定数量的进程打印一次信息
        if i % 4 == 0:  # 减少打印频率
            print(f"▶️  Launched {i} processes...")
    
    # 等待所有进程结束
    for p in processes:
        p.join()
    
    print("✅ All processes completed. Collecting results...")
    
    # 收集所有结果
    all_lifetime_data = {}
    processed_count = 0
    while not result_queue.empty():
        file_result = result_queue.get()
        if file_result is not None:
            # 合并单个文件的结果到总体结果中
            for addr, (min_time, max_time) in file_result.items():
                if addr in all_lifetime_data:
                    # 更新已存在的地址的时间范围
                    existing_min, existing_max = all_lifetime_data[addr]
                    all_lifetime_data[addr] = (
                        min(existing_min, min_time),
                        max(existing_max, max_time)
                    )
                else:
                    # 新增地址
                    all_lifetime_data[addr] = (min_time, max_time)
        processed_count += 1
    
    print(f"Collected results from {processed_count} files")
    
    # 计算lifetime并准备输出数据
    result_rows = []
    for addr, (min_time, max_time) in all_lifetime_data.items():
        life = max_time - min_time
        row = {
            'address': addr,
            'timestamp_max': max_time,
            'timestamp_min': min_time,
            'life': int(life),
            'label': ''
        }
        result_rows.append(row)
    
    # 按照address排序
    result_rows.sort(key=lambda x: x['address'])
    
    # 保存到CSV文件
    if result_rows:
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['address', 'timestamp_max', 'timestamp_min', 'life', 'label']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for row in result_rows:
                writer.writerow(row)
        
        print(f"\nSaved lifetime data to {output_file}")
        print(f"Total addresses processed: {len(result_rows)}")
    else:
        print("\nNo data found to save")

def worker_process_file(csv_file, result_queue, counter, total_files):
    """Worker函数，处理单个CSV文件，逐行扫描"""
    try:
        # 内存中维护addr->(earliest_timestamp, latest_timestamp)的映射
        addr_times = {}
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            # 获取必要的列名
            required_cols = {'from', 'to', 'timestamp'}
            available_cols = set(reader.fieldnames)
            
            if 'timestamp' not in available_cols:
                print(f"Warning: No timestamp column in {csv_file}")
                # 更新共享计数器
                with counter.get_lock():
                    counter.value += 1
                    if counter.value % 20 == 0:
                        print(f"✅ Processed {counter.value} / {total_files} files")
                return None
            
            # 逐行处理
            for row in reader:
                try:
                    timestamp_str = row.get('timestamp', '').strip()
                    if not timestamp_str:
                        continue
                    
                    try:
                        timestamp = float(timestamp_str)
                    except ValueError:
                        continue  # 跳过无效的时间戳
                    
                    # 处理from和to地址
                    for addr_col in ['from', 'to']:
                        if addr_col in available_cols:
                            addr = row.get(addr_col, '').strip()
                            if addr:
                                addr_lower = addr.lower()
                                
                                if addr_lower in addr_times:
                                    # 更新时间范围
                                    current_min, current_max = addr_times[addr_lower]
                                    addr_times[addr_lower] = (
                                        min(current_min, timestamp),
                                        max(current_max, timestamp)
                                    )
                                else:
                                    # 新增地址
                                    addr_times[addr_lower] = (timestamp, timestamp)
                
                except Exception as e:
                    # 跳过有问题的行
                    continue
        
        # 更新共享计数器
        with counter.get_lock():
            counter.value += 1
            if counter.value % 20 == 0:
                print(f"✅ Processed {counter.value} / {total_files} files")
        
        result_queue.put(addr_times)
        return addr_times
        
    except Exception as e:
        print(f"Error processing file {csv_file}: {str(e)}")
        # 即使出错也要更新计数器
        with counter.get_lock():
            counter.value += 1
            if counter.value % 20 == 0:
                print(f"✅ Processed {counter.value} / {total_files} files")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process CSV files with specified range')
    parser.add_argument('--start', type=int, default=0, help='Start index of CSV files (default: 0)')
    parser.add_argument('--end', type=int, default=1000, help='End index of CSV files (default: 1000)')
    
    args = parser.parse_args()
    
    # 验证参数
    if args.start < 0 or args.end <= args.start:
        print("Error: start must be >= 0 and end must be > start")
        exit(1)
    
    print(f"Processing CSV files from index {args.start} to {args.end-1}")
    calculate_lifetime(args.start, args.end)
