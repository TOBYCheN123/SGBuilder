import json
import os
from pathlib import Path
import pandas as pd
import multiprocessing as mp
import time
import psutil
from collections import defaultdict
import logging
import pickle

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def save_file_index(file_index, index_file_path):
    """保存文件索引到文件"""
    print(f"[INDEX] 保存索引到 {index_file_path}...")
    start_time = time.time()
    
    with open(index_file_path, 'wb') as f:
        pickle.dump(file_index, f)
    
    save_time = time.time() - start_time
    print(f"[INDEX] 索引保存完成，耗时 {save_time:.2f}s，文件大小: {os.path.getsize(index_file_path) / 1024 / 1024:.2f} MB")

# def load_file_index(index_file_path):
#     """从文件加载索引"""
#     print(f"[INDEX] 从 {index_file_path} 加载索引...")
#     start_time = time.time()
    
#     with open(index_file_path, 'rb') as f:
#         file_index = pickle.load(f)
    
#     load_time = time.time() - start_time
#     print(f"[INDEX] 索引加载完成，耗时 {load_time:.2f}s，包含 {len(file_index)} 个文件")
    
#     return file_index

def build_file_index(directories, index_file_path=None, force_rebuild=False):
    """构建文件路径索引，支持保存和加载"""
    
    # # 检查是否需要重新构建索引
    # if index_file_path and os.path.exists(index_file_path) and not force_rebuild:
    #     # 检查索引文件是否比目录中的最新修改时间还新
    #     index_mtime = os.path.getmtime(index_file_path)
        
    #     latest_dir_mtime = 0
    #     for directory in directories:
    #         dir_path = Path(directory)
    #         if dir_path.exists():
    #             # 检查目录本身的修改时间
    #             if os.path.getmtime(directory) > latest_dir_mtime:
    #                 latest_dir_mtime = os.path.getmtime(directory)
                
    #             # 检查目录下最新的文件修改时间
    #             for csv_file in dir_path.glob('*.csv'):
    #                 file_mtime = os.path.getmtime(csv_file)
    #                 if file_mtime > latest_dir_mtime:
    #                     latest_dir_mtime = file_mtime
        
    #     if index_mtime > latest_dir_mtime:
    #         print(f"[INDEX] 索引文件较新，直接加载...")
    #         return load_file_index(index_file_path)
    #     else:
    #         print(f"[INDEX] 目录有更新，重新构建索引...")
    
    print(f"[INDEX] 开始构建文件索引...")
    start_time = time.time()
    
    file_index = {}
    total_files = 0
    
    for i, directory in enumerate(directories):
        dir_path = Path(directory)
        if not dir_path.exists():
            print(f"[INDEX] 目录不存在: {directory}")
            continue
        
        csv_files = list(dir_path.glob('*.csv'))
        print(f"[INDEX] {i+1}/{len(directories)} 扫描 {directory}: {len(csv_files)} 个CSV文件")
        
        for csv_path in csv_files:
            stem = csv_path.stem
            if stem in file_index:
                print(f"[WARN] 重复文件名: {stem} 存在于 {file_index[stem]} 和 {csv_path}")
            file_index[stem] = str(csv_path)
            total_files += 1
    
    build_time = time.time() - start_time
    print(f"[INDEX] 索引构建完成: {len(file_index)} 个唯一文件, {total_files} 个总文件, 耗时 {build_time:.2f}s")
    
    # 保存索引
    if index_file_path:
        save_file_index(file_index, index_file_path)
    
    return file_index

def merge_csv_files_pandas_indexed(file_index, requirement_list, output_file):
    """使用预建索引合并CSV文件"""
    print(f"[MERGE] 开始处理输出文件: {output_file}")
    print(f"[MERGE] 需求列表长度: {len(requirement_list)}")
    
    # 使用索引快速查找匹配文件
    matching_files = []
    missing_files = []
    
    for req in requirement_list:
        if req in file_index:
            matching_files.append(file_index[req])
        else:
            missing_files.append(req)
    
    print(f"[MERGE] 找到 {len(matching_files)} 个匹配文件, {len(missing_files)} 个缺失文件")
    
    if not matching_files:
        print(f"[MERGE] 未找到任何匹配文件")
        return False, missing_files
    
    try:
        # 批量读取所有CSV文件
        dfs = []
        total_rows_read = 0
        print(f"[MERGE] 开始读取 {len(matching_files)} 个CSV文件...")
        
        for i, file_path in enumerate(matching_files):
            try:
                start_read = time.time()
                df = pd.read_csv(file_path, engine='pyarrow')
                read_time = time.time() - start_read
                
                rows = len(df)
                cols = len(df.columns)
                total_rows_read += rows
                
                print(f"[MERGE] {i+1}/{len(matching_files)} 读取 {Path(file_path).name}: {rows} 行 x {cols} 列, 耗时 {read_time:.2f}s")
                
                dfs.append(df)
            except Exception as e:
                print(f"[ERROR] 读取文件失败 {file_path}: {e}")
                continue
        
        if not dfs:
            print("[MERGE] 没有任何成功的文件读取")
            return False, missing_files
        
        print(f"[MERGE] 总共读取了 {len(dfs)} 个DataFrame，总计 {total_rows_read} 行数据")
        
        # 合并所有DataFrame
        print("[MERGE] 开始合并所有DataFrame...")
        start_merge = time.time()
        combined_df = pd.concat(dfs, ignore_index=True)
        merge_time = time.time() - start_merge
        
        original_rows = len(combined_df)
        print(f"[MERGE] 合并后数据: {original_rows} 行 x {len(combined_df.columns)} 列, 耗时 {merge_time:.2f}s")
        
        # 去重（这一步可能很耗时，但pandas优化得很好）
        print("[MERGE] 开始去重操作...")
        start_dedup = time.time()
        unique_df = combined_df.drop_duplicates()
        dedup_time = time.time() - start_dedup
        
        final_rows = len(unique_df)
        removed_rows = original_rows - final_rows
        print(f"[MERGE] 去重完成: 保留 {final_rows} 行, 删除 {removed_rows} 行重复数据, 耗时 {dedup_time:.2f}s")
        
        # 写入结果
        print(f"[MERGE] 开始写入结果到 {output_file}...")
        start_write = time.time()
        unique_df.to_csv(output_file, index=False)
        write_time = time.time() - start_write
        print(f"[MERGE] 写入完成, 耗时 {write_time:.2f}s")
        
        return True, missing_files
        
    except Exception as e:
        print(f"[ERROR] 合并失败 {output_file}: {e}")
        import traceback
        traceback.print_exc()
        return False, missing_files

def process_single_group_indexed(group_name, addresses, output_file, file_index):
    """处理单个团伙的子图构建 - 使用索引"""
    print(f"[GROUP] 开始处理团伙: {group_name}, 包含 {len(addresses)} 个地址")
    start_time = time.time()
    
    success, missing_files = merge_csv_files_pandas_indexed(file_index, addresses, output_file)
    
    end_time = time.time()
    print(f"[GROUP] 团伙 {group_name} 处理完成, 耗时 {end_time - start_time:.2f}s, 成功: {success}")
    
    return success, missing_files

def worker_manager_indexed(task_queue, file_index, result_queue, counter, total, manager_id):
    """工作进程管理器 - 使用文件索引"""
    print(f"[MANAGER-{manager_id}] 管理器启动，使用预建文件索引")
    
    task_count = 0
    while True:
        try:
            task = task_queue.get(timeout=1)  # 1秒超时
            if task is None:  # 结束信号
                print(f"[MANAGER-{manager_id}] 收到结束信号，退出")
                break
            
            group_name, addresses = task
            output_file = os.path.join(output_dir, f"{group_name}.csv")
            
            print(f"[MANAGER-{manager_id}] 处理任务 {group_name}, 地址数: {len(addresses)}")
            
            try:
                success, missing_files = process_single_group_indexed(group_name, addresses, output_file, file_index)
                result_queue.put(('success', group_name, success, missing_files, manager_id))
            except Exception as e:
                print(f"[MANAGER-{manager_id}] ❌ Error processing group {group_name}: {str(e)}")
                import traceback
                traceback.print_exc()
                result_queue.put(('error', group_name, False, [], manager_id))
            
            task_count += 1
            # 原子性增加计数器
            with counter.get_lock():
                counter.value += 1
                if counter.value % 10 == 0:  # 每10个打印一次进度
                    elapsed_time = time.time() - start_time
                    rate = counter.value / elapsed_time if elapsed_time > 0 else 0
                    remaining = total - counter.value
                    eta = remaining / rate if rate > 0 else 0
                    
                    # 系统资源监控
                    system_mem = psutil.virtual_memory().percent
                    system_cpu = psutil.cpu_percent()
                    
                    print(f"✅ Processed {counter.value} / {total} groups | "
                          f"Rate: {rate:.1f} groups/s | ETA: {eta/60:.1f} min | "
                          f"SysMem: {system_mem:.1f}% | SysCPU: {system_cpu}%")
            
        except:
            continue  # 超时继续循环
    
    print(f"[MANAGER-{manager_id}] 处理了 {task_count} 个任务，退出")

# ========================
# 🚀 主流程：使用可保存索引的版本
# ========================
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
        "/path/to/sgbuilder-data/SGBuilderExp/true_gang/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/WeightedAPPR/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/WeightedAPPR/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/WeightedAPPR/tmp/",
        "/path/to/sgbuilder-data/SGBuilderExp/expander-0130/tmp",
        "/path/to/sgbuilder-data/SGBuilderExp/WeightedAPPR/tmp/",
        "/path/to/sgbuilder-data/system1/SGBuilderExp/WeightedAPPR/tmp/",
    ]
    
    output_dir = "./FrameworkAdjusted/components_csv_withAux_0308"
    # output_dir = "./FrameworkAdjusted/components_csv_withAux"
    # output_dir = "./FrameworkAdjusted_strict/components_csv_withAux"
    # output_dir = "./original_directCC/components_csv_withAux"
    os.makedirs(output_dir, exist_ok=True)
    
    # 索引文件路径
    INDEX_FILE_PATH = "./file_index.pkl"
    
    # 读取ground truth
    with open('../WeightedAPPR/0129-analyses/withAux_ground_truth_nonStrict_0308.json', 'r', encoding='utf-8') as f:
    # with open('../WeightedAPPR/0129-analyses/withAux_ground_truth_nonStrict.json', 'r', encoding='utf-8') as f:
    # with open('../WeightedAPPR/0129-analyses/withAux_ground_truth_strict.json', 'r', encoding='utf-8') as f:
    # with open('../WeightedAPPR/0129-analyses/withAux_ground_truth_directCC.json', 'r', encoding='utf-8') as f:
        ground_truth = json.load(f)
    
    # 获取所有团伙信息
    groups = ground_truth.get('groups', {})
    total_groups = len(groups)
    
    print("="*80)
    print(f"📊 开始处理 {total_groups} 个团伙...")
    print(f"📁 CSV目录数量: {len(CSV_DIRS)}")
    print(f"📂 输出目录: {output_dir}")
    print(f"📋 总地址数量: {sum(len(addrs) for addrs in groups.values())}")
    print(f"📈 平均每个团伙包含: {sum(len(addrs) for addrs in groups.values()) / len(groups):.1f} 个地址")
    print(f"💾 索引文件: {INDEX_FILE_PATH}")
    print("="*80)
    
    # 预先构建或加载文件索引
    print("\n🔍 构建或加载文件索引...")
    start_index_time = time.time()
    
    # force_rebuild = True  # 设置为True强制重新构建索引
    force_rebuild = False  # 设置为False自动检测是否需要重建
    
    file_index = build_file_index(CSV_DIRS, INDEX_FILE_PATH, force_rebuild)
    index_build_time = time.time() - start_index_time
    print(f"✅ 索引构建/加载耗时: {index_build_time:.2f}s")
    
    # 显示索引大小信息
    index_size_mb = os.path.getsize(INDEX_FILE_PATH) / 1024 / 1024 if os.path.exists(INDEX_FILE_PATH) else 0
    print(f"💾 索引文件大小: {index_size_mb:.2f} MB")
    
    # 共享计数器和结果队列
    manager = mp.Manager()
    result_queue = manager.Queue()
    counter = mp.Value('i', 0)  # 整型共享计数器
    task_queue = manager.Queue()  # 任务队列

    # 进程配置
    MAX_PROCESSES = 32
    print(f"🚀 使用 {MAX_PROCESSES} 个进程")
    
    start_time = time.time()
    print(f"⏰ 开始时间: {time.strftime('%H:%M:%S')}")
    print(f"⚡ PID: {os.getpid()}")

    # 显示系统资源
    print(f"🖥️  CPU核心数: {mp.cpu_count()}")
    print(f"💾 可用内存: {psutil.virtual_memory().available / 1024 / 1024 / 1024:.1f} GB")
    print(f"📊 系统负载: {psutil.getloadavg()}")

    # 将任务放入队列
    print("\n📥 开始分配任务到队列...")
    group_items = list(groups.items())
    
    # 统计任务分布
    address_counts = [len(addresses) for _, addresses in group_items]
    print(f"📈 任务地址数量统计 - Min: {min(address_counts)}, Max: {max(address_counts)}, Avg: {sum(address_counts)/len(address_counts):.1f}")
    
    for i, (group_name, addresses) in enumerate(group_items):
        task_queue.put((group_name, addresses))
        if i % 1000 == 0:
            print(f"  已分配 {i} 个任务...")
    
    print(f"📦 总共分配了 {len(group_items)} 个任务到队列")
    
    # 添加结束信号
    for _ in range(MAX_PROCESSES):
        task_queue.put(None)

    # 启动工作进程
    processes = []
    print("\n🚀 启动工作进程...")
    
    for i in range(MAX_PROCESSES):
        p = mp.Process(
            target=worker_manager_indexed,
            args=(task_queue, file_index, result_queue, counter, total_groups, i)
        )
        p.start()
        processes.append(p)
        print(f"  启动进程 {i}: PID={p.pid}")
        
        if i % 8 == 0 and i > 0:
            print(f"  🔄 已启动 {i} 个进程...")

    print(f"\n✅ 所有 {len(processes)} 个进程已启动")

    # 等待所有进程完成
    print("\n⏳ 等待所有进程完成...")
    for i, p in enumerate(processes):
        print(f"等待进程 {i} (PID: {p.pid}) 完成...")
        p.join()
        print(f"进程 {i} 已完成")

    total_time = time.time() - start_time
    print(f"\n🎉 所有任务完成!")
    print(f"⏰ 总耗时: {total_time/60:.1f} 分钟 ({total_time:.1f} 秒)")
    print(f"📊 平均处理速度: {total_groups/total_time:.1f} 组/秒")
    print(f"📊 索引构建时间占比: {index_build_time/total_time*100:.1f}%")

    # 收集结果并分析
    print("\n📊 开始收集结果...")
    success_count = 0
    error_count = 0
    missing_files_all = []
    
    results = []
    collected_count = 0
    while not result_queue.empty():
        result = result_queue.get()
        results.append(result)
        collected_count += 1
        if collected_count % 1000 == 0:
            print(f"  已收集 {collected_count} 个结果...")
    
    print(f"✅ 共收集到 {len(results)} 个结果")
    
    print(f"\n📊 详细结果统计:")
    for i, result in enumerate(results):
        status, group_name, success, missing_files, worker_id = result
        if status == 'success':
            if success:
                success_count += 1
                if success_count % 5000 == 0:  # 每5000个成功打印一次
                    print(f"  ✓ 已成功处理 {success_count} 个团伙")
            else:
                error_count += 1
                print(f"  ✗ {group_name} 合并失败 (来自worker-{worker_id})")
            
            if missing_files:
                missing_files_all.extend([(group_name, f, worker_id) for f in missing_files])
        elif status == 'error':
            error_count += 1
            print(f"❌ 错误: {group_name} (来自worker-{worker_id})")
        
        if i % 10000 == 0 and i > 0:
            print(f"  已处理 {i} 个结果...")

    print(f"\n🎯 最终统计:")
    print(f"✅ 成功: {success_count}")
    print(f"❌ 失败: {error_count}")
    print(f"📊 成功率: {success_count/total_groups*100:.1f}%")
    print(f"📈 失败率: {error_count/total_groups*100:.1f}%")
    
    # 记录未找到的文件到txt
    if missing_files_all:
        print(f"\n📝 正在记录 {len(missing_files_all)} 个缺失文件...")
        with open('./Component_missing_files.txt', 'w', encoding='utf-8') as f:
            for group_name, missing_file, worker_id in missing_files_all:
                f.write(f"{group_name} (worker-{worker_id}): {missing_file}\n")
        print(f"✅ 已将缺失文件记录到 ./Component_missing_files.txt")
    else:
        print("\n✅ 所有文件都找到了，无需记录缺失文件")
    
    # 最终资源报告
    print(f"\n📊 最终系统状态:")
    print(f"   系统内存使用: {psutil.virtual_memory().percent:.1f}%")
    print(f"   系统CPU使用: {psutil.cpu_percent()}%")
    print(f"   可用磁盘空间: {psutil.disk_usage('.').free / 1024 / 1024 / 1024:.1f} GB")
    
    print(f"\n🎉 处理完成! 总耗时: {total_time/60:.1f} 分钟")
    print(f"📊 平均处理速度: {total_groups/total_time:.1f} 组/秒")
    print(f"📈 每组平均耗时: {total_time/total_groups:.2f} 秒")
    print(f"🔍 索引构建/加载: {index_build_time:.1f}s, 处理时间: {total_time-index_build_time:.1f}s")
    
    # 使用说明
    print(f"\n💡 使用说明:")
    print(f"   • 索引文件已保存到: {INDEX_FILE_PATH}")
    print(f"   • 下次运行时会自动加载索引（如果文件存在且目录未更新）")
    print(f"   • 如需强制重建索引，请设置 force_rebuild = True")