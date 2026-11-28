import os as _sgbuilder_os
import subprocess
import time
import os
import sys
from multiprocessing import Manager, Process
import queue

strategy = 'BFS'

# API密钥列表
# api_keys = [
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
#     "REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY,REPLACE_WITH_API_KEY",
# ]

api_keys = [item.strip() for item in _sgbuilder_os.getenv("ETHERSCAN_API_KEYS", "").split(',') if item.strip()]

# 读取txt并转为列表
# with open('sampled_addresses-0130.txt', 'r') as f:
#     all_seeds = f.read().splitlines()[400:600]
with open('0131supplement.txt', 'r') as f:
    all_seeds = f.read().splitlines()


def process_start(func, seed, api_key, result_queue, failed_list):
    """启动进程函数"""
    p = Process(target=func, args=(seed, api_key, result_queue, failed_list))
    p.start()
    return p

def get_unprocessed_seeds(seeds, out_dir):
    """过滤掉已经处理过的种子"""
    unprocessed_seeds = []
    
    for seed in seeds:
        dir_name = seed.replace(':', '_').replace('/', '_')
        seed_dir_path = os.path.join(out_dir, dir_name)
        
        if os.path.exists(seed_dir_path) and os.path.isdir(seed_dir_path):
            print(f"跳过已存在的种子: {seed} (目录: {seed_dir_path})")
        else:
            unprocessed_seeds.append(seed)
    
    print(f"总种子数: {len(seeds)}, 已处理: {len(seeds) - len(unprocessed_seeds)}, 待处理: {len(unprocessed_seeds)}")
    return unprocessed_seeds

def run_spider(seed, api_key, result_queue, failed_list):
    """运行单个爬虫"""
    cmd = [
        'scrapy', 'crawl', 'txs.blockscan',
        '-a', f'source={seed}',
        '-a', f'apikeys={api_key}',
        '-a', 'endpoint=https://api.etherscan.io/v2/api?chainid=1',
        '-a', f'strategy=BlockchainSpider.strategies.txs.{strategy}',
        '-a', 'http_proxy=http://127.0.0.1:10809',
        '-a', f'out=./{strategy}/',
        '-a', f'max_retry=5'
    ]
    
    log_dir = f"./{strategy}-logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = f"{log_dir}/{seed.replace(':', '_').replace('/', '_')}.log"
    
    try:
        print(f"开始爬取种子: {seed} (使用API密钥: {api_key[:8]}...)")
        
        with open(log_file, 'w', encoding='utf-8') as log_f:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            for line in process.stdout:
                line_stripped = line.strip()
                print(f"[{seed}] {line_stripped}", flush=True)
                log_f.write(line)
                log_f.flush()
            
            process.wait()
        
        if process.returncode == 0:
            print(f"✅ 成功完成: {seed}")
            result_queue.put(('success', seed, api_key))
        else:
            print(f"❌ 失败: {seed}，返回码: {process.returncode}")
            failed_list.append((seed, api_key))
            result_queue.put(('failed', seed, api_key))
            
    except subprocess.TimeoutExpired:
        print(f"⏰ 超时: {seed}")
        failed_list.append((seed, api_key))
        result_queue.put(('timeout', seed, api_key))
    except Exception as e:
        print(f"💥 异常: {seed}, {str(e)}")
        failed_list.append((seed, api_key))
        result_queue.put(('error', seed, api_key))

from collections import deque

if __name__ == "__main__":
    # 初始化共享资源
    result_queue = Manager().Queue()
    failed_list = Manager().list()
    
    # 输出目录
    out_dir = f"./{strategy}"
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    
    # 过滤未处理的种子
    unprocessed_seeds = get_unprocessed_seeds(all_seeds, out_dir)
    
    if not unprocessed_seeds:
        print("所有种子都已完成处理，无需继续爬取。")
        sys.exit()
    
    # 进程管理
    active_processes = []
    # 创建可用API索引队列，初始时所有API都可用
    available_api_indices = deque(range(len(api_keys)))
    
    # 记录每个进程使用的API索引
    process_to_api_map = {}
    
    # 初始启动的进程数
    initial_process_num = 16
    
    # 启动初始进程
    for i in range(min(initial_process_num, len(unprocessed_seeds))):
        time.sleep(2)
        seed = unprocessed_seeds.pop(0)
        
        # 获取可用的API索引
        api_index = available_api_indices.popleft()
        api_key = api_keys[api_index]
        
        proc = process_start(run_spider, seed, api_key, result_queue, failed_list)
        active_processes.append(proc)
        
        # 记录进程和API的对应关系
        process_to_api_map[id(proc)] = api_index
        
        print(f"启动进程处理种子: {seed}，使用API索引: {api_index}")
    
    # 处理剩余种子
    remaining_seeds = unprocessed_seeds.copy()
    
    # 监控进程状态并动态启动新进程
    while active_processes or remaining_seeds:
        # 检查已完成的进程
        completed_processes = []
        for proc in active_processes:
            if not proc.is_alive():
                completed_processes.append(proc)
        
        # 移除已完成的进程并回收其使用的API索引
        for proc in completed_processes:
            active_processes.remove(proc)
            
            # 回收该进程使用的API索引
            if id(proc) in process_to_api_map:
                recycled_api_index = process_to_api_map.pop(id(proc))
                available_api_indices.append(recycled_api_index)
                
                print(f"进程结束，回收API索引: {recycled_api_index}")
            
            # 如果还有剩余种子，启动新进程
            if remaining_seeds and available_api_indices:
                seed = remaining_seeds.pop(0)
                
                # 使用回收的API索引
                api_index = available_api_indices.popleft()
                api_key = api_keys[api_index]
                
                new_proc = process_start(run_spider, seed, api_key, result_queue, failed_list)
                active_processes.append(new_proc)
                
                # 记录新的进程和API对应关系
                process_to_api_map[id(new_proc)] = api_index
                
                print(f"启动新进程处理种子: {seed}，使用回收的API索引: {api_index}，当前活跃进程数: {len(active_processes)}")
        
        # 显示处理进度
        if not result_queue.empty():
            try:
                status, seed, api_key = result_queue.get_nowait()
                print(f"处理完成 - {status.upper()}: {seed}")
            except queue.Empty:
                pass
        
        # 避免过度占用CPU
        time.sleep(0.1)
    
    print("所有种子处理完成！")
    print(f"失败的种子数量: {len(failed_list)}")
    
    # 打印失败的种子
    if failed_list:
        print("失败的种子:")
        for seed, api_key in failed_list:
            print(f"  - {seed}")
