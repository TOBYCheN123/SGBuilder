#!/usr/bin/env python3
"""blockSpider baseline 适配版：读取 sampled_seeds_eh23.txt（23 个 EthereumHeist 团伙 seed）。
用法: python -u start_eh.py --strategy {APPR|TTRRedirect|BFS} --start-num 0 --end-num 23 --api-keys "key1,key2,..."
（基于 blockSpider-0203/start.py，仅改种子文件路径，其余逻辑一致）
"""
import subprocess
import time
import os
import sys
from multiprocessing import Manager, Process
import queue
import argparse
from collections import deque

def parse_args():
    parser = argparse.ArgumentParser(description='区块链数据爬取脚本（EthereumHeist 23 seed 版）')
    parser.add_argument('--strategy', type=str, required=True, help='爬取策略 APPR/TTRRedirect/BFS')
    parser.add_argument('--api-keys', type=str, required=True,
                       help='API密钥，多个密钥用逗号分隔')
    parser.add_argument('--start-num', type=int, required=True, help='起始序号')
    parser.add_argument('--end-num', type=int, required=True, help='结束序号')
    return parser.parse_args()

def process_start(func, seed, api_key, result_queue, failed_list):
    p = Process(target=func, args=(seed, api_key, result_queue, failed_list))
    p.start()
    return p

def get_unprocessed_seeds(seeds, out_dir):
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
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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

if __name__ == "__main__":
    args = parse_args()
    strategy = args.strategy
    api_keys = args.api_keys.split(",")
    START_NUM = args.start_num
    END_NUM = args.end_num

    # 读取 23 个 EthereumHeist seed
    with open('sampled_seeds_eh23.txt', 'r') as f:
        all_seeds = f.read().splitlines()[START_NUM:END_NUM]

    out_dir = f"./{strategy}"
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    result_queue = Manager().Queue()
    failed_list = Manager().list()

    unprocessed_seeds = get_unprocessed_seeds(all_seeds, out_dir)
    if not unprocessed_seeds:
        print("所有种子都已完成处理，无需继续爬取。")
        sys.exit()

    active_processes = []
    available_api_indices = deque(range(len(api_keys)))
    process_to_api_map = {}
    initial_process_num = 16

    for i in range(min(initial_process_num, len(unprocessed_seeds))):
        time.sleep(2)
        seed = unprocessed_seeds.pop(0)
        api_index = available_api_indices.popleft()
        api_key = api_keys[api_index]
        proc = process_start(run_spider, seed, api_key, result_queue, failed_list)
        active_processes.append(proc)
        process_to_api_map[id(proc)] = api_index
        print(f"启动进程处理种子: {seed}，使用API索引: {api_index}")

    remaining_seeds = unprocessed_seeds.copy()
    while active_processes or remaining_seeds:
        completed_processes = []
        for proc in active_processes:
            if not proc.is_alive():
                completed_processes.append(proc)
        for proc in completed_processes:
            active_processes.remove(proc)
            if id(proc) in process_to_api_map:
                recycled_api_index = process_to_api_map.pop(id(proc))
                available_api_indices.append(recycled_api_index)
                print(f"进程结束，回收API索引: {recycled_api_index}")
            if remaining_seeds and available_api_indices:
                seed = remaining_seeds.pop(0)
                api_index = available_api_indices.popleft()
                api_key = api_keys[api_index]
                new_proc = process_start(run_spider, seed, api_key, result_queue, failed_list)
                active_processes.append(new_proc)
                process_to_api_map[id(new_proc)] = api_index
                print(f"启动新进程处理种子: {seed}，使用回收的API索引: {api_index}，当前活跃进程数: {len(active_processes)}")
        if not result_queue.empty():
            try:
                status, seed, api_key = result_queue.get_nowait()
                print(f"处理完成 - {status.upper()}: {seed}")
            except queue.Empty:
                pass
        time.sleep(0.1)

    print("所有种子处理完成！")
    print(f"失败的种子数量: {len(failed_list)}")
    if failed_list:
        print("失败的种子:")
        for seed, api_key in failed_list:
            print(f"  - {seed}")
