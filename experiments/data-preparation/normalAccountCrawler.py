import os as _sgbuilder_os
from web3 import Web3, HTTPProvider
import threading
import time
import random
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque

# ========== 配置 ==========
TARGET_COUNT = 100000
LOOKBACK_BLOCKS = 10000  # 建议 1000~3000，根据网络情况调整
MAX_WORKERS = 8
OUTPUT_FILE = "recent_active_addresses_100k_2.txt"

# 代理（和你原代码一致）
proxies = dict.fromkeys(('http', 'https'), _sgbuilder_os.getenv("SG_BUILDER_PROXY", "")) if _sgbuilder_os.getenv("SG_BUILDER_PROXY", "") else {}

# 端点列表（和你原代码一致）
ENDPOINTS = [item.strip() for item in _sgbuilder_os.getenv("ETH_RPC_URLS", "").split(',') if item.strip()]

# 黑名单（和你原代码一致）
ADDR_BLACKLIST = [
    "0xac08809df1048b82959d6251fbc9538920bed1fa",
    "0x0000000000000000000000000000000000000000",
    "0x72bcfa6932feacd91cb2ea44b0731ed8ae04d0d3",
    "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984",
    "0x04fa0d235c4abf4bcf4787af4cf444462d4b5330",
    "0x6b175474e89094c44da98b954eedeac495271d0f",
    "0x52de8d3febd3a06d3c627f59d56e6892b80dcf12",
    "0xdac17f958d2ee523a2206206994597c13d831ec7",
    "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984",
    "0x007174732705604bbbf77038332dc52fd5a5000c",
    "0x4904ba3148147d2f78b05a8446c01c48a7aba4bd",
    "0x892848074ddea461a15f337250da3ce55580ca85",
    "0xd497a414bb00803e846b53d07fcb742831b24906",
    "0xe785e82358879f061bc3dcac6f0444462d4b5330",
    "0x0000000000a39bb272e79075ade125fd351887ac",
    "0xf61f24c2d93bf2de187546b14425bf631f28d6dc",
    "0x134460d32fc66a6d84487c20dcd9fdcf92316017",
    "0x0000000000a39bb272e79075ade125fd351887ac",
    "0xb5c747561a185a146f83cfff25bdfd2455b31ff4",
    "0xb4d06d46a8285f4ec79fd294f78a881799d8ced9",
    "0x306b1ea3ecdf94ab739f1910bbda052ed4a9f949",
]

# ========== 全局状态 ==========
active_addresses = set()
active_lock = threading.Lock()
blacklist_set = set(addr.lower() for addr in ADDR_BLACKLIST)
processed_blocks = 0
total_blocks = 0
progress_lock = threading.Lock()

# ========== 工具函数 ==========
def get_web3_client(endpoint):
    """创建带代理的 Web3 客户端"""
    return Web3(HTTPProvider(endpoint, request_kwargs={"proxies": proxies, "timeout": 30}))

def process_block(block_num, endpoint):
    """处理单个区块，提取活跃地址"""
    global processed_blocks
    w3 = get_web3_client(endpoint)
    
    try:
        block = w3.eth.get_block(block_num, full_transactions=True)
        local_addrs = set()
        
        for tx in block.transactions:
            # 提取 from
            from_addr = tx['from'].lower()
            if from_addr and from_addr not in blacklist_set:
                local_addrs.add(from_addr)
            
            # 提取 to（可能为 None）
            to_addr = tx['to']
            if to_addr:
                to_addr = to_addr.lower()
                if to_addr not in blacklist_set:
                    local_addrs.add(to_addr)
        
        # 合并到全局集合
        with active_lock:
            active_addresses.update(local_addrs)
        
        with progress_lock:
            processed_blocks += 1
            if processed_blocks % 50 == 0:
                print(f"[进度] 已处理 {processed_blocks}/{total_blocks} 个区块，"
                      f"收集到 {len(active_addresses)} 个活跃地址")
        
        return len(local_addrs)
        
    except Exception as e:
        print(f"[错误] 处理区块 {block_num} 时失败: {e}")
        time.sleep(1)
        return 0

def main():
    global total_blocks
    
    print("=== 以太坊活跃地址爬取器 ===")
    print(f"目标数量: {TARGET_COUNT}")
    print(f"回溯区块数: {LOOKBACK_BLOCKS}")
    
    # 获取最新区块号
    print("正在连接节点获取最新区块...")
    w3_temp = get_web3_client(ENDPOINTS[0])
    if not w3_temp.is_connected():
        raise Exception("无法连接到以太坊节点，请检查网络和代理")
    
    # latest_block = w3_temp.eth.block_number
    latest_block = 23000000
    start_block = max(1, latest_block - LOOKBACK_BLOCKS)
    total_blocks = latest_block - start_block + 1
    
    print(f"最新区块: {latest_block}, 扫描范围: [{start_block}, {latest_block}]")
    
    # 生成区块任务队列（从新到旧，优先获取最新交易）
    block_numbers = list(range(latest_block, start_block - 1, -1))
    
    # 多线程处理
    print(f"启动 {MAX_WORKERS} 个线程开始扫描...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 为每个任务分配 endpoint（轮询）
        futures = {}
        for i, block_num in enumerate(block_numbers):
            endpoint = ENDPOINTS[i % len(ENDPOINTS)]
            future = executor.submit(process_block, block_num, endpoint)
            futures[future] = block_num
        
        # 监控进度并提前终止
        for future in as_completed(futures):
            block_num = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"区块 {block_num} 异常: {e}")
            
            # 检查是否达到目标
            with active_lock:
                if len(active_addresses) >= TARGET_COUNT:
                    print(f"✅ 已达到目标数量 {TARGET_COUNT}，正在终止其他任务...")
                    # executor.shutdown(wait=False, cancel_futures=True)
                    break
    
    # 保存结果
    final_list = list(active_addresses)
    with open(OUTPUT_FILE, 'w') as f:
        for addr in final_list:
            f.write(addr + '\n')
    
    print(f"\n🎉 完成！共收集 {len(final_list)} 个活跃地址")
    print(f"结果已保存至: {os.path.abspath(OUTPUT_FILE)}")

if __name__ == "__main__":
    main()