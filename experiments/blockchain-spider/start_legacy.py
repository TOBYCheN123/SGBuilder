import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import os
import sys

def run_spider(seed):
    """运行单个爬虫"""
    api_keys = os.environ['ETHERSCAN_API_KEYS']
    cmd = [
        'scrapy', 'crawl', 'txs.blockscan',
        '-a', f'source={seed}',
        '-a', f'apikeys={api_keys}',
        '-a', 'endpoint=https://api.etherscan.io/v2/api?chainid=1',
        '-a', 'strategy=BlockchainSpider.strategies.txs.APPR',
    ]
    
    proxy = os.getenv('SG_BUILDER_PROXY')
    if proxy:
        cmd.extend(['-a', f'http_proxy={proxy}'])

    # 创建日志目录
    log_dir = "./logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    log_file = f"{log_dir}/{seed.replace(':', '_').replace('/', '_')}.log"
    
    try:
        print(f"开始爬取种子: {seed}")
        
        with open(log_file, 'w', encoding='utf-8') as log_f:
            process = subprocess.Popen(
                cmd,
                env={**os.environ, 'SCRAPY_SETTINGS_MODULE': 'BlockchainSpider.settings_legacy'},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            # 同时输出到终端和文件
            for line in process.stdout:
                line_stripped = line.strip()
                print(f"[{seed}] {line_stripped}", flush=True)  # 终端输出
                log_f.write(line)  # 文件保存
                log_f.flush()
            
            process.wait()
        
        if process.returncode == 0:
            print(f"✅ 成功完成: {seed}，日志已保存至: {log_file}")
        else:
            print(f"❌ 失败: {seed}，返回码: {process.returncode}，日志: {log_file}")
            
    except subprocess.TimeoutExpired:
        print(f"⏰ 超时: {seed}")
    except Exception as e:
        print(f"💥 异常: {seed}, {str(e)}")

def batch_run_serial(seeds):
    """串行执行（安全但慢）"""
    for seed in seeds:
        run_spider(seed)
        time.sleep(2)  # 避免API限制

if __name__ == "__main__":
    with open('sampled_addresses-0123.txt', encoding='utf-8') as f:
        batch_run_serial(f.read().splitlines())
