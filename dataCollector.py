from web3 import HTTPProvider
import csv
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import requests
from datetime import datetime
import random
import time

from config import ETHERSCAN_API_KEYS, ENDPOINTS, ADDR_BLACKLIST, DEFAULT_PROXIES

# 配置参数
output_dir = "./eth/"
# output_dir = "./normal_tx_record/recent/"

proxies = DEFAULT_PROXIES

# 全局变量用于端点管理
current_endpoint_index = 0
endpoint_lock = threading.Lock()
error_count = 0
MAX_ERRORS_BEFORE_SWITCH = 20  # 连续20次429错误后切换端点
processing_addresses = set()
processing_lock = threading.Lock()

class ThreadSafeHTTPProvider:
    def __init__(self, proxies=None, endpoint=None):
        self._lock = threading.Lock()
        self._proxies = proxies
        self._provider = None
        self._endpoint = endpoint
        self._init_provider()
    
    def _init_provider(self):
        # global current_endpoint_index
        # endpoint = ENDPOINTS[current_endpoint_index]
        self._provider = HTTPProvider(self._endpoint, request_kwargs={"proxies": self._proxies, "timeout": 30})
    
    def make_request(self, method, params):
        global current_endpoint_index, error_count
        
        with self._lock:
            try:
                return self._provider.make_request(method, params)
            except Exception as e:
                if "429 Client Error" in str(e):
                    error_count += 1
                    print(f"遇到429错误 (累计 {error_count}/{MAX_ERRORS_BEFORE_SWITCH})")
                    
                    if error_count >= MAX_ERRORS_BEFORE_SWITCH:
                        self._switch_endpoint()
                        error_count = 0  # 重置错误计数
                    
                    # 添加适当的延迟
                    time.sleep(1)
                    return self.make_request(method, params)  # 重试
                raise
    
    def _switch_endpoint(self):
        global current_endpoint_index
        with endpoint_lock:
            current_endpoint_index = (current_endpoint_index + 1) % len(ENDPOINTS)
            print(f"切换到新端点: {ENDPOINTS[current_endpoint_index]}")
            self._endpoint = ENDPOINTS[current_endpoint_index]
            self._init_provider()

class KeyBoundThread(threading.Thread):
    def __init__(self, target, args=(), kwargs=None, api_key=None):
        super().__init__(target=target, args=args, kwargs=kwargs)
        self.api_key = api_key

def get_erc20_transfers(address, start_block=0, end_block=27025780, ETHERSCAN_API_KEY=None):
    """
    使用Etherscan API获取指定地址的ERC20代币转账记录
    添加重试逻辑处理速率限制错误
    """
    url = f"https://api.etherscan.io/v2/api?chainid=1&module=account&action=tokentx&address={address}&page=1&offset=10000&startblock={start_block}&endblock={end_block}&sort=asc&apikey={ETHERSCAN_API_KEY}"
    
    max_retries = 3  # 最大重试次数
    retry_delay = 1  # 初始重试延迟(秒)
    
    for attempt in range(max_retries):
        try:
            response = requests.get(url, proxies=proxies)
            data = response.json()
            
            if data['status'] == '1':
                return data['result']
            elif data.get('message') == 'NOTOK' and 'Max calls per sec rate limit reached' in data.get('result', ''):
                # 如果是速率限制错误，等待后重试
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (attempt + 1)  # 指数退避
                    print(f"达到API速率限制，等待{wait_time}秒后重试 (尝试 {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"达到最大重试次数仍无法获取数据: {data}")
                    return []
            else:
                print(f"Etherscan API返回错误: {data}")
                return []
        except Exception as e:
            print(f"获取ERC20转账记录时出错: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                continue
            return []
    
    return []


def process_traces_to_graph(traces, token_transfers=None):
    """将原始trace数据和代币转账数据转换为图结构"""
    graph_data = []
    
    # 处理普通交易trace
    for trace in traces:
        action = trace.get('action', {})
        source = action.get('from', '')
        target = action.get('to', '')
        value_hex = action.get('value', '0x0')
        callType = action.get('callType', '')
        gas = action.get('gas', '')
        tx_input = action.get('input', '')
        block = trace.get('blockNumber', '0')
        trace_type = trace.get('type', '')
        tx_hash = trace.get('transactionHash', '')
        
        try:
            amount = int(value_hex, 16) / 1e18 if value_hex != '0x' else 0
            block = int(block)
        except Exception as e:
            print(f"{tx_hash} 处理异常: {str(e)}")        
        
        graph_data.append({
            "source": source,
            "target": target,
            "amount": amount,
            "block": block,
            "tx_hash": tx_hash,
            "type": "native",   # 标记为原生ETH交易
            "callType": callType,
            "gas": gas,
            "tx_input": tx_input,
            "trace_type": trace_type
        })
    
    # 处理代币转账数据
    if token_transfers:
        for transfer in token_transfers:
            try:
                # 解析代币转账数据
                source = transfer.get('from', '')
                target = transfer.get('to', '')
                value = float(transfer.get('value', 0))
                decimals = int(transfer.get('tokenDecimal', 18))
                
                # 调整金额精度
                adjusted_amount = value / (10 ** decimals)
                
                # 获取区块和时间信息
                block = int(transfer.get('blockNumber', 0))
                timestamp = transfer.get('timeStamp', '')
                if timestamp:
                    timestamp = datetime.fromtimestamp(int(timestamp)).strftime('%Y-%m-%d %H:%M:%S')
                
                graph_data.append({
                    "source": source,
                    "target": target,
                    "amount": adjusted_amount,
                    "block": block,
                    "tx_hash": transfer.get('hash', ''),
                    "type": "erc20",  # 标记为代币交易
                    "token_address": transfer.get('contractAddress', ''),
                    "token_symbol": transfer.get('tokenSymbol', 'UNKNOWN'),
                    "token_name": transfer.get('tokenName', ''),
                    "timestamp": timestamp,
                    "decimals": decimals
                })
            except Exception as e:
                print(f"处理代币转账时出错: {str(e)}")
                continue
    
    return graph_data

def save_to_csv(data, output_csv):
    """保存图数据到CSV"""
    # 动态确定字段名
    fieldnames = ["source", "target", "amount", "block", "tx_hash", "type", "callType", "gas", "tx_input", "trace_type"]
    
    # 检查是否有代币交易数据
    if any(item.get('token_address') for item in data):
        fieldnames.extend(["token_address", "token_symbol", "token_name", "timestamp", "decimals"])
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
    print(f"已保存 {len(data)} 条交易记录到 {output_csv}")

def load_data_from_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def process_address(TARGET_ADDRESS, ETHERSCAN_API_KEY=None, client=None):
    """处理单个地址的交易trace和代币转账"""
    try:
        TARGET_ADDRESS = TARGET_ADDRESS.lower()

        # 添加到处理列表
        with processing_lock:
            processing_addresses.add(TARGET_ADDRESS)
            print(f"[处理中] 当前正在处理的地址: {processing_addresses}")

        output_csv = os.path.join(output_dir, f"{TARGET_ADDRESS}.csv")
        if os.path.exists(output_csv):
            with processing_lock:
                processing_addresses.discard(TARGET_ADDRESS)
            return

        if TARGET_ADDRESS in ADDR_BLACKLIST:
            with processing_lock:
                processing_addresses.discard(TARGET_ADDRESS)
            return
        
        print(f"正在查询地址 {TARGET_ADDRESS} 的交易数据...")
        
        time.sleep(1)

        # 1. 获取普通交易trace
        result_in = client.make_request('trace_filter', [{
            "fromBlock": "0x0",
            "toBlock": "0x9999999999",
            "toAddress": [TARGET_ADDRESS]
        }])

        time.sleep(1)

        result_out = client.make_request('trace_filter', [{
            "fromBlock": "0x0",
            "toBlock": "0x9999999999",
            "fromAddress": [TARGET_ADDRESS]
        }])
        
        time.sleep(1)

        # 2. 获取ERC20代币转账记录
        token_transfers = get_erc20_transfers(TARGET_ADDRESS, ETHERSCAN_API_KEY=ETHERSCAN_API_KEY)
        print(f"地址 {TARGET_ADDRESS} 获取到 {len(token_transfers)} 条ERC20代币转账记录")
        
        # 检查是否成功获取数据
        traces = []
        if 'result' in result_in and 'result' in result_out:
            traces = result_in['result'] + result_out['result']
            print(f"地址 {TARGET_ADDRESS} 获取到 {len(traces)} 条普通交易记录")
        else:
            print(f"地址 {TARGET_ADDRESS} API返回错误")
        
        # 处理并合并所有数据
        if traces or token_transfers:
            graph_data = process_traces_to_graph(traces, token_transfers)
            save_to_csv(graph_data, output_csv)
        else:
            print(f"地址 {TARGET_ADDRESS} 未找到相关交易记录")
            save_to_csv([], output_csv) # 空的也要保存下来备查
            
    except Exception as e:
        print(f"[异常] 地址 {TARGET_ADDRESS} 处理异常: {str(e)}")
    finally:
        # 移出处理列表
        with processing_lock:
            processing_addresses.discard(TARGET_ADDRESS)
            print(f"[处理结束] 当前正在处理的地址: {processing_addresses}")

def main():
    if not ETHERSCAN_API_KEYS or not ENDPOINTS:
        raise ValueError("Set ETHERSCAN_API_KEYS and ETH_RPC_URLS before collecting transactions.")
    os.makedirs(output_dir, exist_ok=True)
    # all_addresses = list(load_data_from_file("./normal_address_received_money_0914.json").keys())
    # all_addresses = list(load_data_from_file("./normal_address_sent_money_excludeTop00.json").keys())
    with open("./misc/sample_addr.txt", "r") as f:
        all_addresses = [line.strip() for line in f if line.strip()]
    print(f"总共需要处理 {len(all_addresses)} 个地址")

    workers_num = 10

    # 定义API Key分配策略
    key_assignment = [ETHERSCAN_API_KEYS[i % len(ETHERSCAN_API_KEYS)] for i in range(workers_num)]

    # client也做10个，这样就能实现多线程请求
    client_assignment = [ThreadSafeHTTPProvider(proxies=proxies, endpoint=ENDPOINTS[i % len(ENDPOINTS)]) for i in range(workers_num)]
    
    with ThreadPoolExecutor(max_workers=workers_num) as executor:
        # 为每个地址分配固定的API Key（轮询方式）
        futures = {}
        for i, addr in enumerate(all_addresses):
            assigned_key = key_assignment[i % workers_num]  # 按线程数循环分配
            assigned_client = client_assignment[i % workers_num]
            future = executor.submit(process_address, addr, assigned_key, assigned_client)
            futures[future] = addr
        
        # 等待结果（保持不变）
        for future in as_completed(futures):
            addr = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"地址 {addr} 处理异常: {str(e)}")
    
    # # 单线程测试
    # assigned_key = random.choice(key_assignment)
    # assigned_client = random.choice(client_assignment)
    # for addr in all_addresses:
    #     process_address(addr, assigned_key, assigned_client)

if __name__ == "__main__":
    main()
