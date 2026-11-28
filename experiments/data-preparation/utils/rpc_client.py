import os as _sgbuilder_os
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
csv.field_size_limit(1 * 1024 * 1024 * 1024) # 1G

# 配置参数
output_dir = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/tmp"
default_base_path = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth"
ETHERSCAN_API_KEYS = [item.strip() for item in _sgbuilder_os.getenv("ETHERSCAN_API_KEYS", "").split(',') if item.strip()]  # 替换为您的Etherscan API密钥

proxies = dict.fromkeys(('http', 'https'), _sgbuilder_os.getenv("SG_BUILDER_PROXY", "")) if _sgbuilder_os.getenv("SG_BUILDER_PROXY", "") else {}

# 可用的端点列表
ENDPOINTS = [item.strip() for item in _sgbuilder_os.getenv("ETH_RPC_URLS", "").split(',') if item.strip()]

# 全局变量用于端点管理
current_endpoint_index = 0
endpoint_lock = threading.Lock()
error_count = 0
MAX_ERRORS_BEFORE_SWITCH = 20  # 连续20次429错误后切换端点
workers_num = 10

ADDR_BLACKLIST = [
    "0x0000000000000000000000000000000000000000",
]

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
        self._provider = HTTPProvider(self._endpoint, request_kwargs={"proxies": self._proxies})
    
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

DEFAULT_ETHERSCAN_API_KEY = ETHERSCAN_API_KEYS[0]
DEFAULT_ENDPOINT = ENDPOINTS[0]
DEFAULT_HTTPProvider = ThreadSafeHTTPProvider(proxies=proxies, endpoint=DEFAULT_ENDPOINT)

def get_erc20_transfers(address, start_block=0, end_block=27025780, ETHERSCAN_API_KEY=None):
    """
    使用Etherscan API获取指定地址的ERC20代币转账记录
    添加重试逻辑处理速率限制错误
    """
    url = f"https://api.etherscan.io/api?module=account&action=tokentx&address={address}&page=1&offset=10000&startblock={start_block}&endblock={end_block}&sort=asc&apikey={ETHERSCAN_API_KEY}"
    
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

def get_transaction_receipt(tx_hash, max_retries=3):
    """获取交易收据，包含重试逻辑 - 已经取消重试逻辑，好像会卡住"""
    global DEFAULT_HTTPProvider
    
    # for attempt in range(max_retries):
    try:
        # 使用RPC调用获取交易收据
        result = DEFAULT_HTTPProvider.make_request('eth_getTransactionReceipt', [tx_hash])
        if 'result' in result:
            return result['result']
        return None
    except Exception as e:
        print(f"获取交易 {tx_hash} 收据时出错: {str(e)}")
        return None
            # if attempt < max_retries - 1:
            #     time.sleep(1)  # 等待1秒后重试
            #     continue
    return None

def process_traces_to_graph(traces, token_transfers=None, get_create=True):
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
        
        # 新增：处理合约创建交易
        if trace_type == 'create' and get_create:
            # 获取交易收据
            receipt = get_transaction_receipt(tx_hash)
            if receipt and receipt.get('contractAddress'):
                target = receipt['contractAddress']
                print(f"发现合约创建交易 {tx_hash}, 合约地址: {target}")
        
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

def get_local_tx_list(address, base_path=default_base_path, get_create=True):
    """
    从本地CSV文件读取交易数据并解析为graph_data格式
    :param address: 要查询的地址(作为文件名)
    :return: 交易记录列表，每个元素是一个字典
    """
    # 构建文件路径
    file_path = os.path.join(base_path, f"{address}.csv")
    
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return []
    
    tx_list = []
    
    with open(file_path, mode='r', encoding='utf-8') as csvfile:
        # 读取CSV文件
        reader = csv.DictReader(csvfile)
        
        for row in reader:
            # 解析每行数据
            tx = {
                'source': row.get('source', ''),
                'target': row.get('target', ''),
                'amount': float(row.get('amount', 0)),
                'block': row.get('block', '0'),
                'tx_hash': row.get('tx_hash', ''),
                'type': row.get('type', 'native'),
                'callType': row.get('callType', ''),
                'gas': row.get('gas', '0x0'),
                'tx_input': row.get('tx_input', '0x'),
                'trace_type': row.get('trace_type', 'call'),
                'token_address': row.get('token_address', ''),
                'token_symbol': row.get('token_symbol', ''),
                'token_name': row.get('token_name', ''),
                'timestamp': row.get('timestamp', ''),
                'decimals': int(row.get('decimals', 18)) if row.get('decimals') else 18
            }

            # 新增：处理合约创建交易
            if tx['trace_type'] == 'create' and tx['target'] == '' and get_create:
                # 获取交易收据
                receipt = get_transaction_receipt(tx['tx_hash'])
                if receipt and receipt.get('contractAddress'):
                    tx['target'] = receipt['contractAddress']
                    print(f"发现合约创建交易 {tx['tx_hash']}, 已更新target为合约地址: {tx['target']}")

            # # 处理特殊字段
            # if tx['type'] == 'native':
            #     tx['token_address'] = ''
            #     tx['token_symbol'] = 'ETH'
            #     tx['token_name'] = 'Ether'
            
            # # 转换时间戳格式
            # if tx['timestamp']:
            #     try:
            #         tx['timestamp'] = datetime.strptime(tx['timestamp'], '%Y-%m-%d %H:%M:%S').strftime('%Y-%m-%d %H:%M:%S')
            #     except ValueError:
            #         tx['timestamp'] = ''
            
            tx_list.append(tx)
    
    print(f"从 {file_path} 读取到 {len(tx_list)} 条交易记录")
    return tx_list

def get_addr_tx_list(TARGET_ADDRESS, ETHERSCAN_API_KEY=DEFAULT_ETHERSCAN_API_KEY, client=DEFAULT_HTTPProvider, get_create=True):
    """处理单个地址的交易trace和代币转账"""
    try:
        output_csv = os.path.join(output_dir, f"{TARGET_ADDRESS}.csv")
        if os.path.exists(output_csv):
            return get_local_tx_list(TARGET_ADDRESS, output_dir)

        if TARGET_ADDRESS in ADDR_BLACKLIST:
            return []
        
        print(f"正在查询地址 {TARGET_ADDRESS} 的交易数据...")
        
        # 1. 获取普通交易trace
        result_in = client.make_request('trace_filter', [{
            "fromBlock": "0x0",
            "toBlock": "0x9999999999",
            "toAddress": [TARGET_ADDRESS]
        }])

        result_out = client.make_request('trace_filter', [{
            "fromBlock": "0x0",
            "toBlock": "0x9999999999",
            "fromAddress": [TARGET_ADDRESS]
        }])
        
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
            graph_data = process_traces_to_graph(traces, token_transfers, get_create)
            save_to_csv(graph_data, output_csv)
            return graph_data
        else:
            print(f"地址 {TARGET_ADDRESS} 未找到相关交易记录")
            save_to_csv([], output_csv)
            return []
            
    except Exception as e:
        print(f"处理地址 {TARGET_ADDRESS} 时发生错误: {str(e)[:100]}")
        return []