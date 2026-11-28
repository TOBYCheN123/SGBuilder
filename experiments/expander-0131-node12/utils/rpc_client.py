import os as _sgbuilder_os
from web3 import HTTPProvider
import csv
import os
import requests
from datetime import datetime
import threading
import time
# from aiohttp import ClientTimeout
csv.field_size_limit(1 * 1024 * 1024 * 1024) # 1G

# 配置参数
output_dir = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/tmp"
default_base_path = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth"
local_tmp_dir = "./tmp"

ADDR_BLACKLIST = [
    "0x0000000000000000000000000000000000000000",
]

DEFAULT_PROXIES = dict.fromkeys(('http', 'https'), _sgbuilder_os.getenv("SG_BUILDER_PROXY", "")) if _sgbuilder_os.getenv("SG_BUILDER_PROXY", "") else {}

class TimeoutController:
    def __init__(self, total_timeout_seconds=600):  # 默认10分钟
        self.total_timeout = total_timeout_seconds
        self.start_time = time.time()
        self.lock = threading.Lock()
    
    def is_timeout(self):
        with self.lock:
            return (time.time() - self.start_time) > self.total_timeout
    
    def remaining_time(self):
        with self.lock:
            elapsed = time.time() - self.start_time
            return max(0, self.total_timeout - elapsed)
    
    def reset(self):
        with self.lock:
            self.start_time = time.time()

class ThreadSafeHTTPProvider:
    def __init__(self, proxies=None, endpoint=None, max_retries=5, timeout_controller=None):
        self._proxies = proxies
        self._provider = None
        self._endpoint = endpoint
        self._max_retries = max_retries
        self._timeout_controller = timeout_controller
        self._init_provider()
    
    def _init_provider(self):
        # timeout = ClientTimeout(total=20)  # 设置总超时时间为20秒
        self._provider = HTTPProvider(self._endpoint, request_kwargs={
                "proxies": self._proxies, 
                'timeout': 20, 
                # 'timeout': timeout, 
                'headers': {'Connection': 'close'},
                'stream': True
            })
    
    def make_request(self, method, params):
        for attempt in range(1, self._max_retries + 1):

            # 检查总体超时
            if self._timeout_controller and self._timeout_controller.is_timeout():
                print(f"总体超时：种子节点处理已超过{self._timeout_controller.total_timeout}秒，停止获取新数据")
                return []
            
            try:
                return self._provider.make_request(method, params)

            except Exception as e:
                print(
                    f"[RPC retry {attempt}/{self._max_retries}] "
                    f"{method} failed: {str(e)[:200]}"
                )

                # 重建 provider，避免“半死连接”
                self._init_provider()
                time.sleep(0.2 * attempt)

        # 所有 retry 都失败
        return []

class TxListProvider:
    def __init__(self, api_key=None, endpoint=None, proxy=None, max_cache_size=10, timeout_controller=None):
        """
        初始化交易列表提供者
        
        Args:
            api_key: Etherscan API密钥
            endpoint: RPC端点
            proxy: 代理配置
            max_cache_size: 最大缓存大小，默认1000个地址
        """
        from utils.config import ENDPOINTS, ETHERSCAN_API_KEYS

        if not api_key and not ETHERSCAN_API_KEYS:
            raise ValueError("Set ETHERSCAN_API_KEYS or pass api_key.")
        if not endpoint and not ENDPOINTS:
            raise ValueError("Set ETH_RPC_URLS or pass endpoint.")
        self.api_key = api_key or ETHERSCAN_API_KEYS[0]
        self.endpoint = endpoint or ENDPOINTS[0]
        self.proxy = proxy or DEFAULT_PROXIES
        self.max_cache_size = max_cache_size
        self.timeout_controller = timeout_controller  # 注入超时控制器
        
        # 为这个实例创建独立的HTTPProvider
        self.http_provider = ThreadSafeHTTPProvider(
            proxies=self.proxy,
            endpoint=self.endpoint,
            timeout_controller=self.timeout_controller
        )
        
        # 子图缓存：存储已获取的地址交易列表
        self.subgraph_cache = {}  # {address: tx_list}
        # LRU队列，用于管理缓存大小
        self._cache_access_order = []  # 记录访问顺序
    
    def _update_cache_access(self, address):
        """更新缓存访问顺序"""
        address_lower = address.lower()
        if address_lower in self._cache_access_order:
            self._cache_access_order.remove(address_lower)
        self._cache_access_order.append(address_lower)
        
        # 如果缓存超过最大大小，移除最久未使用的项目
        if len(self._cache_access_order) > self.max_cache_size:
            oldest_addr = self._cache_access_order.pop(0)
            if oldest_addr in self.subgraph_cache:
                del self.subgraph_cache[oldest_addr]
    
    def get_addr_tx_list(self, target_address, get_create=True, get_local=True):
        """
        获取指定地址的交易列表（主要方法）
        优先从缓存获取，缓存未命中则从RPC获取并缓存
        """
        address_lower = target_address.lower()

        # 检查总体超时
        if self.timeout_controller and self.timeout_controller.is_timeout():
            print(f"总体超时：种子节点处理已超过{self.timeout_controller.total_timeout}秒，停止获取新数据")
            return []
        
        # 首先检查缓存
        if address_lower in self.subgraph_cache:
            self._update_cache_access(target_address)
            print(f"从缓存获取地址 {target_address} 的交易数据")
            return self.subgraph_cache[address_lower]
        
        # 缓存未命中，执行实际查询
        try:
            output_csv = os.path.join(output_dir, f"{target_address}.csv")
            local_csv = os.path.join(local_tmp_dir, f"{target_address}.csv")

            # 此处控制是否查本地数据
            if get_local:
                # 先找tmp
                if os.path.exists(output_csv):
                    tx_list = self.get_local_tx_list(target_address, output_dir, get_create)
                    # 缓存结果
                    self.subgraph_cache[address_lower] = tx_list
                    self._update_cache_access(target_address)
                    return tx_list
                
                # tmp找不到，找eth
                default_csv = os.path.join(default_base_path, f"{target_address}.csv")
                if os.path.exists(default_csv):
                    tx_list = self.get_local_tx_list(target_address, default_base_path, get_create)
                    # 缓存结果
                    self.subgraph_cache[address_lower] = tx_list
                    self._update_cache_access(target_address)
                    return tx_list
                
                # 都找不到，找本地tmp
                if os.path.exists(local_csv):
                    tx_list = self.get_local_tx_list(target_address, local_tmp_dir, get_create)
                    # 缓存结果
                    self.subgraph_cache[address_lower] = tx_list
                    self._update_cache_access(target_address)
                    return tx_list

            if target_address in ADDR_BLACKLIST:
                empty_list = []
                # 缓存空结果
                self.subgraph_cache[address_lower] = empty_list
                self._update_cache_access(target_address)
                return empty_list
            
            print(f"正在查询地址 {target_address} 的交易数据...")
            
            # 1. 获取普通交易trace
            result_in = self.http_provider.make_request('trace_filter', [{
                "fromBlock": "0x0",
                "toBlock": "0x1c9c380",
                "toAddress": [target_address]
            }])

            result_out = self.http_provider.make_request('trace_filter', [{
                "fromBlock": "0x0",
                "toBlock": "0x1c9c380",
                "fromAddress": [target_address]
            }])

            # 2. 获取ERC20代币转账记录
            token_transfers = self.get_erc20_transfers(target_address)
            print(f"地址 {target_address} 获取到 {len(token_transfers)} 条ERC20代币转账记录")

            # 检查是否成功获取数据
            traces = []
            if 'result' in result_in and 'result' in result_out:
                traces = result_in['result'] + result_out['result']
                print(f"地址 {target_address} 获取到 {len(traces)} 条普通交易记录")
            else:
                print(f"地址 {target_address} API返回错误")
            
            # 处理并合并所有数据
            # 0127: 此处已修改成保存至本地有权限的位置。
            if traces or token_transfers:
                graph_data = self.process_traces_to_graph(traces, token_transfers, get_create)
                self.save_to_csv(graph_data, local_csv)
                
                # 缓存结果
                self.subgraph_cache[address_lower] = graph_data
                self._update_cache_access(target_address)
                return graph_data
            else:
                print(f"地址 {target_address} 未找到相关交易记录")
                empty_list = []
                self.save_to_csv([], local_csv)
                
                # 缓存空结果
                self.subgraph_cache[address_lower] = empty_list
                self._update_cache_access(target_address)
                return empty_list
                
        except Exception as e:
            print(f"处理地址 {target_address} 时发生错误: {str(e)[:100]}") 
            error_empty_list = []
            # 缓存错误结果（空列表）
            self.subgraph_cache[address_lower] = error_empty_list
            self._update_cache_access(target_address)
            return error_empty_list
    
    def clear_subgraph_cache(self):
        """清空子图缓存"""
        self.subgraph_cache.clear()
        self._cache_access_order.clear()
        print("子图缓存已清空")
    
    def get_cache_stats(self):
        """获取缓存统计信息"""
        return {
            'cache_size': len(self.subgraph_cache),
            'max_cache_size': self.max_cache_size,
            'cached_addresses': list(self.subgraph_cache.keys())[:10],  # 只显示前10个
            'access_order_length': len(self._cache_access_order)
        }
    
    def get_erc20_transfers(self, address, start_block=0, end_block=27025780):
        """
        使用Etherscan API获取指定地址的ERC20代币转账记录
        """
        url = f"https://api.etherscan.io/v2/api?chainid=1&module=account&action=tokentx&address={address}&page=1&offset=10000&startblock={start_block}&endblock={end_block}&sort=asc&apikey={self.api_key}"
        
        max_retries = 5  # 最大重试次数
        retry_delay = 1  # 初始重试延迟(秒)
        
        for attempt in range(max_retries):
            try:
                response = requests.get(url, proxies=self.proxy)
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
    
    def get_transaction_receipt(self, tx_hash, max_retries=3):
        """获取交易收据"""

        # 检查总体超时
        if self.timeout_controller and self.timeout_controller.is_timeout():
            print(f"总体超时：种子节点处理已超过{self.timeout_controller.total_timeout}秒，停止获取新数据")
            return []

        try:
            # 使用RPC调用获取交易收据
            result = self.http_provider.make_request('eth_getTransactionReceipt', [tx_hash])
            if 'result' in result:
                return result['result']
            print(f"获取交易 {tx_hash} 收据失败: {result}")
            return None
        except Exception as e:
            print(f"获取交易 {tx_hash} 收据时出错: {str(e)}")
            return None
    
    def process_traces_to_graph(self, traces, token_transfers=None, get_create=True):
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
                receipt = self.get_transaction_receipt(tx_hash)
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

    def save_to_csv(self, data, output_csv):
        """保存图数据到CSV"""
        # 动态确定字段名
        fieldnames = ["source", "target", "amount", "block", "tx_hash", "type", "callType", "gas", "tx_input", "trace_type"]
        
        # 检查是否有代币交易数据
        if any('token_address' in item for item in data):
            fieldnames.extend(["token_address", "token_symbol", "token_name", "timestamp", "decimals"])
        
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
        print(f"已保存 {len(data)} 条交易记录到 {output_csv}")

    def get_local_tx_list(self, address, base_path=default_base_path, get_create=True):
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

        create_changed = False
        
        print(f"正要读取 {file_path} ...")
        
        with open(file_path, mode='r', encoding='utf-8') as csvfile:
            # 读取CSV文件
            reader = csv.DictReader(csvfile)
            
            for row in reader:

                # 检查总体超时
                if self.timeout_controller and self.timeout_controller.is_timeout():
                    print(f"总体超时：种子节点处理已超过{self.timeout_controller.total_timeout}秒，停止获取新数据")
                    break
            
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
                    print(f"正要获取 {tx['tx_hash']} 的 Receipt 数据...")
                    receipt = self.get_transaction_receipt(tx['tx_hash'])
                    if receipt and receipt.get('contractAddress'):
                        create_changed = True
                        tx['target'] = receipt['contractAddress']
                        print(f"发现合约创建交易 {tx['tx_hash']}, 已更新target为合约地址: {tx['target']}")

                tx_list.append(tx)
        
        print(f"从 {file_path} 读取到 {len(tx_list)} 条交易记录")
        
        # 如果create的target有变化，存到tmp
        # 0127: 此处已改成保存到本地有权限的位置。
        if create_changed:
            output_csv = os.path.join(local_tmp_dir, f"{address}.csv")
            self.save_to_csv(tx_list, output_csv)

        return tx_list


# 为了向后兼容，保留旧的全局函数（使用默认配置）
DEFAULT_PROVIDER = TxListProvider()

def get_addr_tx_list(target_address, ETHERSCAN_API_KEY=None, client=None, get_create=True):
    """
    保持向后兼容的函数，使用默认提供者
    """
    return DEFAULT_PROVIDER.get_addr_tx_list(target_address, get_create)