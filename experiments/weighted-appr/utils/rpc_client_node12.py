import os as _sgbuilder_os
from web3 import HTTPProvider
import csv
import os
import requests
from datetime import datetime
import time
csv.field_size_limit(1 * 1024 * 1024 * 1024) # 1G

# 配置参数
output_dir = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/tmp"
default_base_path = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/eth"
local_tmp_dir = "./tmp"
ETHERSCAN_API_KEYS = [item.strip() for item in _sgbuilder_os.getenv("ETHERSCAN_API_KEYS", "").split(',') if item.strip()]  # 替换为您的Etherscan API密钥

# 可用的端点列表
ENDPOINTS = [item.strip() for item in _sgbuilder_os.getenv("ETH_RPC_URLS", "").split(',') if item.strip()]

ADDR_BLACKLIST = [
    "0x0000000000000000000000000000000000000000",
    "0x457ffc88b4550f36e6a5efc12d3d7418a336703b",
    "0xef1c6e67703c7bd7107eed8303fbe6ec2554bf6b",
    "0xfe08e5241f04b7446420097afd664bcb86fe8fa7",
    "0x21a31ee1afc51d94c2efccaa2092ad1028285549",
    "0x66a9893cc07d91d95644aedd05d03f95e1dba8af",
    "0x72bcfa6932feacd91cb2ea44b0731ed8ae04d0d3",
    "0x04fa0d235c4abf4bcf4787af4cf447de572ef828",
    "0x6b175474e89094c44da98b954eedeac495271d0f",
    "0x52de8d3febd3a06d3c627f59d56e6892b80dcf12",
    "0xdac17f958d2ee523a2206206994597c13d831ec7",
    "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984",
    "0x007174732705604bbbf77038332dc52fd5a5000c",
    "0x4904ba3148147d2f78b05a8446c01c48a7aba4bd", # named contract
    "0x892848074ddea461a15f337250da3ce55580ca85", # token contract
    "0xd497a414bb00803e846b53d07fcb742831b24906",
    "0xe785e82358879f061bc3dcac6f0444462d4b5330",
    "0x000000000000ad05ccc4f10045630fb830b95127", # blur.io
    "0xf61f24c2d93bf2de187546b14425bf631f28d6dc",
    "0x134460d32fc66a6d84487c20dcd9fdcf92316017",
    "0x0000000000a39bb272e79075ade125fd351887ac",
    "0xb5c747561a185a146f83cfff25bdfd2455b31ff4",
    "0xb4d06d46a8285f4ec79fd294f78a881799d8ced9",
    "0x306b1ea3ecdf94ab739f1910bbda052ed4a9f949",
    "0x5427fefa711eff984124bfbb1ab6fbf5e3da1820",
    "0xdfd5293d8e347dfe59e90efd55b2956a1343963d",
    "0x11111112542d85b3ef69ae05771c2dccff4faa26",
    "0x00000000006c3852cbef3e08e8df289169ede581",
    "0x4976a4a02f38326660d17bf34b431dc6e2eb2327",
    "0x722122df12d4e14e13ac3b6895a86e84145b6967", # tornado.cash
    "0x9696f59e4d72e237be84ffd425dcad154bf96976",
    "0x13f4ea83d0bd40e75c8222255bc855a974568dd4",
    "0xbf94f0ac752c739f623c463b5210a7fb2cbb420b",
    "0x267be1c1d684f78cb4f6a176c4911b741e4ffdc0",
    "0x4e5b2e1dc63f6b91cb6cd759936495434c7e972f",
    "0x28c6c06298d514db089934071355e5743bf21d60",
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d",
    "0xea674fdde714fd979de3edf0f56aa9716b898ec8",
    "0xf7858da8a6617f7c6d0ff2bcafdb6d2eedf64840",
    "0x1111111254eeb25477b68fb85ed929f73a960582"
]

DEFAULT_PROXIES = dict.fromkeys(('http', 'https'), _sgbuilder_os.getenv("SG_BUILDER_PROXY", "")) if _sgbuilder_os.getenv("SG_BUILDER_PROXY", "") else {}

class ThreadSafeHTTPProvider:
    def __init__(self, proxies=None, endpoint=None):
        self._proxies = proxies
        self._provider = None
        self._endpoint = endpoint
        self._init_provider()
    
    def _init_provider(self):
        self._provider = HTTPProvider(self._endpoint, request_kwargs={
            "proxies": self._proxies, 
            'timeout': 60, 
            'headers': {'Connection': 'close'}
            })
    
    def make_request(self, method, params):
        try:
            return self._provider.make_request(method, params)
        except Exception as e:
            # if "Could not decode" in str(e):
            #     print(f"遇到错误 {str(e)[:200]}")
            #     raise
            print(f"遇到错误 {str(e)[:200]}")
            # # 添加适当的延迟
            # time.sleep(1)
            # return self.make_request(method, params)  # 重试
            time.sleep(1)
            return [] # 如果报错了，sleep一小会，然后把这个请求直接抛弃
        
class TxListProvider:
    def __init__(self, api_key=None, endpoint=None, proxy=None):
        """
        初始化交易列表提供者
        
        Args:
            api_key: Etherscan API密钥
            endpoint: RPC端点
            proxy: 代理配置
        """
        self.api_key = api_key or ETHERSCAN_API_KEYS[0]
        self.endpoint = endpoint or ENDPOINTS[0]
        self.proxy = proxy or DEFAULT_PROXIES
        
        # 为这个实例创建独立的HTTPProvider
        self.http_provider = ThreadSafeHTTPProvider(
            proxies=self.proxy,
            endpoint=self.endpoint
        )
    
    def get_erc20_transfers(self, address, start_block=0, end_block=27025780):
        """
        使用Etherscan API获取指定地址的ERC20代币转账记录
        """
        url = f"https://api.etherscan.io/v2/api?chainid=1&module=account&action=tokentx&address={address}&page=1&offset=10000&startblock={start_block}&endblock={end_block}&sort=asc&apikey={self.api_key}"
        
        max_retries = 3  # 最大重试次数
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
        try:
            # 使用RPC调用获取交易收据
            result = self.http_provider.make_request('eth_getTransactionReceipt', [tx_hash])
            if 'result' in result:
                return result['result']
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

    def get_addr_tx_list(self, target_address, get_create=True, get_local=True):
        """
        获取指定地址的交易列表（主要方法）
        用法：provider.get_addr_tx_list(address)
        """
        try:
            output_csv = os.path.join(output_dir, f"{target_address}.csv")
            local_csv = os.path.join(local_tmp_dir, f"{target_address}.csv")

            # 此处控制是否查本地数据
            if get_local:
                # 先找tmp
                if os.path.exists(output_csv):
                    return self.get_local_tx_list(target_address, output_dir, get_create)
                
                # tmp找不到，找eth
                default_csv = os.path.join(default_base_path, f"{target_address}.csv")
                if os.path.exists(default_csv):
                    return self.get_local_tx_list(target_address, default_base_path, get_create)
                
                # 都找不到，找本地tmp
                if os.path.exists(local_csv):
                    return self.get_local_tx_list(target_address, local_tmp_dir, get_create)

            if target_address in ADDR_BLACKLIST:
                return []
            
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
                return graph_data
            else:
                print(f"地址 {target_address} 未找到相关交易记录")
                self.save_to_csv([], local_csv)
                return []
                
        except Exception as e:
            print(f"处理地址 {target_address} 时发生错误: {str(e)[:100]}")
            return []

# 为了向后兼容，保留旧的全局函数（使用默认配置）
DEFAULT_PROVIDER = TxListProvider()

def get_addr_tx_list(target_address, ETHERSCAN_API_KEY=None, client=None, get_create=True):
    """
    保持向后兼容的函数，使用默认提供者
    """
    return DEFAULT_PROVIDER.get_addr_tx_list(target_address, get_create)
