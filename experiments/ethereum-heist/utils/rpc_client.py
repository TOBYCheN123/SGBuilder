import os as _sgbuilder_os
from web3 import HTTPProvider
import csv
import os
import requests
from datetime import datetime
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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

# Etherscan API 需要走代理（slave5 的 v2ray），RPC 保持直连
ETHERSCAN_PROXY = {
    "http": "http://127.0.0.1:10809",
    "https": "http://127.0.0.1:10809",
}

class _KeyPool:
    """多 Etherscan key 轮询池，分摊 per-key 限流（约 240 个 key）。"""
    def __init__(self, keys):
        self.keys = [k for k in keys if k]
        self._idx = 0
        self._lock = threading.Lock()
    def next(self):
        if not self.keys:
            return None
        with self._lock:
            k = self.keys[self._idx % len(self.keys)]
            self._idx += 1
            return k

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
                msg = str(e)
                print(
                    f"[RPC retry {attempt}/{self._max_retries}] "
                    f"{method} failed: {msg[:200]}"
                )

                # 重建 provider，避免“半死连接”
                self._init_provider()

                # 429限流用更长退避，避免继续触发限流
                if '429' in msg:
                    time.sleep(15)
                else:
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
        self._debug_trace_unsupported = False
        self._etherscan_unreachable = False
        self._key_pool = None  # 延迟加载 ETHERSCAN_API_KEYS
        self._eth_debug_printed = False
        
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

            # 1. 获取普通交易 + 内部交易（Etherscan，替代 merkle trace_filter）
            recs = self._eth_scan('txlist', target_address)
            traces = [self._eth_tx_to_trace(r) for r in recs]
            irecs = self._eth_scan('txlistinternal', target_address)
            traces += [self._eth_tx_to_trace(r, is_internal=True) for r in irecs]
            print(f"地址 {target_address} 获取到 {len(traces)} 条普通交易记录")

            # 2. 获取ERC20代币转账记录
            token_transfers = self.get_erc20_transfers(target_address)
            print(f"地址 {target_address} 获取到 {len(token_transfers)} 条ERC20代币转账记录")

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
    
    def batch_fetch_traces(self, addresses, chunk=30, workers=24):
        """批量获取多个地址的 native + internal + ERC20 数据（Etherscan 并发），写入本地缓存。

        用 ThreadPoolExecutor 并发抓取，每个地址 3 次 Etherscan 调用
        （txlist + txlistinternal + tokentx），241 keys 轮询分摊限流。
        实测：24 并发独立 key 下聚合吞吐约 10 req/s（串行仅 1.75 req/s），0 限流错误。
        获取后写入 ./tmp 本地 CSV 和 subgraph_cache，供启发式的 get_addr_tx_list 命中。
        """
        # 跳过已在内存缓存、已有本地 CSV 或已有 slave1 缓存（output_dir/default_base_path）
        # 的地址。这些地址由 get_addr_tx_list 直接读 CSV，无需抓取。
        todo = []
        for a in addresses:
            al = a.lower()
            if not al or al in self.subgraph_cache:
                continue
            if os.path.exists(os.path.join(local_tmp_dir, f"{al}.csv")) or \
               os.path.exists(os.path.join(output_dir, f"{al}.csv")) or \
               os.path.exists(os.path.join(default_base_path, f"{al}.csv")):
                continue
            todo.append(al)
        if not todo:
            return
        fetched = 0

        def _one(addr):
            if self.timeout_controller and self.timeout_controller.is_timeout():
                return addr, None
            return addr, self._fetch_etherscan(addr)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_one, a) for a in todo]
            for fut in as_completed(futures):
                addr, graph_data = fut.result()
                if graph_data is None:
                    continue
                if graph_data:
                    self.save_to_csv(graph_data, os.path.join(local_tmp_dir, f"{addr}.csv"))
                self.subgraph_cache[addr] = graph_data or []
                self._update_cache_access(addr)
                fetched += 1
                if fetched % 100 == 0 or fetched == len(todo):
                    print(f"批量预取进度: {fetched}/{len(todo)}")
        print(f"批量预取完成: {len(todo)} 个地址")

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
    
    def _get_key_pool(self):
        if self._key_pool is None:
            try:
                from utils.config import ETHERSCAN_API_KEYS
                if ETHERSCAN_API_KEYS:
                    self._key_pool = _KeyPool(ETHERSCAN_API_KEYS)
            except Exception:
                self._key_pool = None
        return self._key_pool

    def _eth_scan(self, action, address, page=1, offset=10000, start_block=0, end_block=27025780):
        """通用 Etherscan account 请求：241 keys 轮询 + proxy。返回 result 列表或 []。"""
        if self.timeout_controller and self.timeout_controller.is_timeout():
            return []
        pool = self._get_key_pool()
        for attempt in range(5):
            key = pool.next() if pool else self.api_key
            url = (f"https://api.etherscan.io/v2/api?chainid=1&module=account&action={action}"
                   f"&address={address}&page={page}&offset={offset}"
                   f"&startblock={start_block}&endblock={end_block}&sort=asc&apikey={key}")
            try:
                resp = requests.get(url, proxies=ETHERSCAN_PROXY, timeout=15)
                data = resp.json()
                if data.get('status') == '1':
                    return data.get('result', [])
                msg = str(data.get('result', ''))
                if data.get('message') == 'NOTOK' and 'rate limit' in msg.lower():
                    if not self._eth_debug_printed:
                        self._eth_debug_printed = True
                        print(f"Etherscan rate-limit: {action} addr={address[:10]}.. key={key[:8] if key else None} msg={msg[:80]}")
                    time.sleep(0.3 * (attempt + 1))
                    continue
                if not self._eth_debug_printed:
                    self._eth_debug_printed = True
                    print(f"Etherscan {action} addr={address[:10]}.. status={data.get('status')} message={data.get('message')} result={msg[:120]}")
                return []  # 无交易/其他错误
            except Exception as e:
                if attempt < 4:
                    time.sleep(0.3 * (attempt + 1))
                    continue
                if not self._etherscan_unreachable:
                    self._etherscan_unreachable = True
                    print(f"Etherscan不可达（{type(e).__name__}），跳过 {action} 数据")
                return []
        return []

    @staticmethod
    def _eth_tx_to_trace(rec, is_internal=False):
        """Etherscan txlist/txlistinternal 记录 -> trace_filter 兼容格式（供 process_traces_to_graph 处理）。"""
        try:
            value_wei = int(rec.get('value', 0) or 0)
        except Exception:
            value_wei = 0
        to = rec.get('to', '') or ''
        ttype = 'create' if (not is_internal and not to) else 'call'
        return {
            "action": {
                "from": rec.get('from', ''),
                "to": to,
                "value": hex(value_wei),
                "callType": rec.get('type', '') if is_internal else '',
                "gas": rec.get('gas', '0'),
                "input": rec.get('input', ''),
            },
            "blockNumber": rec.get('blockNumber', '0'),
            "type": ttype,
            "transactionHash": rec.get('hash', ''),
        }

    def _fetch_etherscan(self, address):
        """用 Etherscan 抓取一个地址的 native + internal + ERC20 数据，返回 graph_data 列表。"""
        recs = self._eth_scan('txlist', address)
        traces = [self._eth_tx_to_trace(r) for r in recs]
        irecs = self._eth_scan('txlistinternal', address)
        traces += [self._eth_tx_to_trace(r, is_internal=True) for r in irecs]
        tokens = self._eth_scan('tokentx', address)
        return self.process_traces_to_graph(traces, tokens, get_create=False)

    def get_erc20_transfers(self, address, start_block=0, end_block=27025780):
        """
        使用Etherscan API获取指定地址的ERC20代币转账记录（241 keys 轮询）
        """
        return self._eth_scan('tokentx', address, start_block=start_block, end_block=end_block)
    
    # def get_transaction_receipt(self, tx_hash, max_retries=3):
    #     """获取交易收据"""

    #     # 检查总体超时
    #     if self.timeout_controller and self.timeout_controller.is_timeout():
    #         print(f"总体超时：种子节点处理已超过{self.timeout_controller.total_timeout}秒，停止获取新数据")
    #         return []

    #     try:
    #         # 使用RPC调用获取交易收据
    #         result = self.http_provider.make_request('eth_getTransactionReceipt', [tx_hash])
    #         if 'result' in result:
    #             return result['result']
    #         print(f"获取交易 {tx_hash} 收据失败: {result}")
    #         return None
    #     except Exception as e:
    #         print(f"获取交易 {tx_hash} 收据时出错: {str(e)}")
    #         return None

    def get_create_pairs(self, tx_hash):
        """
        使用callTracer跟踪交易执行，并解析出创建的合约地址
        
        Args:
            tx_hash: 交易哈希
        Returns:
            [(deployer1, deployed1), (deployer2, deployed2), ...]
        """

        # 检查总体超时
        if self.timeout_controller and self.timeout_controller.is_timeout():
            print(f"总体超时：种子节点处理已超过{self.timeout_controller.total_timeout}秒，停止获取新数据")
            return []

        # 端点不支持debug_traceTransaction时快速失败，避免逐笔浪费RPC调用
        if self._debug_trace_unsupported:
            return []

        try:
            # 构建tracer参数
            tracer_params = {
                "tracer": "callTracer"
            }

            # 使用RPC调用debug_traceTransaction
            result = self.http_provider.make_request('debug_traceTransaction', [tx_hash, tracer_params])

            if 'result' in result:
                trace_data = result['result']

                # 解析trace数据，提取创建的合约地址对
                create_pairs = self._extract_created_contracts(trace_data)
                return create_pairs
            else:
                err = result.get('error', {}) if isinstance(result, dict) else {}
                if isinstance(err, dict) and err.get('code') in (-32601, -32602, -32600):
                    self._debug_trace_unsupported = True
                    print(f"debug_traceTransaction 不被当前RPC端点支持，后续跳过CREATE解析")
                else:
                    print(f"Trace transaction {tx_hash} failed: {result}")
                return []
                
        except Exception as e:
            print(f"Trace transaction {tx_hash} error: {str(e)}")
            return []

    def _extract_created_contracts(self, trace_data):
        """
        递归解析trace数据，提取所有通过CREATE/CREATE2创建的合约地址对
        
        Args:
            trace_data: trace数据
        Returns:
            [(deployer1, deployed1), (deployer2, deployed2), ...]
        """
        create_pairs = []
        
        def traverse_calls(calls_list):
            if not calls_list:
                return
            
            for call in calls_list:
                # 检查当前调用是否是CREATE或CREATE2
                call_type = call.get('type', '').upper()
                if call_type in ['CREATE', 'CREATE2']:
                    from_address = call.get('from')
                    to_address = call.get('to')
                    if from_address and to_address:
                        create_pairs.append((from_address.lower(), to_address.lower()))
                
                # 递归检查子调用
                sub_calls = call.get('calls', [])
                if sub_calls:
                    traverse_calls(sub_calls)
        
        # 首先检查根级调用
        root_type = trace_data.get('type', '').upper()
        if root_type in ['CREATE', 'CREATE2']:
            from_address = trace_data.get('from')
            to_address = trace_data.get('to')
            if from_address and to_address:
                create_pairs.append((from_address.lower(), to_address.lower()))
        
        # 检查根级的子调用
        root_calls = trace_data.get('calls', [])
        traverse_calls(root_calls)
        
        return create_pairs

    def process_traces_to_graph(self, traces, token_transfers=None, get_create=True):
        """将原始trace数据和代币转账数据转换为图结构"""
        graph_data = []
        create_txs = set()
        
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
                create_txs.add(tx_hash)
            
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

        # TODO: 如果有合约创建，那就trace一下这个hash，把to地址全部补充回刚才的traces里。
        # 注意，要与原先的那条触发该CREATE的trace对应上。
        for tx_hash in create_txs:

            # 检查总体超时
            if self.timeout_controller and self.timeout_controller.is_timeout():
                print(f"总体超时：种子节点处理已超过{self.timeout_controller.total_timeout}秒，停止获取新数据")
                break
        
            createPairs = self.get_create_pairs(tx_hash)  # 现在createPairs大概是这样的[("0xdeployer", "0xdeployed")]
            
            for i, trace_item in enumerate(graph_data):
                matching_deployed_address = None
                for deployer_addr, deployed_addr in createPairs:
                    if (not trace_item["target"] or trace_item["target"] == "") \
                        and trace_item["tx_hash"].lower() == tx_hash    \
                        and trace_item["source"].lower() == deployer_addr.lower():
                        matching_deployed_address = deployed_addr
                        break
                
                # 更新目标地址
                if matching_deployed_address:
                    graph_data[i]["target"] = matching_deployed_address
                    print(f"发现合约创建交易 {tx_hash}, 已更新target为合约地址: {matching_deployed_address}")
        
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
        create_txs = set()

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
                    create_txs.add(tx["tx_hash"])
                    
                tx_list.append(tx)

            # TODO: 如果有合约创建，那就trace一下这个hash，把to地址全部补充回刚才的traces里。
            # 注意，要与原先的那条触发该CREATE的trace对应上。
            for tx_hash in create_txs:
                createPairs = self.get_create_pairs(tx_hash)  # 现在createPairs大概是这样的[("0xdeployer", "0xdeployed")]
                
                for i, trace_item in enumerate(tx_list):
                    matching_deployed_address = None
                    for deployer_addr, deployed_addr in createPairs:
                        if not trace_item["target"] or trace_item["target"] == "" \
                            and trace_item["tx_hash"].lower() == tx_hash    \
                            and trace_item["source"].lower() == deployer_addr.lower():
                            matching_deployed_address = deployed_addr
                            break
                    
                    # 更新目标地址
                    if matching_deployed_address:
                        tx_list[i]["target"] = matching_deployed_address
                        print(f"发现合约创建交易 {tx_hash}, 已更新target为合约地址: {matching_deployed_address}")
                        create_changed = True

                    
        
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