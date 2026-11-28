import json
import os
import argparse
import sys
from typing import Set, List, Dict, Any

def save_phishing_nodes(phishing_nodes, file_path):
    """保存钓鱼节点到文件"""
    if isinstance(phishing_nodes, set):
        data = list(phishing_nodes)
    elif isinstance(phishing_nodes, dict):
        # 如果是字典格式，直接保存
        data = phishing_nodes
    else:
        data = phishing_nodes
    
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

def load_phishing_nodes(file_path):
    """加载已保存的钓鱼节点"""
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            data = json.load(f)
        return set(data) if isinstance(data, list) else set(data.get('phishing_nodes', []))
    return set()

# 在文件开头添加命令行参数解析
def parse_args():
    parser = argparse.ArgumentParser(description='Phishing Network Expansion Tool')
    parser.add_argument('--start_num', type=int, required=True, help='Start number for seed addresses')
    parser.add_argument('--end_num', type=int, required=True, help='End number for seed addresses')
    parser.add_argument('--api_controller', type=int, default=0, help='API controller index (default: 0)')
    parser.add_argument('--timeout', type=int, default=600, help='Per-seed timeout in seconds (default: 600)')
    return parser.parse_args()

def setup_logging(start_num, end_num, api_controller):
    # 创建日志目录
    log_dir = "./expand_logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # 生成日志文件名
    log_filename = f"log_{start_num}-{end_num}_API{api_controller}.txt"
    log_path = os.path.join(log_dir, log_filename)
    
    # 重定向 stdout 和 stderr 到日志文件
    class Logger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.logfile = open(filename, 'w', encoding='utf-8')
        
        def write(self, message):
            self.terminal.write(message)
            self.logfile.write(message)
            self.logfile.flush()
        
        def flush(self):
            self.terminal.flush()
            self.logfile.flush()
    
    sys.stdout = Logger(log_path)
    sys.stderr = Logger(log_path)

def load_true_gang_members(file_path):
    """加载已知的真实团伙成员地址"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    return [key.lower() for key in data.keys()]

def load_true_gang_members_fromTxt(file_path):
    """加载已知的真实团伙成员地址"""
    with open(file_path, 'r') as f:
        lines = f.readlines()
    return [line.strip().lower() for line in lines if line.strip()]

def filter_tx_list(tx_list: List[Dict], phishing_nodes: Set[str], checked_neighbors: Set[str], current_node: str = None) -> List[Dict]:
    """过滤交易列表，移除与已知钓鱼节点的交易"""
    filtered_txs = []
    filtered_cnt = 0
    for tx in tx_list:
        source = tx.get('source')
        target = tx.get('target')
        
        opponent = source if target == current_node else target if source == current_node else None
        # if opponent and (opponent in phishing_nodes or opponent in checked_neighbors or opponent in ALL_KNOWN_PHISHING_ADDRS_SET):
        if opponent and (opponent in phishing_nodes or opponent in checked_neighbors):
            filtered_cnt += 1
            continue  # 跳过与已知钓鱼节点或已检查邻居的交易
        
        filtered_txs.append(tx)
    print(f"过滤掉{filtered_cnt}条交易")
    return filtered_txs

# 这里会滤掉create的交易，其他交易只保留native且值不为0的，用于SG1和SG2.
# create启发式用的交易列表不是这个过滤过的，而是all_tx_list
def preprocess_tx_list(tx_list: List[Dict]) -> List[Dict]:
    """预处理交易列表"""
    return [
        tx for tx in tx_list 
        if tx['type'] == 'native' 
        and float(tx['amount']) != 0 
        and tx['trace_type'] != 'create'
    ]

def find_latest_checkpoint(output_file, total_seeds):
    """查找最新的checkpoint文件"""
    import os
    import glob
    
    pattern = f"./real_time_expand/{output_file}_checkpoint_*.json"
    checkpoints = glob.glob(pattern)
    
    if not checkpoints:
        return None, None
    
    # 找到编号最大的checkpoint
    max_i = 0
    latest_checkpoint = None
    for cp in checkpoints:
        try:
            i = int(cp.split('_')[-1].replace('.json', ''))
            if i <= total_seeds and i > max_i:
                max_i = i
                latest_checkpoint = cp
        except:
            continue
    
    return latest_checkpoint, max_i

def load_checkpoint(checkpoint_path):
    """加载checkpoint文件"""
    with open(checkpoint_path, 'r', encoding='utf-8') as f:
        checkpoint_data = json.load(f)
    
    return checkpoint_data