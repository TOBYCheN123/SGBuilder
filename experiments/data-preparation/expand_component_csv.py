import os
import json
import pandas as pd
from tqdm import tqdm

# 配置路径
COMPONENTS_CSV_DIR = './components_csv'
NORMAL_TX_IN_DIR = './normal_tx_record/inwards'
NORMAL_TX_OUT_DIR = './normal_tx_record/outwards'
PHISHING_NODES_FILE = './eth.json'
OUTPUT_DIR = './component_csv_expanded'

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_phishing_nodes():
    """加载所有已知钓鱼节点地址"""
    with open(PHISHING_NODES_FILE, 'r') as f:
        phishing_data = json.load(f)
    return set(phishing_data.keys())

def find_normal_nodes_in_component(component_file, phishing_nodes):
    """在组件交易记录中找出所有普通节点"""
    df = pd.read_csv(os.path.join(COMPONENTS_CSV_DIR, component_file))
    
    # 确保地址是字符串类型
    df['source'] = df['source'].astype(str)
    df['target'] = df['target'].astype(str)
    
    # 找出所有非钓鱼节点的地址
    all_nodes = set(df['source']).union(set(df['target']))
    normal_nodes = {node for node in all_nodes if node not in phishing_nodes}
    
    return normal_nodes

def load_normal_transactions(normal_nodes):
    """加载普通节点的所有交易记录"""
    expanded_txs = []
    
    for node in tqdm(normal_nodes, desc="Loading normal transactions"):
        # 确保节点地址是字符串且小写
        node_str = str(node).lower().strip()
        
        # 加载入账交易
        in_file = os.path.join(NORMAL_TX_IN_DIR, f"{node_str}.csv")
        if os.path.exists(in_file):
            try:
                in_df = pd.read_csv(in_file)
                # 确保新加载的数据也处理了类型
                in_df['source'] = in_df['source'].astype(str)
                in_df['target'] = in_df['target'].astype(str)
                expanded_txs.append(in_df)
            except Exception as e:
                print(f"Error loading {in_file}: {str(e)}")
        
        # 加载出账交易
        out_file = os.path.join(NORMAL_TX_OUT_DIR, f"{node_str}.csv")
        if os.path.exists(out_file):
            try:
                out_df = pd.read_csv(out_file)
                out_df['source'] = out_df['source'].astype(str)
                out_df['target'] = out_df['target'].astype(str)
                expanded_txs.append(out_df)
            except Exception as e:
                print(f"Error loading {out_file}: {str(e)}")
    
    if expanded_txs:
        return pd.concat(expanded_txs, ignore_index=True)
    return pd.DataFrame()

def expand_component(component_file, phishing_nodes):
    """扩展单个组件的交易记录"""
    # 加载原始交易记录
    original_df = pd.read_csv(os.path.join(COMPONENTS_CSV_DIR, component_file))
    
    # 找出所有普通节点
    normal_nodes = find_normal_nodes_in_component(component_file, phishing_nodes)
    
    if not normal_nodes:
        return original_df
    
    # 加载这些普通节点的所有交易
    normal_txs = load_normal_transactions(normal_nodes)
    
    if normal_txs.empty:
        return original_df
    
    # 合并交易记录
    combined_df = pd.concat([original_df, normal_txs], ignore_index=True)

    # 添加去重操作 - 假设所有列都相同才认为是重复记录
    combined_df = combined_df.drop_duplicates()
    
    return combined_df

def process_all_components():
    """处理所有组件文件"""
    phishing_nodes = load_phishing_nodes()
    component_files = [f for f in os.listdir(COMPONENTS_CSV_DIR) if f.endswith('.csv')]
    
    for component_file in tqdm(component_files, desc="Processing components"):
        if component_file.startswith("Top00"): # 不做top00
            continue
        # 扩展交易记录
        expanded_df = expand_component(component_file, phishing_nodes)
        
        # 保存到新目录
        output_path = os.path.join(OUTPUT_DIR, component_file)
        expanded_df.to_csv(output_path, index=False)

if __name__ == "__main__":
    print("Starting transaction expansion process...")
    process_all_components()
    print("\nAll components processed successfully!")
    print(f"Expanded transaction records saved to: {OUTPUT_DIR}")