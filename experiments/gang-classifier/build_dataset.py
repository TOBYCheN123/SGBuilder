import os
import glob
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# --- ⚙️ 路径配置 (与你的FLAML脚本严格对齐) ---
CACHE_X_PATH = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/gang_features_cached.csv"
CACHE_Y_PATH = "/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/gang_labels_cached.npy"
JSON_MAPPING_PATH = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/gang_labels_mapping.json'   # 用来获取文件名顺序
SUBGRAPH_DIR = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/components_csv_withAux_0308'

def map_to_core_11_categories(category_str):
    if not isinstance(category_str, str): return None
    if "Spoofing" in category_str or "Poisoning" in category_str or "Hijack" in category_str:
        return "Address Spoofing & Poisoning"
    elif "Counterfeit" in category_str or "Fake Mints" in category_str:
        return "Counterfeit Tokens"
    elif "MEV" in category_str or "Arbitrage" in category_str or "Frontrunning" in category_str:
        return "Fake MEV & Arbitrage Bot Scams"
    elif "Ponzi" in category_str or "Fraudulent Services" in category_str or "Mining" in category_str or "Pig-Butchering" in category_str:
        return "Fraudulent Services & Ponzi Schemes"
    elif "Giveaway" in category_str or "Donation" in category_str or "Trust-Trading" in category_str:
        return "Giveaway Scams"
    elif "Laundering" in category_str or "Illicit Funds" in category_str:
        return "Illicit Money Laundering"
    elif "Phishing & Impersonation" in category_str or ("Phishing" in category_str and "Impersonation" in category_str):
        return "Phishing & Impersonation"
    elif "Phishing" in category_str or "Impersonation" in category_str:
        return "Phishing & Impersonation"
    elif "Rug Pull" in category_str or "Exit Scam" in category_str:
        return "Rug Pull & Exit Scam"
    elif "Sanctioned" in category_str or "Threat Actor" in category_str or "Hack-Linked" in category_str:
        return "Sanctioned & Hack-Linked Addresses"
    elif "Spamming" in category_str or "Spam" in category_str:
        return "Spamming"
    elif "Drainers" in category_str or "Drainer" in category_str or "Approval" in category_str or "Permit Theft" in category_str:
        return "Wallet Drainers"
    return None

def load_clean_resources():
    # 1. 读入原始特征矩阵与原始标签
    feat_df = pd.read_csv(CACHE_X_PATH)
    y_raw = np.load(CACHE_Y_PATH, allow_pickle=True).tolist()
    
    # 2. 严格同步你先前的清洗与数值稳健手段
    feat_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    feat_df.fillna(0.0, inplace=True)
    feat_df = feat_df.clip(lower=-1e12, upper=1e12)
    
    # 3. 标签清洗映射
    df_labels = pd.DataFrame({'raw_label': y_raw})
    df_labels['clean_label'] = df_labels['raw_label'].apply(map_to_core_11_categories)
    
    # 4. 获取对应的 27565 个子图文件名列表
    with open(JSON_MAPPING_PATH, 'r', encoding='utf-8') as f:
        gang_keys = list(json.load(f).keys())
        
    # 5. 建立【局部纯净特征库】
    final_mapping = {}
    cleaned_labels_list = []
    
    print("⏳ 正在根据11大核心类进行合法性清洗拦截...")
    for idx, filename in enumerate(gang_keys):
        clean_lbl = df_labels['clean_label'].iloc[idx]
        if pd.isna(clean_lbl) or clean_lbl is None:
            continue # 🚯 灰色噪声，直接拦截丢弃！
            
        row_features = feat_df.iloc[idx].values.astype(np.float32)
        final_mapping[filename] = (row_features, clean_lbl)
        cleaned_labels_list.append(clean_lbl)
        
    # 6. 初始化唯一的 sklearn 标签编码器（强制卡死在11类）
    le = LabelEncoder()
    le.fit(cleaned_labels_list)
    
    print(f"✅ 清洗完毕！成功拦截了垃圾数据。")
    print(f"📊 最终留用纯净子图数量: {len(final_mapping)} 个")
    print(f"📊 核心目标大类数量: {len(le.classes_)} 类")
    
    return final_mapping, le

def build_pyg_graph(csv_path, final_mapping, le):
    filename = os.path.basename(csv_path)
    
    # 拦截：如果该图不在纯净 5000+ 列表里，直接扔掉
    if filename not in final_mapping:
        return None
        
    tab_feat, txt_label = final_mapping[filename]
    int_label = int(le.transform([txt_label])[0]) # 翻译为 0-10 整数标签
    
    # 读取当前的局部交易记录边
    df = pd.read_csv(csv_path)
    if df.empty or len(df) < 1:
        return None
        
    # 点变整数 ID
    unique_addrs = pd.concat([df['source'], df['target']]).unique()
    addr_to_id = {addr: i for i, addr in enumerate(unique_addrs)}
    num_nodes = len(unique_addrs)
    
    # 边 edge_index
    src_ids = df['source'].map(addr_to_id).values
    dst_ids = df['target'].map(addr_to_id).values
    edge_index = torch.tensor(np.array([src_ids, dst_ids]), dtype=torch.long)
    
    # 边特征 edge_attr
    amounts = np.log1p(df['amount'].fillna(0).values.astype(np.float32))
    gases = np.log1p(df['gas'].fillna(0).values.astype(np.float32))
    edge_attr = torch.tensor(np.stack([amounts, gases], axis=1), dtype=torch.float32)
    
    # 点特征 (入度, 出度)
    in_deg = np.bincount(dst_ids, minlength=num_nodes)
    out_deg = np.bincount(src_ids, minlength=num_nodes)
    node_deg = torch.tensor(np.stack([in_deg, out_deg], axis=1), dtype=torch.float32)
    
    x = torch.zeros((num_nodes, 16), dtype=torch.float32)
    x[:, :2] = node_deg
    
    # 构建 Data 对象
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([int_label], dtype=torch.long),
        graph_x=torch.tensor(tab_feat, dtype=torch.float32).unsqueeze(0)
    )
    return data

if __name__ == '__main__':
    import json
    
    final_mapping, encoder = load_clean_resources()
    csv_files = glob.glob(os.path.join(SUBGRAPH_DIR, "*.csv"))
    
    print(f"📦 开始对合法的子图 CSV 进行图特征包装...")
    pyg_dataset = []
    for file_path in tqdm(csv_files):
        graph_data = build_pyg_graph(file_path, final_mapping, encoder)
        if graph_data is not None:
            pyg_dataset.append(graph_data)
            
    print(f"\n💾 正在保存纯净图数据集 (共计 {len(pyg_dataset)} 个合法多维特征子图)...")
    torch.save(pyg_dataset, "pyg_subgraphs_dataset.pt")
    torch.save(encoder, "label_encoder.pt")
    print("🎉【绝无杂质】'pyg_subgraphs_dataset.pt' 成功生成！数据与 FLAML 完全对齐。")