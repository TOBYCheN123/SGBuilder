import os
import pandas as pd
import multiprocessing as mp
from functools import partial
import time
import json
import numpy as np

def is_phishing_address(addr, phishing_set):
    """检查地址是否为钓鱼地址（忽略大小写）"""
    return addr.lower() in phishing_set

def safe_str_conversion(val):
    """安全地将值转换为字符串，处理NaN和其他非字符串类型"""
    if pd.isna(val):
        return ""
    if isinstance(val, (float, int, np.number)):
        return str(val)
    return val

# 读取除了Top00以外的所有分量中的钓鱼地址
def get_target_files():
    """获取所有需要处理的文件路径"""
    # 1. 读取top_components目录下非Top00开头的文件
    top_component_files = [f for f in os.listdir('./top_components') 
                          if f.endswith('.csv') and not f.startswith('Top00')]
    
    target_files = set()
    
    # 2. 从这些文件中提取Node列作为目标文件名
    for comp_file in top_component_files:
        df = pd.read_csv(os.path.join('./top_components', comp_file))
        if 'Node' in df.columns:
            target_files.update(df['Node'].dropna().astype(str).tolist())
    
    # 3. 在eth目录下查找这些文件
    eth_files = []
    for target in target_files:
        csv_path = os.path.join('./eth', f"{target}.csv")
        if os.path.exists(csv_path):
            eth_files.append(csv_path)
    
    return eth_files

def process_file(file_path, phishing_set):
    """处理单个账户文件，仅验证猜想1"""
    address = os.path.basename(file_path).split('.')[0]
    results = {'file': file_path, 'address': address, 'conjecture1': False, 'funder_address': ""}
    
    try:
        # 读取CSV文件，忽略无数据的文件
        try:
            df = pd.read_csv(file_path)
        except (pd.errors.EmptyDataError, FileNotFoundError):
            return results
        if df.empty or len(df) < 1:
            return results
        
        # 预处理 - 确保字段格式正确
        df['block'] = pd.to_numeric(df['block'], errors='coerce')
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        df = df.dropna(subset=['block', 'amount'])

        # 只考虑eth funder
        df = df[df["type"] == "native"]
        if df.empty or len(df) < 1:
            return results
        
        # 确保关键字段是字符串类型
        df['source'] = df['source'].apply(safe_str_conversion)
        df['target'] = df['target'].apply(safe_str_conversion)
        
        # 猜想1：验证funder/creator是否为钓鱼账户
        sorted_df = df.sort_values('block')
        if len(sorted_df) > 0:
            first_tx = sorted_df.iloc[0]
            if 'source' in first_tx and pd.notna(first_tx['source']):
                funder = safe_str_conversion(first_tx['source']).strip()
                funder_lower = funder.lower()
                # 保存原始funder地址（保留大小写）
                results['funder_address'] = funder
                # 检查funder是否为钓鱼地址
                # results['conjecture1'] = funder_lower in phishing_set
                # 检查funder是否为正常地址
                results['conjecture1'] = funder_lower not in phishing_set                
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        if 'object has no attribute' in str(e):
            print("Likely due to missing or non-string values in source/target columns")
    
    return results

if __name__ == '__main__':
    # 配置路径和进程数
    # DIR_PATH = "./normal_tx_record/"  # 修改为普通交易记录目录
    num_processes = max(4, mp.cpu_count() * 2)  # 动态调整进程数
    
    # 获取所有CSV文件路径
    # all_files = [os.path.join(DIR_PATH, f) 
    #              for f in os.listdir(DIR_PATH) 
    #              if f.endswith('.csv')]
    all_files = get_target_files() # 关掉这一行，打开上一行，就可以改成遍历普通交易
    print(f"Found {len(all_files):,} CSV files to process")
    
    # 从eth.json构建钓鱼地址集合（小写）
    with open('./eth.json', 'r') as f:
        phishing_data = json.load(f)
        phishing_addresses = {addr.lower() for addr in phishing_data.keys()}
    print(f"Created phishing address set from eth.json ({len(phishing_addresses):,} items)")
    
    # 创建输出文件
    with open('conjecture1_normal_onlyIn.txt', 'w') as c1_file:
        # 并行处理所有文件
        start_time = time.time()
        with mp.Pool(processes=num_processes) as pool:
            process_func = partial(process_file, phishing_set=phishing_addresses)
            results = pool.imap_unordered(process_func, all_files, chunksize=10)
            
            # 实时统计结果并保存地址
            count_conjecture1 = 0
            processed = 0
            
            for res in results:
                if res['conjecture1']:
                    count_conjecture1 += 1
                    # 写入账户地址和funder地址（用逗号分隔）
                    c1_file.write(f"{res['address']},{res['funder_address']}\n")
                    c1_file.flush()  # 及时写入磁盘
                    
                processed += 1
                
                # 每1万文件打印进度
                if processed % 10000 == 0:
                    elapsed = time.time() - start_time
                    rate = processed / elapsed
                    print(f"Processed {processed:,}/{len(all_files):,} "
                          f"({processed/len(all_files)*100:.1f}%), "
                          f"Rate: {rate:.1f} files/sec, "
                          f"C1: {count_conjecture1:,}")
    
    # 最终结果
    print("\nFinal Results:")
    print(f"总账户数: {len(all_files):,}")
    print(f"满足猜想1的账户数: {count_conjecture1:,} ({count_conjecture1/len(all_files)*100:.2f}%)")
    print(f"结果文件已保存: ({count_conjecture1:,} 条记录)")
    print(f"总耗时: {time.time()-start_time:.2f} seconds")