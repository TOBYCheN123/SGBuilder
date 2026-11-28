import os
import pandas as pd
import multiprocessing as mp
from functools import partial
import time
import numpy as np

# 常量配置
ETH_TO_USD = 2000
MAX_BLOCK_DIFF = 1000
MAX_VALUE_DIFF_USD = 10
MAX_VALUE_DIFF_ETH = MAX_VALUE_DIFF_USD / ETH_TO_USD
MIN_TRANSFER_VALUE_USD = 50
MIN_TRANSFER_VALUE_ETH = MIN_TRANSFER_VALUE_USD / ETH_TO_USD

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

def process_file(file_path, phishing_set):
    """处理单个账户文件，返回两个猜想的验证结果"""
    address = os.path.basename(file_path).split('.')[0]
    results = {'file': file_path, 'address': address, 'conjecture1': False, 'conjecture2': False, 'funder_address': ""}
    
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
                results['conjecture1'] = funder_lower in phishing_set
        
        # 猜想2：检测桥梁特征（只分析ETH交易）
        eth_txs = df[df['type'] == 'native']
        if len(eth_txs) < 2:
            return results
            
        # 排序并重置索引
        eth_txs = eth_txs.sort_values('block').reset_index(drop=True)
        
        # 当前地址的小写形式（用于比较）
        addr_lower = address.lower()
        
        # 使用向量化操作检测符合条件的连续交易对
        for i in range(len(eth_txs) - 1):
            incoming = eth_txs.iloc[i]
            outgoing = eth_txs.iloc[i + 1]
            
            # 安全获取字符串值
            incoming_target = safe_str_conversion(incoming.get('target', '')).strip().lower()
            outgoing_source = safe_str_conversion(outgoing.get('source', '')).strip().lower()
            
            # 验证连续进出关系
            is_incoming = incoming_target == addr_lower
            is_outgoing = outgoing_source == addr_lower
            
            if not (is_incoming and is_outgoing):
                continue

            # 验证金额大小
            min_value = min(incoming['amount'], outgoing['amount'])
            if min_value < MIN_TRANSFER_VALUE_ETH:
                continue
                
            # 验证时间差
            block_diff = outgoing['block'] - incoming['block']
            if block_diff > MAX_BLOCK_DIFF:
                continue
                
            # 验证金额差
            amount_diff = abs(incoming['amount'] - outgoing['amount'])
            if amount_diff <= MAX_VALUE_DIFF_ETH:
                results['conjecture2'] = True
                break  # 找到一个即满足条件
                
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        if 'object has no attribute' in str(e):
            print("Likely due to missing or non-string values in source/target columns")
    
    return results

if __name__ == '__main__':
    # 配置路径和进程数
    DIR_PATH = "./eth/"
    num_processes = max(4, mp.cpu_count() * 2)  # 动态调整进程数
    
    # 获取所有CSV文件路径
    all_files = [os.path.join(DIR_PATH, f) 
                 for f in os.listdir(DIR_PATH) 
                 if f.endswith('.csv')]
    print(f"Found {len(all_files):,} CSV files to process")
    
    # 构建钓鱼地址集合（小写）
    phishing_addresses = {os.path.splitext(f)[0].lower() 
                          for f in os.listdir(DIR_PATH) 
                          if f.endswith('.csv')}
    print(f"Created phishing address set ({len(phishing_addresses):,} items)")
    
    # 创建输出文件
    with open('conjecture1.txt', 'w') as c1_file, open('conjecture2.txt', 'w') as c2_file:
        # 并行处理所有文件
        start_time = time.time()
        with mp.Pool(processes=num_processes) as pool:
            process_func = partial(process_file, phishing_set=phishing_addresses)
            results = pool.imap_unordered(process_func, all_files, chunksize=10)
            
            # 实时统计结果并保存地址
            count_conjecture1 = 0
            count_conjecture2 = 0
            processed = 0
            
            for res in results:
                if res['conjecture1']:
                    count_conjecture1 += 1
                    # 写入账户地址和funder地址（用逗号分隔）
                    c1_file.write(f"{res['address']},{res['funder_address']}\n")
                    c1_file.flush()  # 及时写入磁盘
                
                if res['conjecture2']:
                    count_conjecture2 += 1
                    c2_file.write(res['address'] + '\n')
                    c2_file.flush()  # 及时写入磁盘
                    
                processed += 1
                
                # 每1万文件打印进度
                if processed % 10000 == 0:
                    elapsed = time.time() - start_time
                    rate = processed / elapsed
                    print(f"Processed {processed:,}/{len(all_files):,} "
                          f"({processed/len(all_files)*100:.1f}%), "
                          f"Rate: {rate:.1f} files/sec, "
                          f"C1: {count_conjecture1:,}, C2: {count_conjecture2:,}")
    
    # 最终结果
    print("\nFinal Results:")
    print(f"总账户数: {len(all_files):,}")
    print(f"满足猜想1的账户数: {count_conjecture1:,} ({count_conjecture1/len(all_files)*100:.2f}%)")
    print(f"满足猜想2的账户数: {count_conjecture2:,} ({count_conjecture2/len(all_files)*100:.2f}%)")
    print(f"结果文件已保存: conjecture1.txt ({count_conjecture1:,} 条记录)")
    print(f"结果文件已保存: conjecture2.txt ({count_conjecture2:,} 条地址)")
    print(f"总耗时: {time.time()-start_time:.2f} seconds")