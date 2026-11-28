#!/usr/bin/env python3
import os
import csv

def main():
    eth_dir = "./eth"
    target_block = 18908894
    filtered_file = "filtered_seed_0131.txt"
    output_file = "2024Jan_filtered_seed.txt"
    
    print("开始筛选符合条件的CSV文件...")
    
    # 读取filtered_seed_0131.txt的内容
    with open(filtered_file, 'r') as f:
        filtered_addresses = set(line.strip() for line in f if line.strip())
    
    print(f"从 {filtered_file} 读取了 {len(filtered_addresses)} 个地址")
    
    # 筛选符合条件的CSV文件
    matched_addresses = set()
    
    for filename in os.listdir(eth_dir):
        if filename.endswith('.csv'):
            filepath = os.path.join(eth_dir, filename)
            
            # 去掉.csv后缀得到地址
            address = filename[:-4]  # 移除'.csv'
            
            try:
                with open(filepath, 'r') as csvfile:
                    reader = csv.reader(csvfile)
                    
                    # 跳过header行，获取第一行数据
                    rows = list(reader)
                    if len(rows) > 1:
                        first_row = rows[1]  # 第二行是实际数据的第一行
                        if len(first_row) > 3:  # 确保有block列
                            try:
                                block_num = int(first_row[3])  # block列是第4列（索引3）
                                if block_num < target_block:
                                    matched_addresses.add(address)
                                    print(f"匹配: {address} (block: {block_num})")
                            except ValueError:
                                print(f"警告: 无法解析 {address} 的block号: {first_row[3]}")
            except Exception as e:
                print(f"错误处理文件 {filepath}: {e}")
    
    print(f"筛选完成，找到 {len(matched_addresses)} 个符合条件的地址")
    
    # 计算交集
    intersection = matched_addresses.intersection(filtered_addresses)
    
    # 输出交集到新文件
    with open(output_file, 'w') as f:
        for addr in sorted(intersection):
            f.write(addr + '\n')
    
    print(f"交集结果已保存到 {output_file}")
    print(f"交集数量: {len(intersection)}")
    
    print("结果预览:")
    count = 0
    for addr in sorted(intersection):
        if count < 10:
            print(addr)
            count += 1
        else:
            break

if __name__ == "__main__":
    main()
