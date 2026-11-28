import os
import glob
from collections import defaultdict
import re

def analyze_logs(log_dir="./logs"):
    """
    高效分析日志文件中API请求的成功和失败比例
    """
    # 定义正则表达式模式以提高匹配效率
    patterns = {
        'chainnode_success': [
            re.compile(r'地址\s+([a-zA-Z0-9]+)\s+获取到\s+(\d+)\s+条普通交易记录'),
#            re.compile(r'从缓存获取地址\s+([a-zA-Z0-9]+)\s+的交易数据'),
#            re.compile(r'从\s+[^ ]+\s+读取到\s+(\d+)\s+条交易记录')
        ],
        'chainnode_fail': [
            re.compile(r'地址\s+([a-zA-Z0-9]+)\s+API返回错误')
        ],
        'etherscan_success': [
            re.compile(r'地址\s+([a-zA-Z0-9]+)\s+获取到\s+([1-9]\d*)\s+条ERC20代币转账记录'),  # 只匹配 > 0 的数量
#            re.compile(r'从缓存获取地址\s+([a-zA-Z0-9]+)\s+的交易数据'),
#            re.compile(r'从\s+[^ ]+\s+读取到\s+(\d+)\s+条交易记录')
        ],
        'etherscan_fail': [
            re.compile(r'获取ERC20转账记录时出错:\s+(.*)')
        ]
    }
    
    # 统计计数器
    stats = {
        'chainnode': {'success': 0, 'fail': 0},
        'etherscan': {'success': 0, 'fail': 0}
    }
    
    # 获取所有日志文件
    log_files = []
    for ext in ['*.log', '*.txt', '*.out']:
        log_files.extend(glob.glob(os.path.join(log_dir, ext)))
    
    print(f"发现 {len(log_files)} 个日志文件，开始分析...")
    
    # 处理每个日志文件
    for file_path in log_files:
        try:
            with open(file_path, 'r', encoding='utf-8', buffering=8192) as f:
                # 分块读取大文件以节省内存
                while True:
                    lines = f.readlines(1024 * 1024)  # 每次读取1MB
                    if not lines:
                        break
                    
                    for line in lines:
                        line = line.strip()
                        if not line:
                            continue
                        
                        # 检查Chainnode API
                        chainnode_matched = False
                        for pattern in patterns['chainnode_success']:
                            if pattern.search(line):
                                stats['chainnode']['success'] += 1
                                chainnode_matched = True
                                break
                        
                        if not chainnode_matched:
                            for pattern in patterns['chainnode_fail']:
                                if pattern.search(line):
                                    stats['chainnode']['fail'] += 1
                                    chainnode_matched = True
                                    break
                        
                        # 检查Etherscan API
                        etherscan_matched = False
                        for pattern in patterns['etherscan_success']:
                            if pattern.search(line):
                                stats['etherscan']['success'] += 1
                                etherscan_matched = True
                                break
                        
                        if not etherscan_matched:
                            for pattern in patterns['etherscan_fail']:
                                if pattern.search(line):
                                    stats['etherscan']['fail'] += 1
                                    etherscan_matched = True
                                    break
        
        except UnicodeDecodeError:
            # 如果UTF-8解码失败，尝试其他编码
            try:
                with open(file_path, 'r', encoding='gbk', buffering=8192) as f:
                    while True:
                        lines = f.readlines(1024 * 1024)
                        if not lines:
                            break
                        
                        for line in lines:
                            line = line.strip()
                            if not line:
                                continue
                            
                            # 同样的处理逻辑
                            chainnode_matched = False
                            for pattern in patterns['chainnode_success']:
                                if pattern.search(line):
                                    stats['chainnode']['success'] += 1
                                    chainnode_matched = True
                                    break
                            
                            if not chainnode_matched:
                                for pattern in patterns['chainnode_fail']:
                                    if pattern.search(line):
                                        stats['chainnode']['fail'] += 1
                                        chainnode_matched = True
                                        break
                            
                            etherscan_matched = False
                            for pattern in patterns['etherscan_success']:
                                if pattern.search(line):
                                    stats['etherscan']['success'] += 1
                                    etherscan_matched = True
                                    break
                            
                            if not etherscan_matched:
                                for pattern in patterns['etherscan_fail']:
                                    if pattern.search(line):
                                        stats['etherscan']['fail'] += 1
                                        etherscan_matched = True
                                        break
            except Exception as e:
                print(f"跳过文件 {file_path}: {e}")
                continue
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
            continue
    
    return stats

def print_statistics(stats):
    """
    打印统计结果
    """
    print("\n" + "="*60)
    print("API请求统计结果")
    print("="*60)
    
    for api_name, counts in stats.items():
        total = counts['success'] + counts['fail']
        success_rate = (counts['success'] / total * 100) if total > 0 else 0
        
        print(f"\n{api_name.upper()} API:")
        print(f"  成功请求数: {counts['success']}")
        print(f"  失败请求数: {counts['fail']}")
        print(f"  总请求数:   {total}")
        print(f"  成功率:     {success_rate:.2f}%")
        
        if counts['fail'] > 0:
            fail_rate = (counts['fail'] / total * 100) if total > 0 else 0
            print(f"  失败率:     {fail_rate:.2f}%")
    
    # 总体统计
    total_chainnode = stats['chainnode']['success'] + stats['chainnode']['fail']
    total_etherscan = stats['etherscan']['success'] + stats['etherscan']['fail']
    overall_total = total_chainnode + total_etherscan
    overall_success = stats['chainnode']['success'] + stats['etherscan']['success']
    overall_rate = (overall_success / overall_total * 100) if overall_total > 0 else 0
    
    print(f"\n总体统计:")
    print(f"  总成功请求数: {overall_success}")
    print(f"  总失败请求数: {stats['chainnode']['fail'] + stats['etherscan']['fail']}")
    print(f"  总请求数:     {overall_total}")
    print(f"  总体成功率:   {overall_rate:.2f}%")

if __name__ == "__main__":
    import time
    
    start_time = time.time()
    stats = analyze_logs("./logs")
    end_time = time.time()
    
    print_statistics(stats)
    print(f"\n分析完成，耗时: {end_time - start_time:.2f} 秒")
