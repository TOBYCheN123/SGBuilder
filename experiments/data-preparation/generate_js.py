import os
import json
import pyarrow.csv as pv
import pyarrow as pa
import pandas as pd
from pathlib import Path
import multiprocessing as mp
import queue
import threading

def generate_graph_js(csv_path, json_path, output_path, labels_data):
    """处理单个文件的函数"""
    try:
        # 使用pyarrow读取CSV文件
        table = pv.read_csv(csv_path)
        df = table.to_pandas()
        
        # 读取JSON文件获取节点标签信息
        with open(json_path, 'r', encoding='utf-8') as f:
            nodes_info = json.load(f)
        
        # 创建节点ID到标签的映射
        node_label_map = {}
        for node_info in nodes_info:
            node_label_map[node_info['id']] = node_info.get('label', 'Other')
        
        # 获取所有涉及的节点（source和target）
        all_nodes = set()
        if 'source' in df.columns:
            all_nodes.update(df['source'].astype(str).tolist())
        if 'target' in df.columns:
            all_nodes.update(df['target'].astype(str).tolist())
        
        # 为CSV中存在但JSON中不存在的节点添加默认标签
        for node_id in all_nodes:
            if node_id not in node_label_map:
                if node_id in labels_data:
                    node_label_map[node_id] = labels_data[node_id].get('category', 'Other')
                else:
                    node_label_map[node_id] = 'Normal'
        
        # 构建节点列表
        nodes = []
        for node_id in all_nodes:
            node_obj = {
                "id": node_id,
                "label": node_label_map[node_id],
            }
            
            nodes.append(node_obj)
        
        # 构建边列表
        edges = []
        for _, row in df.iterrows():
            edge = {
                "source": str(row['source']),
                "target": str(row['target'])
            }
            edges.append(edge)
        
        # 准备要包含在节点中的其他属性
        # additional_attrs = ['amount', 'block', 'type', 'token_symbol', 'timestamp', 'token_name']
        additional_attrs = []
        
        # 为节点添加额外的属性信息
        node_details = {}
        for _, row in df.iterrows():
            source = str(row['source'])
            target = str(row['target'])
            
            if source not in node_details:
                node_details[source] = {}
            if target not in node_details:
                node_details[target] = {}
                
            # 收集源节点的信息
            for attr in additional_attrs:
                if attr in df.columns and pd.notna(row[attr]) and str(row[attr]).strip() != '':
                    if attr not in node_details[source]:
                        node_details[source][attr] = set()
                    node_details[source][attr].add(str(row[attr]))
            
            # 收集目标节点的信息
            for attr in additional_attrs:
                if attr in df.columns and pd.notna(row[attr]) and str(row[attr]).strip() != '':
                    if attr not in node_details[target]:
                        node_details[target][attr] = set()
                    node_details[target][attr].add(str(row[attr]))
        
        # 将收集到的详细信息添加到节点中
        for node in nodes:
            node_id = node['id']
            if node_id in node_details:
                details = {}
                for attr, values in node_details[node_id].items():
                    if len(values) == 1:
                        details[attr] = list(values)[0]
                    else:
                        details[attr] = list(values)
                if details:
                    node['details'] = details
        
        # 创建最终的数据结构
        data = {
            "nodes": nodes,
            "edges": edges
        }
        
        # 写入JavaScript文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("const data = ")
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write(";\n")
        
        print(f"Generated {output_path}")
        return f"Success: {output_path}"
    
    except Exception as e:
        error_msg = f"Error processing {csv_path}: {str(e)}"
        print(error_msg)
        print(traceback.format_exc())
        return error_msg

def worker(task_queue, result_queue, labels_data):
    """工作进程函数"""
    while True:
        try:
            item = task_queue.get(timeout=1)
            if item is None:  # 结束信号
                break
            
            csv_path, json_path, output_path = item
            try:
                result = generate_graph_js(csv_path, json_path, output_path, labels_data)
                result_queue.put(('success', result))
            except Exception as e:
                error_msg = f"Error processing {csv_path}: {str(e)}"
                result_queue.put(('error', error_msg))
        except queue.Empty:
            continue


def main():
    csv_dir = "./FrameworkAdjusted/components_csv_withAux"
    json_dir = "./FrameworkAdjusted/nodes_info"
    output_dir = "./FrameworkAdjusted/generated_js"
    
    os.makedirs(output_dir, exist_ok=True)
    
    with open('./eth_sum_OtherSourcesAdded_enriched.json', 'r') as f:
        labels_data = json.load(f)

    csv_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
    
    # 准备任务
    tasks = []
    for csv_file in csv_files:
        base_name = csv_file.replace('.csv', '')
        json_file = f"{base_name}.json"
        csv_path = os.path.join(csv_dir, csv_file)
        json_path = os.path.join(json_dir, json_file)
        output_path = os.path.join(output_dir, f"{base_name}_graph.js")
        
        if not os.path.exists(json_path):
            print(f"Warning: JSON file {json_path} does not exist for CSV {csv_file}")
            os.makedirs(os.path.dirname(json_path), exist_ok=True)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump([], f)
        
        tasks.append((csv_path, json_path, output_path))
    
    # 创建队列和进程
    task_queue = mp.Queue()
    result_queue = mp.Queue()
    
    # 添加任务到队列
    for task in tasks:
        task_queue.put(task)
    
    # 启动工作进程
    num_processes = min(mp.cpu_count(), len(tasks))
    processes = []
    
    for _ in range(num_processes):
        p = mp.Process(target=worker, args=(task_queue, result_queue, labels_data))
        p.start()
        processes.append(p)
    
    # 收集结果
    completed = 0
    total_tasks = len(tasks)
    
    while completed < total_tasks:
        try:
            status, result = result_queue.get(timeout=10)
            print(result)
            completed += 1
        except queue.Empty:
            print("Timeout waiting for results...")
            break
    
    # 发送结束信号
    for _ in range(num_processes):
        task_queue.put(None)
    
    # 等待所有进程结束
    for p in processes:
        p.join(timeout=10)
    
    print("All tasks completed!")

if __name__ == "__main__":
    main()