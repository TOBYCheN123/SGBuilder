import json
import os

def process_address_groups():
    # 读取地址-团伙数据集
    with open('../WeightedAPPR/0129-analyses/withAux_ground_truth_nonStrict_0308.json', 'r') as f:
        data = json.load(f)
    
    # 读取标签信息
    with open('./eth_sum_OtherSourcesAdded_enriched.json', 'r') as f:
        origin_labels_data = json.load(f)

    labels_data = {k.lower(): v for k, v in origin_labels_data.items()}  # 预处理字典

    # 创建输出目录
    output_dir = './FrameworkAdjusted/nodes_info_0328'
    os.makedirs(output_dir, exist_ok=True)
    
    # 遍历每个组
    for group_name, addresses in data['groups'].items():
        nodes_info = []
        
        for address in addresses:
            clean_address = address.lower()
            
            # 查询标签信息
            if address in labels_data:
                category = labels_data[address].get('category', 'Other')
            elif address.lower() in labels_data:
                category = labels_data[address.lower()].get('category', 'Other')
            else:
                # 如果在标签数据中找不到，就是我们扩出来的节点，标记为Expanded
                category = 'Expanded'
            
            node_info = {
                "id": clean_address,
                "label": category
            }
            nodes_info.append(node_info)
        
        # 保存到对应文件
        filename = os.path.join(output_dir, f"{group_name}.json")
        with open(filename, 'w') as f:
            json.dump(nodes_info, f, indent=2)
        
        print(f"已保存 {len(nodes_info)} 个节点信息到 {filename}")
    
    print("处理完成！")

if __name__ == "__main__":
    process_address_groups()