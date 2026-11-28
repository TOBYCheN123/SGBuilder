# integrate_expansion_to_ground_truth.py
import json

def integrate_expansion_to_ground_truth():
    # 加载ground truth
    with open('../comparison_experiment/ground_truth_nonStrict.json', 'r', encoding='utf-8') as f:
    # with open('../comparison_experiment/ground_truth_strict.json', 'r', encoding='utf-8') as f:
    # with open('../comparison_experiment/ground_truth_directCC.json', 'r', encoding='utf-8') as f:
        ground_truth = json.load(f)
    
    # 加载扩展结果
    with open('./integrated_aux_0308.json', 'r', encoding='utf-8') as f:
        expansion_results = json.load(f)
    
    # 获取ground truth中的地址集合
    ground_truth_addresses = set(ground_truth['address_to_group'].keys())
    
    # 创建新的ground truth副本
    new_ground_truth = {
        "address_to_group": ground_truth['address_to_group'].copy(),
        "groups": ground_truth['groups'].copy()
    }
    
    # 处理每个扩展结果
    seed_to_expanded_nodes = expansion_results.get('seed_to_expanded_nodes', {})
    
    new_seeds_added = 0
    existing_seeds_updated = 0
    
    for seed_addr, expanded_addrs in seed_to_expanded_nodes.items():
        if seed_addr in ground_truth_addresses:
            # 种子地址在ground truth中存在
            # 找到该地址所属的组
            group_name = new_ground_truth['address_to_group'][seed_addr]
            
            # 将扩展的地址添加到该组中
            for addr in expanded_addrs:
                if addr not in new_ground_truth['groups'][group_name]:
                    new_ground_truth['groups'][group_name].append(addr)
                    new_ground_truth['address_to_group'][addr] = group_name
            
            existing_seeds_updated += 1
        else:
            # 种子地址不在ground truth中，需要创建新组
            print(f"New seed address found: {seed_addr}. Creating new group.")
            
            # 创建新组名（可以用种子地址命名）
            new_group_name = f"Expanded_{seed_addr}"
            
            # 创建新组，包含种子地址和扩展地址
            new_group_addresses = [seed_addr] + expanded_addrs
            
            # 更新映射关系
            new_ground_truth['groups'][new_group_name] = new_group_addresses
            for addr in new_group_addresses:
                new_ground_truth['address_to_group'][addr] = new_group_name
            
            new_seeds_added += 1
    
    # 保存更新后的ground truth
    output_file = './withAux_ground_truth_nonStrict_0308.json'
    # output_file = './withAux_ground_truth_strict.json'
    # output_file = './withAux_ground_truth_directCC.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(new_ground_truth, f, ensure_ascii=False, indent=2)
    
    # 获取融合后的总group数目
    total_groups = len(new_ground_truth['groups'])
    
    print(f"\nIntegration completed!")
    print(f"New seeds added: {new_seeds_added}")
    print(f"Existing seeds updated: {existing_seeds_updated}")
    print(f"Updated ground truth saved to: {output_file}")
    print(f"Total number of groups after integration: {total_groups}")

if __name__ == "__main__":
    integrate_expansion_to_ground_truth()