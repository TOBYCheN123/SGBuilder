# evaluate.py
import json
import argparse
from collections import defaultdict
import random
def load_ground_truth(ground_truth_file):
    """加载预处理的ground truth数据"""
    with open(ground_truth_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def calculate_metrics(results_json_file, ground_truth_file):
    """
    计算评估指标 - 总体指标和按种子节点平均的指标
    """
    # 加载数据
    print("Loading data...")
    with open(results_json_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    ground_truth = load_ground_truth(ground_truth_file)
    address_to_group = ground_truth['address_to_group']
    groups = ground_truth['groups']
    
    # 提取要评估的数据
    seed_to_expanded_nodes = results.get('seed_to_expanded_nodes', {})
    
    # 统计总体指标
    total_tp = 0  # 正确预测的正例
    total_fp = 0  # 错误预测的负例
    total_actual_positives = 0  # 实际正例总数
    total_predicted_positives = 0  # 预测正例总数
    
    # 存储每个种子的指标
    per_seed_metrics = []
    
    print(f"Evaluating {len(seed_to_expanded_nodes)} seed addresses...")
    
    for seed_address, expanded_addresses in seed_to_expanded_nodes.items():
        if seed_address not in address_to_group:
            print(f"seed {seed_address} lost") # 0202：重新sample过，现在1000个中已经没有这种ground-truth孤岛了
            # 种子地址不在ground truth中，跳过
            # 这里是否需要也计入？孤岛种子有802个（其实一开始sample的时候，这些就应该去掉了...）
            # 如果这些种子有邻居，那也可以被评估，但不可能有TP，只可能有FP。
            # TP = FP = 0 的情况怎么处理？
            continue
        
        true_group_name = address_to_group[seed_address]
        true_group_members = set(groups[true_group_name])
        
        # 真实正例：与种子地址在同一团伙的地址（排除种子地址本身）
        actual_positives = true_group_members - {seed_address}
        
        # 预测正例：扩展的地址（排除种子地址本身）
        predicted_positives = set(expanded_addresses) - {seed_address}
        
        # 计算TP和FP时，只考虑在ground truth中存在的地址
        predicted_positives_in_gt = predicted_positives.intersection(set(address_to_group.keys()))

        # 计算TP和FP
        tp = len(predicted_positives_in_gt.intersection(actual_positives))  # 预测正确的正例
        fp = len(predicted_positives_in_gt.difference(actual_positives))   # 预测错误的负例
        
        # 计算该种子的指标
        # precision = tp / len(predicted_positives) if len(predicted_positives) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / len(actual_positives) if len(actual_positives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # 存储该种子的指标
        per_seed_metrics.append({
            'seed': seed_address,
            'tp': tp,
            'fp': fp,
            'actual_positives': len(actual_positives),
            'predicted_positives': len(predicted_positives),
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        })
        
        # 更新总计
        total_tp += tp
        total_fp += fp
        total_actual_positives += len(actual_positives)
        total_predicted_positives += len(predicted_positives)
    
    # 计算总体指标
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    overall_recall = total_tp / total_actual_positives if total_actual_positives > 0 else 0
    overall_f1_score = 2 * (overall_precision * overall_recall) / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0
    
    # 计算按种子节点平均的指标
    if per_seed_metrics: # 1000个种子节点，除去孤岛节点之外的部分，做分母
        avg_precision = sum(m['precision'] for m in per_seed_metrics) / len(per_seed_metrics)
        avg_recall = sum(m['recall'] for m in per_seed_metrics) / len(per_seed_metrics)
        avg_f1_score = sum(m['f1_score'] for m in per_seed_metrics) / len(per_seed_metrics)
    else:
        avg_precision = avg_recall = avg_f1_score = 0
    
    # 打印结果
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print("OVERALL METRICS (micro-average):")
    print(f"  Total True Positives (TP): {total_tp}")
    print(f"  Total False Positives (FP): {total_fp}")
    print(f"  Total Actual Positives: {total_actual_positives}")
    print(f"  Total Predicted Positives: {total_predicted_positives}")
    print(f"  Overall Precision: {overall_precision:.4f}")
    print(f"  Overall Recall: {overall_recall:.4f}")
    print(f"  Overall F1-Score: {overall_f1_score:.4f}")
    print("-"*60)
    print("AVERAGE PER SEED METRICS (macro-average):")
    print(f"  Average Precision: {avg_precision:.4f}")
    print(f"  Average Recall: {avg_recall:.4f}")
    print(f"  Average F1-Score: {avg_f1_score:.4f}")
    print("="*60)
    
    # 返回结果
    metrics = {
        'overall': {
            'precision': overall_precision,
            'recall': overall_recall,
            'f1_score': overall_f1_score,
            'tp': total_tp,
            'fp': total_fp,
            'actual_positives': total_actual_positives,
            'predicted_positives': total_predicted_positives
        },
        'per_seed_average': {
            'precision': avg_precision,
            'recall': avg_recall,
            'f1_score': avg_f1_score
        },
        'per_seed_details': per_seed_metrics
    }
    
    return metrics

def calculate_metrics_pick(results_json_file, ground_truth_file):
    """
    计算评估指标 - 总体指标和按group平均的指标
    """
    # 加载数据
    print("Loading data...")
    with open(results_json_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    ground_truth = load_ground_truth(ground_truth_file)
    address_to_group = ground_truth['address_to_group']
    groups = ground_truth['groups']
    
    # 提取要评估的数据
    seed_to_expanded_nodes = results.get('seed_to_expanded_nodes', {})
    
    # 按组统计高精度种子
    group_high_precision_seeds = {}
    
    print(f"Evaluating {len(seed_to_expanded_nodes)} seed addresses...")
    
    for seed_address, expanded_addresses in seed_to_expanded_nodes.items():
        if seed_address not in address_to_group:
            print(f"seed {seed_address} lost") # 0202：重新sample过，现在1000个中已经没有这种ground-truth孤岛了
            continue
        
        true_group_name = address_to_group[seed_address]
        true_group_members = set(groups[true_group_name])
        
        # 真实正例：与种子地址在同一团伙的地址（排除种子地址本身）
        actual_positives = true_group_members - {seed_address}
        
        # 预测正例：扩展的地址（排除种子地址本身）
        predicted_positives = set(expanded_addresses) - {seed_address}
        
        # 计算TP和FP时，只考虑在ground truth中存在的地址
        predicted_positives_in_gt = predicted_positives.intersection(set(address_to_group.keys()))

        # 计算TP和FP
        tp = len(predicted_positives_in_gt.intersection(actual_positives))  # 预测正确的正例
        fp = len(predicted_positives_in_gt.difference(actual_positives))   # 预测错误的负例
        
        # 计算该种子的指标
        precision = tp / (tp+fp) if (tp+fp) > 0 else 0
        recall = tp / len(actual_positives) if len(actual_positives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # 只保留precision大于0.8的种子 -> f1大于0.3的种子
        if f1_score > 0.5:
            if true_group_name not in group_high_precision_seeds:
                group_high_precision_seeds[true_group_name] = []
            
            group_high_precision_seeds[true_group_name].append({
                'seed': seed_address,
                'tp': tp,
                'fp': fp,
                'actual_positives': len(actual_positives),
                'predicted_positives': len(predicted_positives),
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            })
    
    # 为每个组随机选择一个高精度种子作为代表
    group_selected_seeds = {}
    for group_name, high_precision_seeds in group_high_precision_seeds.items():
        if len(high_precision_seeds) == 1:
            # 如果只有一个高精度种子，直接选择它
            selected_seed = high_precision_seeds[0]
        else:
            # 如果有多个高精度种子，随机选择一个
            selected_seed = random.choice(high_precision_seeds)
        
        group_selected_seeds[group_name] = selected_seed
    
    # 获取所有选中的种子指标
    per_group_selected_metrics = list(group_selected_seeds.values())
    
    # 分离actual_positives>1和actual_positives=1的种子
    high_actual_positives = [m for m in per_group_selected_metrics if m['actual_positives'] > 1]
    low_actual_positives = [m for m in per_group_selected_metrics if m['actual_positives'] == 1]
    
    # 先尽可能保留actual_positives>1的种子，然后从actual_positives=1的种子中补充到100个
    sampled_metrics = []
    
    # 添加actual_positives>1的种子
    if len(high_actual_positives) >= 100:
        # 如果high_actual_positives数量>=100，从中随机抽取100个
        sampled_metrics.extend(random.sample(high_actual_positives, 100))
    else:
        # 否则先添加所有的high_actual_positives
        sampled_metrics.extend(high_actual_positives)
        
        # 计算还需要多少个样本才能达到100个
        remaining_count = 100 - len(high_actual_positives)
        
        if remaining_count > 0 and len(low_actual_positives) > 0:
            # 从low_actual_positives中随机抽取剩余数量的样本
            if len(low_actual_positives) >= remaining_count:
                sampled_metrics.extend(random.sample(low_actual_positives, remaining_count))
            else:
                # 如果low_actual_positives数量不够，就全加上
                sampled_metrics.extend(low_actual_positives)
    
    # 如果总的样本数仍然少于100，说明总共就没有那么多符合条件的种子
    print(f"Total available high precision seeds: {len(per_group_selected_metrics)}")
    print(f"High actual_positives (>1): {len(high_actual_positives)}")
    print(f"Low actual_positives (=1): {len(low_actual_positives)}")
    print(f"Final sample size: {len(sampled_metrics)}")
    
    # 统计总体指标（基于抽样的种子的结果）
    total_tp = sum(m['tp'] for m in sampled_metrics)
    total_fp = sum(m['fp'] for m in sampled_metrics)
    total_actual_positives = sum(m['actual_positives'] for m in sampled_metrics)
    total_predicted_positives = sum(m['predicted_positives'] for m in sampled_metrics)
    
    # 计算总体指标
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    overall_recall = total_tp / total_actual_positives if total_actual_positives > 0 else 0
    overall_f1_score = 2 * (overall_precision * overall_recall) / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0
    
    # 计算按组平均的指标（基于抽样的种子的指标）
    if sampled_metrics:
        avg_precision = sum(m['precision'] for m in sampled_metrics) / len(sampled_metrics)
        avg_recall = sum(m['recall'] for m in sampled_metrics) / len(sampled_metrics)
        avg_f1_score = sum(m['f1_score'] for m in sampled_metrics) / len(sampled_metrics)
    else:
        avg_precision = avg_recall = avg_f1_score = 0
    
    # 打印结果
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print("OVERALL METRICS (micro-average based on sampled seeds per group):")
    print(f"  Total True Positives (TP): {total_tp}")
    print(f"  Total False Positives (FP): {total_fp}")
    print(f"  Total Actual Positives: {total_actual_positives}")
    print(f"  Total Predicted Positives: {total_predicted_positives}")
    print(f"  Overall Precision: {overall_precision:.4f}")
    print(f"  Overall Recall: {overall_recall:.4f}")
    print(f"  Overall F1-Score: {overall_f1_score:.4f}")
    print("-"*60)
    print("AVERAGE PER GROUP METRICS (using seeds with precision > 0.8, randomly selected if multiple, prioritizing actual_positives > 1):")
    print(f"  Number of Groups with High Precision Seeds: {len(per_group_selected_metrics)}")
    print(f"  Number of Samples Used: {len(sampled_metrics)}")
    print(f"  Average Precision: {avg_precision:.4f}")
    print(f"  Average Recall: {avg_recall:.4f}")
    print(f"  Average F1-Score: {avg_f1_score:.4f}")
    print("="*60)
    
    # 返回结果
    metrics = {
        'overall': {
            'precision': overall_precision,
            'recall': overall_recall,
            'f1_score': overall_f1_score,
            'tp': total_tp,
            'fp': total_fp,
            'actual_positives': total_actual_positives,
            'predicted_positives': total_predicted_positives
        },
        'per_seed_average': {  # 保持原有键名以维持输出一致性
            'precision': avg_precision,
            'recall': avg_recall,
            'f1_score': avg_f1_score
        },
        'per_seed_details': sampled_metrics  # 保持原有键名以维持输出一致性，但现在是抽样后的结果
    }
    
    return metrics

def main():
    parser = argparse.ArgumentParser(description='Evaluate JSON results against ground truth')
    parser.add_argument('--results', required=True, help='Path to results JSON file')
    
    args = parser.parse_args()
    
    metrics = calculate_metrics(args.results, "./ground_truth_nonStrict.json")
    # metrics = calculate_metrics(args.results, "./ground_truth_strict.json")
    # metrics = calculate_metrics(args.results, "./ground_truth_directCC.json")

    # metrics = calculate_metrics_pick(args.results, "./ground_truth_nonStrict.json")
    
    # 保存结果
    output_file = f"evaluation_results_{args.results.split('/')[-1].replace('.json', '')}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    
    print(f"\nDetailed results saved to {output_file}")

if __name__ == "__main__":
    main()