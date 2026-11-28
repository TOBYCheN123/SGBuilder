import os as _sgbuilder_os
import json
import argparse
import random
import requests
from collections import defaultdict, Counter
import re
from typing import List, Dict, Tuple, Optional
import time
import math

# --- 配置 ---
# API_URL = "https://api.siliconflow.cn/v1/chat/completions"
# API_KEY = "REPLACE_WITH_API_KEY"  # 请替换为你的实际 API Key
API_URL = _sgbuilder_os.getenv("LLM_API_URL", "")
API_KEY = _sgbuilder_os.getenv("LLM_API_KEY", "")
# MODEL_NAME = "Qwen/Qwen3-8B"  # 请替换为实际可用的模型名称
MODEL_NAME = _sgbuilder_os.getenv("LLM_MODEL", 'gpt-5-ca')
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}
random.seed(42) # 保证每次抽样情况一致
EXPECTED_MAX_CATEGORIES = 100  # 👈 你认为合理的最大类别数，可调

# --- Prompt模板 ---
LABEL_ACCURACY_PROMPT = """Please analyze the following blockchain security alert and select the most appropriate classification category.

Alert content: {alert}

Available categories:
1. {positive_category}
2. {negative_category}

Please **ONLY answer with number 1 or 2**, indicating which category you choose."""

WORD_INTRUSION_PROMPT = """This is a blockchain security alert classification task. Five samples belong to the same category, and one sample belongs to a different category (intrusion sample).
Please identify which sample is the intrusion sample by its number (1-6).

Sample list:
{sample_list}

Please **ONLY answer with a single number (1-6)** indicating which sample you think is the intrusion sample."""

# --- 评估结果存储 ---
evaluation_results = {
    'regex_accuracy': 0.0,
    'label_accuracy': 0.0,
    'label_accuracy_details': [],
    'word_intrusion_accuracy': 0.0,
    'word_intrusion_details': []
}

def call_llm(messages, system_prompt="You are an expert in blockchain security and alert classification.", temperature=0.6):
    """调用 LLM API 的通用函数"""
    time.sleep(3)
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        # "temperature": temperature,
        # "enable_thinking": False
    }
    if system_prompt:
        # 将系统提示作为第一个消息插入
        payload["messages"].insert(0, {"role": "system", "content": system_prompt})

    try:
        response = requests.post(API_URL, json=payload, headers=HEADERS)
        response.raise_for_status()  # Raise an exception for bad status codes
        result = response.json()
        print(f"LLM Response: {result}")  # 调试用
        return result['choices'][0]['message']['content']
    except requests.exceptions.RequestException as e:
        print(f"[Retrying] Error calling LLM API: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Response content: {e.response.text}")
        return call_llm(messages)
    except (KeyError, IndexError) as e:
        print(f"[Retrying] Error parsing LLM response: {e}")
        print(f"Response content: {response.text if 'response' in locals() else 'No response'}")
        return call_llm(messages)

def load_data(file_path):
    """加载JSON数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def regex_based_evaluation(data):
    """基于正则的评估：判断category是否包含在alert中（无视大小写）"""
    correct_count = 0
    total_count = len(data)
    
    for item in data:
        alert = item.get('alert', '')
        category = item.get('category', '')
        
        # 无视大小写的检查
        if re.search(re.escape(category), alert, re.IGNORECASE):
            correct_count += 1
        else:
            # 也可以检查去除空格后的包含关系
            alert_clean = re.sub(r'\s+', '', alert.lower())
            category_clean = re.sub(r'\s+', '', category.lower())
            if category_clean in alert_clean:
                correct_count += 1
    
    accuracy = correct_count / total_count if total_count > 0 else 0
    evaluation_results['regex_accuracy'] = accuracy
    print(f"基于正则的准确率: {accuracy:.4f} ({correct_count}/{total_count})")
    return accuracy

def label_accuracy_evaluation(data, sample_size=100):
    """Label Accuracy评估：使用LLM判断分类是否正确"""
    # 获取所有唯一的category
    all_categories = list(set(item.get('category', '') for item in data))
    actual_category_count = len(all_categories)
    if actual_category_count < 2:
        print("类别数少于2，无法进行Label Accuracy评估")
        return 0.0
    
    # 随机抽取样本
    sample_data = random.sample(data, min(sample_size, len(data)))
    
    correct_count = 0
    total_processed = 0
    details = []
    
    for i, item in enumerate(sample_data):
        original_category = item.get('category', '')
        alert = item.get('alert', '')
        
        # 随机选择一个其他category作为负样本
        negative_categories = [cat for cat in all_categories if cat != original_category]
        if not negative_categories:
            continue
            
        negative_category = random.choice(negative_categories)
        
        # 构造LLM提示
        prompt = LABEL_ACCURACY_PROMPT.format(
            alert=alert,
            positive_category=original_category,
            negative_category=negative_category
        )

        messages = [{"role": "user", "content": prompt}]
        response = call_llm(messages, temperature=0.1)
        
        detail = {
            'index': i,
            'alert': alert[:100] + '...' if len(alert) > 100 else alert,
            'positive_category': original_category,
            'negative_category': negative_category,
            'llm_response': response,
            'is_correct': False
        }
        
        if response:
            # 解析响应
            response = response.strip()
            if '1' in response:
                correct_count += 1
                detail['is_correct'] = True
            elif '2' in response:
                detail['is_correct'] = False
            total_processed += 1
            
        details.append(detail)
    
    raw_accuracy = correct_count / total_processed if total_processed > 0 else 0

    # --- 🌟 新增：基于类别总数的惩罚因子 ---
    penalty_factor = max(1.0, math.log(actual_category_count) / math.log(EXPECTED_MAX_CATEGORIES))
    adjusted_accuracy = raw_accuracy / penalty_factor
    # ---

    evaluation_results['label_accuracy'] = raw_accuracy
    evaluation_results['label_accuracy_adjusted'] = adjusted_accuracy
    evaluation_results['label_accuracy_details'] = details
    evaluation_results['actual_category_count'] = actual_category_count  # 全局共享
    evaluation_results['category_penalty_factor'] = penalty_factor       # 全局共享
    
    print(f"Label Accuracy (原始): {raw_accuracy:.4f} ({correct_count}/{total_processed})")
    print(f"Label Accuracy (调整后, {actual_category_count}类 → penalty={penalty_factor:.2f}): {adjusted_accuracy:.4f}")
    return adjusted_accuracy

def word_intrusion_evaluation(data, rounds_per_category=5):
    """Word Intrusion评估：使用LLM检测入侵样本"""
    # 统计所有可能的category
    category_to_items = defaultdict(list)
    for item in data:
        category = item.get('category', '')
        if category:
            category_to_items[category].append(item)
    
    # 过滤掉样本数少于5的类别
    valid_categories = {cat: items for cat, items in category_to_items.items() if len(items) >= 5}
    
    if len(valid_categories) < 2:
        print("有效类别数少于2，无法进行Word Intrusion评估")
        return 0.0
    
    detected_count = 0
    total_rounds = 0
    details = []
    
    for category, positive_items in valid_categories.items():
        # 获取其他类别的样本作为负样本候选
        other_categories = [cat for cat in valid_categories.keys() if cat != category]
        
        for round_num in range(rounds_per_category):
            if len(positive_items) < 5:
                continue
                
            # 随机抽取5个正样本
            selected_positive = random.sample(positive_items, 5)
            
            # 随机选择一个其他类别并抽取一个负样本
            if not other_categories:
                continue
                
            negative_category = random.choice(other_categories)
            negative_items = valid_categories[negative_category]
            negative_sample = random.choice(negative_items)
            
            # 构造LLM提示
            all_samples = selected_positive + [negative_sample]
            # 随机打乱顺序
            random.shuffle(all_samples)
            
            sample_texts = []
            for i, sample in enumerate(all_samples):
                sample_texts.append(f"{i+1}. {sample.get('alert', '')}")
            
            sample_list_str = '\n'.join(sample_texts)
            prompt = WORD_INTRUSION_PROMPT.format(sample_list=sample_list_str)

            messages = [{"role": "user", "content": prompt}]
            response = call_llm(messages, temperature=0.1)
            
            detail = {
                'category': category,
                'negative_category': negative_category,
                'round': round_num,
                'samples_count': len(all_samples),
                'llm_response': response,
                'is_detected': False
            }
            
            if response:
                try:
                    # 找到负样本在打乱后的列表中的位置
                    shuffled_index = all_samples.index(negative_sample)
                    expected_answer = str(shuffled_index + 1)
                    
                    response = response.strip()
                    detail['expected_answer'] = expected_answer
                    detail['actual_answer'] = response
                    
                    # if response == expected_answer:
                    if expected_answer in response:
                        detected_count += 1
                        detail['is_detected'] = True
                    total_rounds += 1
                except ValueError:
                    # 如果无法解析响应，跳过
                    detail['error'] = 'Failed to parse response'
            
            details.append(detail)
    
    raw_accuracy = detected_count / total_rounds if total_rounds > 0 else 0

    # --- 🌟 新增：复用全局 category_penalty_factor（由 label_accuracy_evaluation 计算）---
    # 如果 label_accuracy 没先运行，我们在这里计算一次
    if 'category_penalty_factor' not in evaluation_results:
        actual_category_count = len(category_to_items)
        penalty_factor = max(1.0, math.log(actual_category_count) / math.log(EXPECTED_MAX_CATEGORIES))
        evaluation_results['actual_category_count'] = actual_category_count
        evaluation_results['category_penalty_factor'] = penalty_factor
    else:
        penalty_factor = evaluation_results['category_penalty_factor']

    adjusted_accuracy = raw_accuracy / penalty_factor
    # ---

    evaluation_results['word_intrusion_accuracy'] = raw_accuracy
    evaluation_results['word_intrusion_adjusted'] = adjusted_accuracy
    evaluation_results['word_intrusion_details'] = details

    print(f"Word Intrusion Accuracy (原始): {raw_accuracy:.4f} ({detected_count}/{total_rounds})")
    print(f"Word Intrusion Accuracy (调整后, penalty={penalty_factor:.2f}): {adjusted_accuracy:.4f}")
    return adjusted_accuracy

def save_results(output_file):
    """保存评估结果到文件"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(evaluation_results, f, ensure_ascii=False, indent=2)
    print(f"评估结果已保存到: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='评估分类效果')
    parser.add_argument('input_file', help='输入的JSON文件路径')
    parser.add_argument('--output-file', default='evaluation_results.json', help='输出结果文件路径')
    parser.add_argument('--label-sample-size', type=int, default=100, help='Label Accuracy评估的样本大小')
    parser.add_argument('--intrusion-rounds', type=int, default=5, help='每个类别的Word Intrusion评估轮数')
    
    args = parser.parse_args()
    
    # 加载数据
    print("加载数据...")
    data = load_data(args.input_file)
    print(f"共加载 {len(data)} 条数据")
    
    # 执行各项评估
    print("\n=== 基于正则的评估 ===")
    regex_acc = regex_based_evaluation(data)
    
    print("\n=== Label Accuracy评估 ===")
    label_acc = label_accuracy_evaluation(data, args.label_sample_size)
    
    print("\n=== Word Intrusion评估 ===")
    # intrusion_acc = word_intrusion_evaluation(data, args.intrusion_rounds)
    
    # 输出汇总结果
    print("\n=== 评估结果汇总 ===")
    print(f"基于正则的准确率: {regex_acc:.4f}")
    print(f"Label Accuracy: {label_acc:.4f}")
    # print(f"Word Intrusion Accuracy: {intrusion_acc:.4f}")
    
    # 保存结果
    save_results(args.output_file)

    # 👇 新增：类别健康度提示
    cat_count = evaluation_results.get('actual_category_count', 0)
    penalty = evaluation_results.get('category_penalty_factor', 1.0)
    print(f"\n📊 分类系统健康度提示:")
    print(f"   总类别数: {cat_count}")
    print(f"   类别惩罚因子: {penalty:.2f}")
    if cat_count > 2 * EXPECTED_MAX_CATEGORIES:
        print(f"   ⚠️  警告：类别严重过细（>{2*EXPECTED_MAX_CATEGORIES}）！评估分数已打折。")
    elif cat_count > EXPECTED_MAX_CATEGORIES:
        print(f"   ℹ️  提示：类别数偏多（>{EXPECTED_MAX_CATEGORIES}），建议合并相似类。")
    else:
        print(f"   ✅ 类别数量在合理范围内。")

if __name__ == "__main__":
    main()