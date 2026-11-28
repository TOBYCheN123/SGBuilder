import os as _sgbuilder_os
import requests
import json
import time
import random
from collections import defaultdict

# --- 配置 ---
# API_URL = "https://api.siliconflow.cn/v1/chat/completions"
# API_KEY = "REPLACE_WITH_API_KEY"
# HEADERS = {
#     "Authorization": f"Bearer {API_KEY}",
#     "Content-Type": "application/json"
# }
# MODEL_NAME = "Qwen/Qwen3-32B"

API_URL = _sgbuilder_os.getenv("LLM_API_URL", "")
API_KEY = _sgbuilder_os.getenv("LLM_API_KEY", "")
MODEL_NAME = _sgbuilder_os.getenv("LLM_MODEL", 'deepseek-v3')
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

# --- Prompt 模板 ---

prompt1 = """
# Instruction
## Context
- **Goal**: Summarize the input text for the given use case.
- **Data**: Your input data is a conversation history between a User and an AI agent.
- **Use case**: {use_case}

# Data
{input_text}

# Questions
## Q1. Provide a summary of the input text **in {summary_length} words or less** for the use case.

Tips
- The summary will represent the input data for clustering in the next step.- Be concise and clear. Do not add phrases like "This is the summary of the data..." or "Summarized text: ...".
- Within {summary_length} words, include the relevant information for the use case in the summary as much as possible.
- Do not include any line breaks in the summary.
- Provide your answer in **English** only.

## Q2. Explain how you wrote the summary **in {explanation_length} words or less**.

## Provide your answers between the tags: <summary>your answer to Q1</summary>, <explanation>your answer to Q2</explanation>.

# Output
"""

prompt2 = """
# Instruction
## Context
- **Goal**: Your goal is to cluster the input data into meaningful categories for the given use case.
- **Data**: The input data will be a markdown table with summaries for a list of human-AI conversations, including the following columns:
    - **id**: conversation index.
    - **text**: conversation summary.
- **Use case**: {use_case}

## Requirements
### Format
- Output clusters as a **markdown table** with each row as a category, with the
following columns:
    - **id**: category index starting from 1 in an incremental manner.
    - **name**: category name should be **within {cluster_name_length} words**.It can be either *verb phrase* or *noun phrase*, whichever is more appropriate.
    - **description**: category description should be **within {cluster_description_length} words**.
Here is an example of your output:
```markdown
|id|name|description|
|-|-|-|
|category id|category name|category description|
```
- Total number of categories should be **no more than {max_num_clusters}**.
- Output table should be in **English** only.
### Quality
- **No overlap or contradiction** among the categories.
- **Name** is a concise and clear label for the category. Use only phrases that are specific to each category and avoid those that are common to all categories.
- **Description** differentiates one category from another.-**Name** and **description** can **accurately** and **consistently** classify new data points **without ambiguity**.
- **Name** and **description** are *consistent with each other*.
- Output clusters match the data as closely as possible, without missing important categories or adding unnecessary ones.
- Output clusters serve the given use case well.
- Output clusters should be specific and meaningful. Do not invent categories that are not in the data.

# Data
{data_table}
# Questions
## Q1. Please generate a cluster table from the input data that meets the requirements.
Tips
- The cluster table should be a **flat list** of **mutually exclusive** categories. Sort them based on their semantic relatedness.
- You can have *fewer than {max_num_clusters} categories* in the cluster table, but **do not exceed the limit.**
- Be **specific** about each category. **Do not include vague categories** such as "Other", "General", "Unclear", "Miscellaneous" or "Undefined" in the cluster table.- You can ignore low quality or ambiguous data points.

## Q2. Why did you cluster the data the way you did? Explain your reasoning ** within {explanation_length} words**.

## Provide your answers between the tags: <cluster_table>your generated cluster table with no more than {max_num_clusters} categories</cluster_table>, <explanation>explanation of your reasoning process within {explanation_length} words</explanation>.

# Output
"""

prompt3 = """
# Instruction
## Context
- **Goal**: You goal is to review the given reference table based on the input data for the specified use case, then update the reference table if needed.
    - You will be given a reference cluster table, which is built on existing data. The reference table will be used to classify new data points.
    - You will compare the input data with the reference table, output a rating score of the quality of the reference table, suggest potential edits, and update the reference table if needed.
- **Reference cluster table**: The input cluster table is a markdown table with each row as a category, with the following columns:
    - **id**: category index.
    - **name**: category name.
    - **description**: category description used to classify data points.
- **Data**: The input data will be a markdown table with summaries for a list of human-AI conversations, including the following columns:
    - **id**: conversation index.
    - **text**: conversation summary.
- **Use case**: {use_case}

## Requirements
### Format
- Output clusters as a **markdown table** with each row as a category, with the
following columns:
    - **id**: category index starting from 1 in an incremental manner.
    - **name**: category name should be **within {cluster_name_length} words**.It can be either *verb phrase* or *noun phrase*, whichever is more appropriate.
    - **description**: category description should be **within {cluster_description_length} words**.
Here is an example of your output:
```markdown
|id|name|description|
|-|-|-|
|category id|category name|category description|
```
- Total number of categories should be **no more than {max_num_clusters}**.
- Output table should be in **English** only.
### Quality
- **No overlap or contradiction** among the categories.
- **Name** is a concise and clear label for the category. Use only phrases that are specific to each category and avoid those that are common to all categories.
- **Description** differentiates one category from another.-**Name** and **description** can **accurately** and **consistently** classify new data points **without ambiguity**.
- **Name** and **description** are *consistent with each other*.
- Output clusters match the data as closely as possible, without missing important categories or adding unnecessary ones.
- Output clusters serve the given use case well.
- Output clusters should be specific and meaningful. Do not invent categories that are not in the data.

# Reference cluster table
{cluster_table}

# Data
{data_table}

# Questions
## Q1: Review the given reference table and the input data and provide a rating score of the reference table. The rating score should be an integer between 0 and 100, higher rating score means better quality. You should consider the following factors when rating the reference cluster table:
- **Intrinstic quality**:
    - 1) if the cluster table meets the *Requirements* section, with clear and consistent category names and descriptions, and no overlap or contradiction among the categories;
    - 2) if the categories in the cluster table are relevant to the the given use case;
    - 3) if the cluster table includes any vague categories such as "Other", "General", "Unclear", "Miscellaneous" or "Undefined".
- **Extrinstic quality**:
    - 1) if the cluster table can accurately and consistently classify the input data without ambiguity;
    - 2) if there are missing categories in the cluster table but appear in theinput data;
    - 3) if there are unnecessary categories in the cluster table that do not appear in the input data.

## Q2: Explain your rating score in Q1 **within {explanation_length} words**.

## Q3: Based on your review, decide if you need to edit the reference table to improve its quality. If yes, suggest potential edits **within {suggestion_length} words**. If no, please output "N/A".
Tips:
- You can edit the category name, description, or remove a category. You can also merge or add new categories if needed. Your edits should meet the *Requirements* section.
- The cluster table should be a **flat list** of **mutually exclusive** categories. Sort them based on their semantic relatedness.
- You can have *fewer than {max_num_clusters} categories* in the cluster table, but **do not exceed the limit.**
- Be **specific** about each category. **Do not include vague categories** such as "Other", "General", "Unclear", "Miscellaneous" or "Undefined" in the cluster table.
- You can ignore low quality or ambiguous data points.

## Q4: If you decide to edit the reference table, please provide your updated reference table. If you decide not to edit the reference table, please output the original reference table.

## Provide your answers between the tags: <rating>your answer to Q1 between 0 and 100</rating>, <explanation>your answer to Q2 within {explanation_length} words</explanation>, <suggestion>your answer to Q3 within {suggestion_length} words</suggestion>, <cluster_table>your answer to Q4 in markdown table format with no more than {max_num_clusters} categories</cluster_table>.

# Output
"""

prompt4 = """
# Instruction
## Context
- **Goal**: You goal is to review the given reference table based on the requirements and the specified use case, then update the reference table if needed.
    - You will be given a reference cluster table, which is built on existing data. The reference table will be used to classify new data points.
    - You will compare the reference table with the given requirements, output a rating score of the quality of the reference table, suggest potential edits, and update the reference table if needed.
- **Reference cluster table**: The input cluster table is a markdown table with each row as a category, with the following columns:
    - **id**: category index.
    - **name**: category name.
    - **description**: category description used to classify data points.
- **Use case**: {use_case}

## Requirements
### Format
- Output clusters as a **markdown table** with each row as a category, with the
following columns:
    - **id**: category index starting from 1 in an incremental manner.
    - **name**: category name should be **within {cluster_name_length} words**.It can be either *verb phrase* or *noun phrase*, whichever is more appropriate.
    - **description**: category description should be **within {cluster_description_length} words**.
Here is an example of your output:
```markdown
|id|name|description|
|-|-|-|
|category id|category name|category description|
```
- Total number of categories should be **no more than {max_num_clusters}**.
- Output table should be in **English** only.
### Quality
- **No overlap or contradiction** among the categories.
- **Name** is a concise and clear label for the category. Use only phrases that are specific to each category and avoid those that are common to all categories.
- **Description** differentiates one category from another.-**Name** and **description** can **accurately** and **consistently** classify new data points **without ambiguity**.
- **Name** and **description** are *consistent with each other*.
- Output clusters match the data as closely as possible, without missing important categories or adding unnecessary ones.
- Output clusters serve the given use case well.
- Output clusters should be specific and meaningful. Do not invent categories that are not in the data.

# Reference cluster table
{cluster_table}

# Questions
## Q1: Review the given reference table and provide a rating score. The rating score should be an integer between 0 and 100, higher rating score means better quality. You should consider the following factors when rating the reference cluster table:
- **Intrinstic quality**:
    - 1) if the cluster table meets the *Requirements* section, with clear and consistent category names and descriptions, and no overlap or contradiction among the categories;
    - 2) if the categories in the cluster table are relevant to the the given use case;
    - 3) if the cluster table includes any vague categories such as "Other", "General", "Unclear", "Miscellaneous" or "Undefined".

## Q2: Explain your rating score in Q1 **within {explanation_length} words**.

## Q3: Based on your review, decide if you need to edit the reference table to improve its quality. If yes, suggest potential edits **within {suggestion_length} words**. If no, please output "N/A".
Tips:
- You can edit the category name, description, or remove a category. You can also merge or add new categories if needed. Your edits should meet the *Requirements* section.
- The cluster table should be a **flat list** of **mutually exclusive** categories. Sort them based on their semantic relatedness.
- You can have *fewer than {max_num_clusters} categories* in the cluster table, but **do not exceed the limit.**
- Be **specific** about each category. **Do not include vague categories** such as "Other", "General", "Unclear", "Miscellaneous" or "Undefined" in the cluster table.
- You can ignore low quality or ambiguous data points.

## Q4: If you decide to edit the reference table, please provide your updated reference table. If you decide not to edit the reference table, please output the original reference table.

## Provide your answers between the tags: <rating>your answer to Q1 between 0 and 100</rating>, <explanation>your answer to Q2 within {explanation_length} words</explanation>, <suggestion>your answer to Q3 within {suggestion_length} words</suggestion>, <cluster_table>your answer to Q4 in markdown table format with no more than {max_num_clusters} categories</cluster_table>.

# Output
"""

prompt5 = """
# Instruction
## Context
- **Goal**: Your goal is to classify the input data using the provided reference table.
- **Reference table**: The input reference table is a markdown table with each row as a category, with the following columns:
    - **id**: category index.
    - **name**: category name.
    - **description**: category description used to classify data points.
- **Data**: Your input data is a conversation history between a User and an AI agent.

# Reference table
{cluster_table}

# Data
{input_text}

# Questions
## Please classify the input data using the reference table. Your output should include the following information:
- **category-id**: **id** of a category in the reference table; if unable to classify using the reference table, please output "-1".
- **category-name**: **name** of a category in the reference table that corresponds to the **category-id**; if unable to classify using the reference table, please output "Undefined".
- **explanation**: a short explanation of why you think the input data belongs to the category or you cannot classify the data into any of the given categories. You explanation should be within {explanation_length} words.
Tips
- You should only output the **primary** category for the input data. If it can be classified into multiple categories, please output **the most relevant category**.
- Your output should be in *English* only.

## Please provide your answers between the tags: <category-id>your identified category id</category-id>, <category-name>your identified category name</category-name>, <explanation>your explanation</explanation>.

# Output
"""

# --- 辅助函数 ---

def call_llm(prompt, system_prompt="You are an expert in blockchain security and phishing detection.", model=MODEL_NAME, max_tokens=4096, temperature=0.6):
    """调用 LLM API"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        # "temperature": temperature,
        # "max_tokens": max_tokens,
        # "enable_thinking": False
    }
    try:
        # 添加简单的重试机制
        for _ in range(3):
            response = requests.post(API_URL, json=payload, headers=HEADERS)
            if response.status_code == 200:
                return response.json()['choices'][0]['message']['content']
            else:
                print(f"API Error ({response.status_code}): {response.text}")
                time.sleep(2 ** _) # 指数退避
        return None
    except Exception as e:
        print(f"Request failed: {e}")
        return None

def load_alerts(filepath, sample_size=None):
    """从文件加载警报数据"""
    with open(filepath, 'r', encoding='utf-8') as f:
        alerts = [line.strip() for line in f.readlines()]
    if sample_size and sample_size < len(alerts):
        # 为了复现性，可以固定随机种子，或者直接取前N个
        # random.seed(42) 
        # alerts = random.sample(alerts, sample_size)
        alerts = alerts[:sample_size] # 简单取前N个作为样本
    print(f"Loaded {len(alerts)} alerts.")
    return alerts

# --- TnT-LLM Phase 1: Taxonomy Generation ---

def phase1_taxonomy_generation(alerts_sample):
    """
    执行 TnT-LLM 的第一阶段：生成标签分类法。
    遵循论文的多阶段推理方法。
    """
    print("--- Starting Phase 1: Taxonomy Generation ---")
    
    # --- Stage 1: Summarization ---
    print("Stage 1: Summarizing alerts...")
    summaries = []
    for i, alert in enumerate(alerts_sample):
        # 根据论文，为每个文本生成摘要
        # 这里模拟对话历史，因为原始prompt是为对话设计的
        # 我们可以将警报视为AI的单轮回复
        simulated_conversation = f"User: \nAI: {alert}"
        
        # 使用 Prompt 1 进行摘要
        # 定义摘要参数
        use_case = "Understand and categorize different types of phishing alerts based on their descriptions."
        summary_length = 20
        explanation_length = 50
        
        # 构建 Prompt 1 的内容
        p1_content = prompt1.format(
            use_case=use_case,
            input_text=simulated_conversation,
            summary_length=summary_length,
            explanation_length=explanation_length
        )
        
        summary_response = call_llm(p1_content)
        if summary_response:
            try:
                # 解析 LLM 的输出，提取 <summary> 标签内的内容
                start_tag = "<summary>"
                end_tag = "</summary>"
                start_idx = summary_response.find(start_tag) + len(start_tag)
                end_idx = summary_response.find(end_tag)
                summary_text = summary_response[start_idx:end_idx].strip()
                summaries.append({"id": i+1, "text": summary_text})
                print(f"  Summarized alert {i+1}/{len(alerts_sample)}")
            except Exception as e:
                print(f"  Error parsing summary for alert {i+1}: {e}. Using original alert.")
                summaries.append({"id": i+1, "text": alert[:100] + "..."}) # Fallback
        else:
            print(f"  Failed to summarize alert {i+1}. Using original alert.")
            summaries.append({"id": i+1, "text": alert[:100] + "..."}) # Fallback
        # 添加延迟以避免API速率限制
        time.sleep(0.5) 

    # 准备 Stage 2 的输入数据 (Markdown表格)
    data_table_lines = ["|id|text|", "|-|-|"]
    for item in summaries:
        # 转义管道符，防止破坏markdown表格
        escaped_text = item['text'].replace("|", "\\|")
        data_table_lines.append(f"|{item['id']}|{escaped_text}|")
    data_table = "\n".join(data_table_lines)

    # --- Stage 2: Taxonomy Creation, Update, and Review ---
    print("Stage 2: Creating and refining taxonomy...")
    
    # 定义分类法生成参数
    cluster_name_length = 5
    cluster_description_length = 20
    max_num_clusters = 10 # 可根据需要调整
    explanation_length = 100
    suggestion_length = 100

    # 将数据分成小批次 (模拟SGD minibatch)
    batch_size = 50 # 可根据API token限制调整
    batches = [summaries[i:i + batch_size] for i in range(0, len(summaries), batch_size)]
    
    final_taxonomy = None

    # Initial Generation (Prompt 2)
    if batches:
        print("  Initial Taxonomy Generation...")
        first_batch = batches[0]
        first_batch_table_lines = ["|id|text|", "|-|-|"]
        for item in first_batch:
            escaped_text = item['text'].replace("|", "\\|")
            first_batch_table_lines.append(f"|{item['id']}|{escaped_text}|")
        first_batch_table = "\n".join(first_batch_table_lines)
        
        p2_content = prompt2.format(
            use_case=use_case,
            data_table=first_batch_table,
            cluster_name_length=cluster_name_length,
            cluster_description_length=cluster_description_length,
            max_num_clusters=max_num_clusters,
            explanation_length=explanation_length
        )
        
        initial_tax_response = call_llm(p2_content)
        if initial_tax_response:
            try:
                start_tag = "<cluster_table>"
                end_tag = "</cluster_table>"
                start_idx = initial_tax_response.find(start_tag) + len(start_tag)
                end_idx = initial_tax_response.find(end_tag)
                cluster_table_text = initial_tax_response[start_idx:end_idx].strip()
                final_taxonomy = cluster_table_text
                print("  Initial taxonomy created.")
            except Exception as e:
                print(f"  Error parsing initial taxonomy: {e}")
                return None
        else:
            print("  Failed to create initial taxonomy.")
            return None
        time.sleep(1) # 延迟

    # Iterative Update (Prompt 3)
    # 论文建议多次迭代更新，这里简化为对剩余批次进行一次更新
    for i in range(1, len(batches)):
        print(f"  Updating Taxonomy with batch {i+1}/{len(batches)}...")
        current_batch = batches[i]
        current_batch_table_lines = ["|id|text|", "|-|-|"]
        for item in current_batch:
            escaped_text = item['text'].replace("|", "\\|")
            current_batch_table_lines.append(f"|{item['id']}|{escaped_text}|")
        current_batch_table = "\n".join(current_batch_table_lines)

        p3_content = prompt3.format(
            use_case=use_case,
            cluster_table=final_taxonomy,
            data_table=current_batch_table,
            cluster_name_length=cluster_name_length,
            cluster_description_length=cluster_description_length,
            max_num_clusters=max_num_clusters,
            explanation_length=explanation_length,
            suggestion_length=suggestion_length
        )
        
        update_tax_response = call_llm(p3_content)
        if update_tax_response:
            try:
                start_tag = "<cluster_table>"
                end_tag = "</cluster_table>"
                start_idx = update_tax_response.find(start_tag) + len(start_tag)
                end_idx = update_tax_response.find(end_tag)
                updated_cluster_table_text = update_tax_response[start_idx:end_idx].strip()
                final_taxonomy = updated_cluster_table_text
                print(f"  Taxonomy updated with batch {i+1}.")
            except Exception as e:
                print(f"  Error parsing updated taxonomy from batch {i+1}: {e}. Keeping previous version.")
        else:
            print(f"  Failed to update taxonomy with batch {i+1}. Keeping previous version.")
        time.sleep(1) # 延迟

    # Final Review (Prompt 4) - 可选，但为了完整性可以加上
    # 注意：Prompt 4 的输入与 Prompt 3 略有不同（没有 data_table），只检查内在质量
    print("  Final Review of Taxonomy...")
    p4_content = prompt4.format(
        use_case=use_case,
        cluster_table=final_taxonomy,
        cluster_name_length=cluster_name_length,
        cluster_description_length=cluster_description_length,
        max_num_clusters=max_num_clusters,
        explanation_length=explanation_length,
        suggestion_length=suggestion_length
    )
    
    review_tax_response = call_llm(p4_content)
    if review_tax_response:
        try:
            start_tag = "<cluster_table>"
            end_tag = "</cluster_table>"
            start_idx = review_tax_response.find(start_tag) + len(start_tag)
            end_idx = review_tax_response.find(end_tag)
            reviewed_cluster_table_text = review_tax_response[start_idx:end_idx].strip()
            final_taxonomy = reviewed_cluster_table_text
            print("  Taxonomy reviewed and finalized.")
        except Exception as e:
            print(f"  Error parsing reviewed taxonomy: {e}. Using previous version.")
    else:
        print("  Failed to review taxonomy. Using previous version.")

    print("--- Phase 1 Completed ---")
    return final_taxonomy

# --- TnT-LLM Phase 2: LLM-Augmented Text Classification ---

def phase2_classification(alerts_to_classify, taxonomy):
    """
    执行 TnT-LLM 的第二阶段：使用生成的分类法对文本进行分类。
    """
    print("--- Starting Phase 2: Text Classification ---")
    
    classified_results = []
    explanation_length = 100

    for i, alert in enumerate(alerts_to_classify):
        # 同样模拟对话历史
        simulated_conversation = f"User: \nAI: {alert}"
        
        # 使用 Prompt 5 进行分类
        p5_content = prompt5.format(
            cluster_table=taxonomy,
            input_text=simulated_conversation,
            explanation_length=explanation_length
        )
        
        classification_response = call_llm(p5_content)
        if classification_response:
            try:
                # 解析 LLM 的输出，提取 <category-id>, <category-name>, <explanation>
                cat_id_start = "<category-id>"
                cat_id_end = "</category-id>"
                cat_name_start = "<category-name>"
                cat_name_end = "</category-name>"
                exp_start = "<explanation>"
                exp_end = "</explanation>"
                
                cat_id = classification_response.split(cat_id_start)[1].split(cat_id_end)[0].strip()
                cat_name = classification_response.split(cat_name_start)[1].split(cat_name_end)[0].strip()
                explanation = classification_response.split(exp_start)[1].split(exp_end)[0].strip()
                
                classified_results.append({
                    "original_alert": alert,
                    "category_id": cat_id,
                    "category_name": cat_name,
                    "explanation": explanation
                })
                print(f"  Classified alert {i+1}/{len(alerts_to_classify)}")
            except Exception as e:
                print(f"  Error parsing classification for alert {i+1}: {e}")
                classified_results.append({
                    "original_alert": alert,
                    "category_id": "-1",
                    "category_name": "Undefined",
                    "explanation": "Failed to parse LLM response."
                })
        else:
            print(f"  Failed to classify alert {i+1}")
            classified_results.append({
                "original_alert": alert,
                "category_id": "-1",
                "category_name": "Undefined",
                "explanation": "LLM call failed."
            })
        # 添加延迟
        time.sleep(0.5) 
        
    print("--- Phase 2 Completed ---")
    return classified_results

# --- 主执行逻辑 ---

def main():
    # 1. 加载数据
    # 假设 output.txt 在当前目录下
    # 为了效率，先对数据进行采样。Phase 1 用小样本，Phase 2 用稍大样本
    alerts_all = load_alerts("alerts.txt")
    random.shuffle(alerts_all)
    
    # 采样用于 Phase 1 (Taxonomy Generation) 的数据
    # TnT-LLM 论文建议使用 "small-to-medium" 代表性样本
    sample_size_phase1 = min(500, len(alerts_all)) 
    alerts_sample_phase1 = alerts_all[:sample_size_phase1] # 简单取前N个
    # alerts_sample_phase1 = alerts_all
    
    # 采样用于 Phase 2 (Classification) 的数据
    # sample_size_phase2 = min(500, len(alerts_all)) # 可以比 Phase 1 大
    alerts_sample_phase2 = alerts_all

    # 2. 执行 Phase 1: 生成分类法
    taxonomy = phase1_taxonomy_generation(alerts_sample_phase1)
    
    if not taxonomy:
        print("Taxonomy generation failed. Exiting.")
        return

    print("\n--- Generated Taxonomy ---")
    print(taxonomy)
    print("--- End of Taxonomy ---\n")

    # 3. 执行 Phase 2: 使用分类法进行分类
    results = phase2_classification(alerts_sample_phase2, taxonomy)

    # 4. 输出或分析结果
    print("\n--- Classification Results (Sample) ---")
    # 打印前10个结果作为示例
    for res in results[:10]:
        print(f"Alert: {res['original_alert'][:50]}...")
        print(f"  -> Category ID: {res['category_id']}, Name: {res['category_name']}")
        print(f"  -> Explanation: {res['explanation']}\n")
        
    # 可以将完整结果保存到文件
    with open("TnT-LLM_dsv3.json", "w", encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print("Full results saved to 'TnT-LLM_dsv3.json'")

    # 简单的统计分析
    category_counts = defaultdict(int)
    for res in results:
        category_counts[res['category_name']] += 1
        
    print("--- Category Distribution ---")
    for cat, count in sorted(category_counts.items(), key=lambda item: item[1], reverse=True):
        print(f"  {cat}: {count}")

if __name__ == "__main__":
    main()