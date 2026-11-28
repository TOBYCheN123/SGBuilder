import os
import requests
from config import API_URL, API_KEY, MODEL_NAME

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}
INPUT_FILE_PATH = "./misc/alerts.txt"
OUTPUT_FILE_PATH = "PhishCatLLM_dsv3.json" # 保存最终结果

# Parameters
N = 20  # Batch size
k = 4   # Number of sliding rounds
step = N // k  # Step size

promptGenerateCategoryList = """
# Task: Alert Category Generation

You are given a list of security alerts from Etherscan, each describing a potential phishing or scam-related activity on the Ethereum blockchain.

## Objective

Analyze the alerts and **generate a list of general semantic categories** that collectively cover the types of threats or activities described in the alerts.

### ⚠️ Important Notes:
- **Do NOT** assign each alert to a category.
- **Do NOT** provide explanations or justifications.
- Categories should be **broad**, **descriptive**, and **non-overlapping in meaning** where possible.
- You may generate between **3 to 10** categories depending on the diversity of the alerts.
- **Retain rare but irreplaceable classifications**. e.g., "MEV bot" and "Honeypot".
- Use **concise and consistent phrasing** for each category name.

## Example Categories (for reference only):
- Fake Token
- Social Engineering
- DeFi Impersonation

## Input Alerts:
{alert_batch}

## Output Format:
Provide only a list of category names, one per line, like this:

Phishing Scam
Fake Token
...
"""

promptUpdateCategoryList = """
# Task: Category List Update

You are given two lists of security alert categories:
1. An existing category list (may be empty)
2. A new category list generated from a batch of alerts

## Objective

Update the existing category list by incorporating changes from the new list.

### Rules:
- **Add** any new categories from the new list that do not exist in the old list.
- **Remove** any obsolete categories from the old list if they are no longer relevant (e.g., too specific, redundant).
- **Modify** or **merge** overlapping or semantically similar categories.
- Maintain consistency in naming style.
- Ensure final list remains **clean**, **non-overlapping**, and **meaningful**.
- Retain rare but important classifications like "MEV bot", "Honeypot".
- Output only the updated list of category names, one per line.
- If possible, limit the length of the updated category list to **at most 30 categories**.

## Input Lists:
### Existing Categories:
{existing_categories}

### New Categories:
{new_categories}

## Output Format:
Provide only the updated list of category names, one per line:

Phishing Scam
Fake Token
...
"""

promptMergeCategoryLists = """
# Task: Category List Consolidation

You are given multiple lists of security alert categories, each generated from different batches of Etherscan phishing alerts.

## Objective

**Merge, deduplicate, and consolidate** these lists into **one unified, simplified list** of general categories that best represent the semantic meaning across all input lists.

## Instructions

- **Remove duplicates** across all lists
- **Merge similar or overlapping categories** into more general ones. e.g., ['Hacking Incident', 'Hack Attempt'] can be merged
- **Avoid overly vague descriptions**, e.g., "Malicious Activity", "Scam Campaign", "Suspicious Activity". If must, use "Other" instead
- **Retain rare but irreplaceable classifications**, e.g., "MEV bot" and "Honeypot"
- **Use consistent naming** conventions
- **Keep categories broad and descriptive**
- **Maintain at most 30 final categories** if possible.
- **Output only the final list**, one category per line
- **Do NOT include explanations or reasoning**

## Input Category Lists:
{category_lists}

## Output Format:
Provide only the consolidated list of category names, one per line:

Phishing Scam
Fake Token
...
"""

promptStructuralOutput = """
# Task: Alert Classification and Structuring

You are given a list of security alerts and a predefined list of categories.

## Objective

Classify each alert into the **most appropriate category** and provide a **brief explanation** for your classification decision.

## Instructions

- Assign **exactly one** category to each alert
- If no category fits well, use "Other" and explain why
- Provide a **concise explanation** (1-2 sentences) for each classification
- Output in **valid JSON format** as specified below
- **Do NOT include any text outside the JSON array**

## Input Categories:
{categories}

## Input Alerts:
{alerts}

## Output Format:
[
  {{
    "alert": "exact alert text here",
    "category": "matched category name",
    "explanation": "brief reason for this classification"
  }},
  {{
    "alert": "next alert text",
    "category": "another category",
    "explanation": "reasoning for this assignment"
  }}
]

## Example Output:
[
  {{
    "alert": "Warning! There are reports that this address was used in a Phishing scam...",
    "category": "Phishing Scam",
    "explanation": "Alert explicitly mentions phishing scam activity"
  }}
]
"""

def call_llm(messages, system_prompt="You are an expert in blockchain security and alert classification.", temperature=0.6):
    """调用 LLM API 的通用函数"""
    if not (API_URL and API_KEY and MODEL_NAME):
        raise ValueError("Set LLM_API_URL, LLM_API_KEY, and LLM_MODEL before classifying alerts.")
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
        response.raise_for_status() # Raise an exception for bad status codes
        result = response.json()
        print(f"LLM Response: {result}") # 调试用
        return result['choices'][0]['message']['content']
    except requests.exceptions.RequestException as e:
        print(f"Error calling LLM API: {e}")
        if hasattr(e, 'response') and e.response is not None:
             print(f"Response content: {e.response.text}")
        return None
    except (KeyError, IndexError) as e:
        print(f"Error parsing LLM response: {e}")
        print(f"Response content: {response.text if 'response' in locals() else 'No response'}")
        return None

def create_circular_batches(alerts, start_idx, batch_size):
    """创建循环批次，确保覆盖所有数据"""
    n = len(alerts)
    batches = []
    
    # 从 start_idx 开始，循环取数据直到覆盖所有元素
    current_idx = start_idx % n if n else 0
    batch_count = (n + batch_size - 1) // batch_size  # 向上取整得到需要的批次数量
    
    for _ in range(batch_count):
        batch = []
        for _ in range(batch_size):
            batch.append(alerts[current_idx])
            current_idx = (current_idx + 1) % n  # 循环索引
        batches.append(batch)
    
    return batches

# === 单次生成分类列表 ===
def generate_single_category_list(batch):
    prompt = promptGenerateCategoryList.format(alert_batch="\n".join(batch))
    messages = [{"role": "user", "content": prompt}]
    categories = call_llm(messages)
    if categories:
        return list(set([item.strip() for item in categories.split('\n')]))
    else:
        return []

# === 增量更新分类列表 ===
def update_category_list(existing_list, new_list):
    if not existing_list:
        return new_list

    formatted_existing = "\n".join(existing_list)
    formatted_new = "\n".join(new_list)

    prompt = promptUpdateCategoryList.format(
        existing_categories=formatted_existing,
        new_categories=formatted_new
    )
    messages = [{"role": "user", "content": prompt}]
    updated = call_llm(messages)
    if updated:
        return list(set([item.strip() for item in updated.split('\n')]))
    else:
        return existing_list

# === 生成类别列表 ===
def generate_category_list(batches):
    category_lists = []
    for batch in batches:
        prompt = promptGenerateCategoryList.format(alert_batch="\n".join(batch))
        messages = [{"role": "user", "content": prompt}]
        categories = call_llm(messages)
        if categories:
            category_lists.append(list(set([item.strip() for item in categories.split('\n')])))
        else:
            category_lists.append([])
    return category_lists

# === 合并 ===
def merge_category_lists(category_lists):
    formatted_lists = "\n\n".join(
        f"## List {i+1}:\n{clist}" 
        for i, clist in enumerate(category_lists)
    )
    prompt = promptMergeCategoryLists.format(category_lists=formatted_lists)
    messages = [{"role": "user", "content": prompt}]
    merged = call_llm(messages)
    while not merged: # 这步一定要有结果，没有就重试
        merged = call_llm(messages)
    return merged

# === 主流程 ===
def run_workflow():
    input_path = INPUT_FILE_PATH if os.path.exists(INPUT_FILE_PATH) else "alerts.txt"
    with open(input_path, "r", encoding="utf-8") as f:
        alerts = [line.strip() for line in f if line.strip()]
    if not alerts:
        raise ValueError(f"No alerts found in {input_path}.")

    sliding_category_lists = []
    for round_idx in range(k):
        start_idx = round_idx * step
        batches = create_circular_batches(alerts, start_idx, N)
        
        updated_category_list = []
        for batch in batches:
            new_categories = generate_single_category_list(batch)
            updated_category_list = update_category_list(updated_category_list, new_categories)
        
        print(f"[Round {round_idx + 1}] Updated Category List:\n{updated_category_list}\n")
        sliding_category_lists.append(updated_category_list)

    final_merged_categories = merge_category_lists(sliding_category_lists)
    print(f"[Final Merged Categories]:\n{final_merged_categories}\n")

    print("=== Structured output ===")
    struct_results = []
    struct_batch_size = 20  # 可以调整
    for i in range(0, len(alerts), struct_batch_size):
        batch = alerts[i:i+struct_batch_size]
        prompt = promptStructuralOutput.format(
            categories=final_merged_categories,
            alerts="\n".join(batch)
        )
        messages = [{"role": "user", "content": prompt}]
        structured = call_llm(messages)
        struct_results.append(structured)
        print(f"[Structured Batch {i//struct_batch_size + 1}]:\n{structured}\n")

    # Save final results
    with open(OUTPUT_FILE_PATH, "w", encoding="utf-8") as f:
        f.write(",\n".join(struct_results))

    print(f"✅ Structured output saved to {OUTPUT_FILE_PATH}")

# Run the workflow
if __name__ == "__main__":
    run_workflow()
