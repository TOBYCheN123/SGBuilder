import os as _sgbuilder_os
import requests
import json
import time
import random
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 配置 ---
# API_URL = "https://api.siliconflow.cn/v1/chat/completions"
# API_KEY = "REPLACE_WITH_API_KEY" # 请替换为你的实际 API Key
# MODEL_NAME = "Qwen/Qwen3-32B" # 请替换为实际可用的模型名称
# HEADERS = {
#     "Authorization": f"Bearer {API_KEY}",
#     "Content-Type": "application/json"
# }
API_URL = _sgbuilder_os.getenv("LLM_API_URL", "")
API_KEY = _sgbuilder_os.getenv("LLM_API_KEY", "")
MODEL_NAME = _sgbuilder_os.getenv("LLM_MODEL", 'gpt-5-ca')
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}
INPUT_FILE_PATH = "alerts.txt"
OUTPUT_FILE_PATH = "ThematicLM_gpt5.json" # 保存最终结果

# --- 辅助函数 ---
def call_llm(messages, system_prompt="You are an expert in blockchain security and alert classification.", temperature=0.6):
    """调用 LLM API 的通用函数"""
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
        print(payload)
        response.raise_for_status() # Raise an exception for bad status codes
        result = response.json()
        # print(f"LLM Response: {result}") # 调试用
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

def compress_text(text, target_ratio=0.5):
    """简单的文本压缩函数，模拟 LLMLingua 的效果。
       这里使用截断作为简化替代。
    """
    lines = text.split('\n')
    target_length = int(len(lines) * target_ratio)
    return '\n'.join(lines[:max(1, target_length)]) # 至少保留一行

# --- Agent 类定义 ---
class CoderAgent:
    def __init__(self, agent_id, identity=None):
        self.agent_id = agent_id
        self.identity = identity
        self.codes = [] # 存储生成的 codes (code, quote, quote_id)

    def code_data(self, data_item, item_id):
        """为单个数据项生成代码"""
        prompt = f"""
You are a thematic analysis coder agent.
{"Your perspective is: " + self.identity + ". Please consider this perspective when analyzing the data." if self.identity else ""}
Your task is to identify codes for the following alert message.

Alert Message ID: {item_id}
Alert Message: {data_item}

Instructions:
1. Read the alert message carefully.
2. Identify 1 to 3 short phrases (codes) that capture the most analytically interesting concepts or ideas in the message.
3. For each code, extract a representative quote directly from the message as evidence.
4. Respond ONLY in the following JSON format, without any extra text:
[
    {{
        "code": "Code Phrase 1",
        "quote": "Exact quote from the message related to Code Phrase 1",
        "quote_id": "{item_id}"
    }},
    {{
        "code": "Code Phrase 2",
        "quote": "Exact quote from the message related to Code Phrase 2",
        "quote_id": "{item_id}"
    }}
    // ... up to 3 codes
]

"""
        messages = [{"role": "user", "content": prompt}]
        response = call_llm(messages, temperature=0.6)

        if response:
            try:
                codes_list = json.loads(response)
                # print(f"Coder {self.agent_id} generated codes for item {item_id}: {codes_list}") # 调试用
                self.codes.extend(codes_list)
                return codes_list
            except json.JSONDecodeError:
                print(f"Coder {self.agent_id} failed to parse JSON for item {item_id}: {response}")
                return []
        else:
            print(f"Coder {self.agent_id} failed to get response for item {item_id}")
            return []

class AggregatorAgent:
    def __init__(self, agent_type="code"):
        self.agent_type = agent_type # "code" or "theme"
        self.aggregated_output = None

    def aggregate_codes(self, codes_from_coders):
        """聚合来自多个 Coder Agent 的代码"""
        if not codes_from_coders:
            self.aggregated_output = []
            return []

        prompt = f"""
You are a thematic analysis code aggregator agent.
Your task is to refine and organize codes received from multiple coder agents.

Codes from Coder Agents:
{json.dumps(codes_from_coders, indent=2)}

Instructions:
1. Merge codes with similar meanings. Keep distinct meanings separate.
2. Organize the final list of codes, quotes, and quote_ids into a clean JSON format.
3. Respond ONLY with the final JSON array, without any extra text or markdown.

"""
        messages = [{"role": "user", "content": prompt}]
        response = call_llm(messages, temperature=0.6)

        if response:
            try:
                aggregated_codes = json.loads(response)
                print(f"Aggregated codes: {aggregated_codes}") # 调试用
                self.aggregated_output = aggregated_codes
                return aggregated_codes
            except json.JSONDecodeError:
                print(f"Aggregator failed to parse JSON for codes: {response}")
                # Fallback: 简单合并
                flat_list = [item for sublist in codes_from_coders for item in sublist]
                self.aggregated_output = flat_list
                return flat_list
        else:
            print("Aggregator failed to get response for codes")
            # Fallback: 简单合并
            flat_list = [item for sublist in codes_from_coders for item in sublist]
            self.aggregated_output = flat_list
            return flat_list

    def aggregate_themes(self, themes_from_coders):
        """聚合来自多个 Theme Coder Agent 的主题"""
        if not themes_from_coders:
            self.aggregated_output = []
            return []

        prompt = f"""
You are a thematic analysis theme aggregator agent.
Your task is to refine and organize themes received from multiple theme coder agents.

Themes from Theme Coder Agents:
{json.dumps(themes_from_coders, indent=2)}

Instructions:
1. Merge themes with similar meanings. Keep distinct meanings separate.
2. Organize the final list of themes, descriptions, and relevant quotes into a clean JSON format.
3. Respond ONLY with the final JSON array, without any extra text or markdown.

"""
        messages = [{"role": "user", "content": prompt}]
        response = call_llm(messages, temperature=0.6)

        if response:
            try:
                aggregated_themes = json.loads(response)
                # print(f"Aggregated themes: {aggregated_themes}") # 调试用
                self.aggregated_output = aggregated_themes
                return aggregated_themes
            except json.JSONDecodeError:
                print(f"Aggregator failed to parse JSON for themes: {response}")
                # Fallback: 简单合并
                flat_list = [item for sublist in themes_from_coders for item in sublist]
                self.aggregated_output = flat_list
                return flat_list
        else:
            print("Aggregator failed to get response for themes")
            # Fallback: 简单合并
            flat_list = [item for sublist in themes_from_coders for item in sublist]
            self.aggregated_output = flat_list
            return flat_list


class ReviewerAgent:
    def __init__(self):
        self.codebook = [] # 存储最终的代码库
        self.code_vectors = [] # 存储代码向量用于相似度比较
        self.vectorizer = TfidfVectorizer() # 用于向量化代码

    def update_codebook(self, new_codes, top_k=10):
        """更新代码库，模拟 Reviewer Agent 的行为"""
        if not new_codes:
            return

        # 初始化或更新向量化器和向量
        if not self.codebook:
            # 第一次，直接添加所有代码并训练向量化器
            self.codebook.extend(new_codes)
            all_codes_text = [item['code'] for item in self.codebook]
            self.code_vectors = self.vectorizer.fit_transform(all_codes_text).toarray()
        else:
            # 后续迭代，检查新代码与现有代码的相似性
            for new_code_item in new_codes:
                new_code_text = new_code_item['code']
                # new_quote = new_code_item['quote']
                # new_quote_id = new_code_item['quote_id']

                # 向量化新代码
                try:
                    new_vector = self.vectorizer.transform([new_code_text]).toarray()
                except ValueError:
                    # 如果新代码包含完全未知的词，跳过或简单添加
                    print(f"Warning: New code '{new_code_text}' contains unknown words. Adding directly.")
                    self.codebook.append(new_code_item)
                    # 重新训练向量化器以包含新词
                    all_codes_text = [item['code'] for item in self.codebook]
                    self.code_vectors = self.vectorizer.fit_transform(all_codes_text).toarray()
                    continue

                # 计算与现有代码的余弦相似度
                similarities = cosine_similarity(new_vector, self.code_vectors)[0]

                # 找到最相似的 top_k 个代码索引
                top_k_indices = np.argsort(similarities)[-top_k:][::-1] # 降序排列的索引

                # 简化版决策逻辑：如果最相似的代码相似度很高（例如 > 0.8），则可能合并或丢弃
                # 这里我们采用一个更简单的策略：如果相似度超过阈值，则认为是重复，不添加。
                # 如果没有足够相似的，则添加新代码。
                # 注意：论文中的决策更复杂，涉及 LLM 比较，这里做了简化。
                SIMILARITY_THRESHOLD = 0.85
                if len(top_k_indices) > 0 and similarities[top_k_indices[0]] > SIMILARITY_THRESHOLD:
                    # print(f"Skipping similar code: '{new_code_text}' (similarity: {similarities[top_k_indices[0]]})") # 调试用
                    # 可以在这里实现更复杂的合并逻辑，例如调用 LLM 比较
                    pass # 暂时跳过
                else:
                    # 添加新代码到代码库
                    self.codebook.append(new_code_item)
                    # 更新向量数组
                    self.code_vectors = np.vstack([self.code_vectors, new_vector])

        # print(f"Updated codebook size: {len(self.codebook)}") # 调试用

class ThemeCoderAgent:
    def __init__(self, agent_id, identity=None):
        self.agent_id = agent_id
        self.identity = identity
        self.themes = []

    def identify_themes(self, codebook_json):
        """根据代码库识别主题"""
        # 压缩代码库以适应上下文长度
        compressed_codebook = compress_text(json.dumps(codebook_json, indent=2), target_ratio=0.7)

        prompt = f"""
You are a thematic analysis theme coder agent.
{"Your perspective is: " + self.identity + ". Please consider this perspective when analyzing the codes." if self.identity else ""}
Your task is to identify overarching themes from the provided codebook.

Codebook:
{compressed_codebook}

Instructions:
1. Read the codes and their associated quotes carefully.
2. Synthesize the codes to identify broader, overarching themes that reflect deeper insights into the data.
3. For each theme, provide a clear description and list the most relevant codes and quotes that support it.
4. Respond ONLY in the following JSON format, without any extra text or markdown:
[
    {{
        "theme": "Theme Name 1",
        "description": "A concise description of Theme Name 1.",
        "relevant_codes_and_quotes": [
            {{
                "code": "Code Phrase A",
                "quote": "Exact quote related to Code Phrase A",
                "quote_id": "ID1"
            }},
            {{
                "code": "Code Phrase B",
                "quote": "Exact quote related to Code Phrase B",
                "quote_id": "ID2"
            }}
        ]
    }},
    {{
        "theme": "Theme Name 2",
        "description": "A concise description of Theme Name 2.",
        "relevant_codes_and_quotes": [
            // ...
        ]
    }}
]

"""
        messages = [{"role": "user", "content": prompt}]
        response = call_llm(messages, temperature=0.6)

        if response:
            try:
                themes_list = json.loads(response)
                # print(f"Theme Coder {self.agent_id} generated themes: {themes_list}") # 调试用
                self.themes = themes_list
                return themes_list
            except json.JSONDecodeError:
                print(f"Theme Coder {self.agent_id} failed to parse JSON for themes: {response}")
                return []
        else:
            print(f"Theme Coder {self.agent_id} failed to get response for themes")
            return []

# --- 主流程 ---
def main():
    # 1. 加载数据
    try:
        with open(INPUT_FILE_PATH, 'r', encoding='utf-8') as f:
            alerts = [line.strip() for line in f.readlines() if line.strip()]
    except FileNotFoundError:
        print(f"Error: Input file {INPUT_FILE_PATH} not found.")
        return
    except Exception as e:
        print(f"Error reading input file: {e}")
        return

    print(f"Loaded {len(alerts)} alerts.")

    # --- 第一阶段：编码 (Coding) ---
    print("\n--- Starting Coding Stage ---")

    # 初始化 Agents (可以根据需要调整数量和身份)
    coder_agents = [
        CoderAgent(agent_id=1),
        CoderAgent(agent_id=2) # 添加第二个 coder agent
    ]
    aggregator_agent = AggregatorAgent(agent_type="code")
    reviewer_agent = ReviewerAgent()

    # 模拟批处理编码（论文中是逐步的，但API调用可以批处理一部分）
    batch_size = 10 # 可以根据API限制和数据量调整
    num_batches = (len(alerts) + batch_size - 1) // batch_size

    for i in range(num_batches):
        print(f"\nProcessing batch {i+1}/{num_batches}...")
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(alerts))
        batch_alerts = alerts[start_idx:end_idx]

        # 2. Coder Agents 编码
        all_codes_from_coders = []
        for alert_idx_in_batch, alert_text in enumerate(batch_alerts):
            global_alert_id = start_idx + alert_idx_in_batch
            codes_from_current_alert = []
            for coder in coder_agents:
                codes = coder.code_data(alert_text, global_alert_id)
                codes_from_current_alert.append(codes)

            # 3. Aggregator Agent 聚合当前 Alert 的代码
            aggregated_codes_for_alert = aggregator_agent.aggregate_codes(codes_from_current_alert)
            all_codes_from_coders.extend(aggregated_codes_for_alert)

        # 4. Reviewer Agent 更新代码库 (模拟其处理整个批次)
        # 注意：真实流程中，Reviewer 应该在每次聚合后立即处理，这里简化为批次处理
        print(f"Reviewer updating codebook with {len(all_codes_from_coders)} codes from batch {i+1}...")
        reviewer_agent.update_codebook(all_codes_from_coders, top_k=5) # 可以调整 top_k
        print(f"Codebook size after batch {i+1}: {len(reviewer_agent.codebook)}")

        # 可选：添加延迟以避免API速率限制
        # time.sleep(1)

    print("\n--- Coding Stage Completed ---")
    print(f"Final Codebook Size: {len(reviewer_agent.codebook)}")

    # --- 第二阶段：主题发展 (Theme Development) ---
    print("\n--- Starting Theme Development Stage ---")

    # 5. Theme Coder Agents 识别主题
    theme_coder_agents = [
        ThemeCoderAgent(agent_id=1),
        ThemeCoderAgent(agent_id=2) # 添加第二个 theme coder agent
    ]

    all_themes_from_coders = []
    for theme_coder in theme_coder_agents:
        themes = theme_coder.identify_themes(reviewer_agent.codebook) # 传递最终代码库
        all_themes_from_coders.append(themes)

    # 6. Theme Aggregator Agent 聚合主题
    theme_aggregator_agent = AggregatorAgent(agent_type="theme")
    final_themes = theme_aggregator_agent.aggregate_themes(all_themes_from_coders)

    print("\n--- Theme Development Stage Completed ---")

    # 7. 保存结果
    output_data = {
        "final_themes": final_themes,
        "codebook": reviewer_agent.codebook # 也保存代码库供参考
    }
    try:
        with open(OUTPUT_FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)
        print(f"\nResults saved to {OUTPUT_FILE_PATH}")
    except Exception as e:
        print(f"Error saving results: {e}")
        print("Final Themes:")
        print(json.dumps(final_themes, indent=2))

    # 8. 打印最终主题 (可选)
    print("\n--- Final Themes Identified ---")
    for i, theme in enumerate(final_themes):
        print(f"{i+1}. Theme: {theme.get('theme', 'N/A')}")
        print(f"   Description: {theme.get('description', 'N/A')}")
        print("   Relevant Codes/Quotes:")
        for item in theme.get('relevant_codes_and_quotes', [])[:3]: # 打印前3个示例
            print(f"     - Code: '{item.get('code', 'N/A')}' | Quote: '{item.get('quote', 'N/A')}' (ID: {item.get('quote_id', 'N/A')})")
        print("-" * 20)


if __name__ == "__main__":
    main()