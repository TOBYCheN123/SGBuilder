import os as _sgbuilder_os
import requests
import time
import json

# 定义API配置
# API_URL = "https://api.siliconflow.cn/v1/chat/completions"
# API_KEY = "REPLACE_WITH_API_KEY"
# MODEL_NAME = "Qwen/Qwen3-32B"
API_URL = _sgbuilder_os.getenv("LLM_API_URL", "")
API_KEY = _sgbuilder_os.getenv("LLM_API_KEY", "")
MODEL_NAME = _sgbuilder_os.getenv("LLM_MODEL", 'gpt-5')
headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

PromptTemplate4GeneratingFirstLevelFlatTopics = """
You will receive a document and a set of top-level topics from a topic hierarchy. Your task is to identify generalizable topics within the document that can act as top-level topics in the hierarchy. If any relevant topics are missing from the provided set, please add them. Otherwise, output the existing top-level topics as identified in the document.

[Top-level topics]
{Example}

[Examples]
Example 1: Adding "[1] Fake Tokens"
Document:
This is a fake ETH token. Please exercise caution when interacting with it.

Your response:
[1] Fake Tokens: Mentions deceptive cryptocurrency tokens designed to trick users.

Example 2: Duplicate "[1] Phishing", returning the existing topic
Document:
Warning! There are reports that this address was used in a Phishing scam. Please exercise caution when interacting with this address. Reported byAnciliaInc.

Your response:
[1] Phishing: Mentions deceptive practices aimed at stealing user credentials or funds.

[Instructions]
Step 1: Determine topics mentioned in the document.
- The topic labels must be as GENERALIZABLE as possible. They must not be document-specific.
- The topics must reflect a SINGLE topic instead of a combination of topics.
- The new topics must have a level number, a short general label, and a topic description.
- The topics must be broad enough to accommodate future subtopics.
Step 2: Perform ONE of the following operations:
1. If there are already duplicates or relevant topics in the hierarchy, output those topics and stop here.
2. If the document contains no topic, return "None".
3. Otherwise, add your topic as a top-level topic. Stop here and output the added topic(s). DO NOT add any additional levels.

[Document]
{Document}

Please ONLY return the relevant or modified topics at the top level in the hierarchy.
[Your response]
"""

PromptTemplate4GeneratingSecondLevelSubtopics = """
You will receive a branch from a topic hierarchy along with some documents assigned to the top-level topic of that branch. Your task is to identify generalizable second-level topics that can act as subtopics to the top-level topic in the provided branch. Add your topic(s) if they are missing from the provided branch. Otherwise, return the existing relevant or duplicate topics.

[Example] (Return "[2] Fake Token Creation" (new) and "[2] Credential Phishing" (existing) as the subtopics of "[1] Phishing" (provided).)
Topic branch:
[1] Phishing
    [2] Credential Phishing
    [2] Financial Scams
    
Document 1:
Warning! There are reports that this address was used in a Phishing scam to steal user private keys. Please exercise caution when interacting with this address. Reported byBlockchainSecurityTeam.

Document 2:
This is a fake ETH token created to deceive users into swapping their legitimate tokens. Please exercise caution when interacting with it. Reported byDeFiWatch.

Document 3:
Suspicious website detected attempting to collect user wallet credentials through fake login pages. Reported byCyberSecurityLab.

Your response:
[1] Phishing
    [2] Fake Token Creation (Document: 2): Mentions deceptive cryptocurrency tokens designed to trick users into unfavorable swaps.
    [2] Credential Phishing (Document: 1, 3): Mentions deceptive practices aimed at stealing user credentials or private keys.

[Instructions]
Step 1: Determine PRIMARY and GENERALIZABLE topics mentioned in the documents.
- The topics must be generalizable among the provided documents.
- Each topic must not be too specific so that it can accommodate future subtopics.
- Each topic must reflect a SINGLE topic instead of a combination of topics.
- Each top-level topic must have a level number and a short label. Second-level topics should also include the original documents associated with these topics (separated by commas) as well as a short description of the topic.
- The number of topics proposed cannot exceed the number of documents provided.
Step 2: Perform ONE of the following operations:
1. If the provided top-level topic is specific enough, DO NOT add any subtopics. Return the provided top-level topic.
2. If your topic is duplicate or relevant to the provided topics, DO NOT add any subtopics. Return the existing relevant topic.
3. If your topic is relevant to and more specific than the provided top-level topic, add your topic as a second-level topic. DO NOT add to the first or third level of the hierarchy.

[Topic branch]
{Topic}

[Documents]
{Documents}

DO NOT add first- or third-level topics.
[Your response]
"""

PromptTemplate4RefiningMergingTopics = """
You will receive a list of topics that belong to the same level of a topic hierarchy. Your task is to merge topics that are paraphrases or near duplicates of one another. Return "None" if no modification is needed.

[Examples]
Example 1: Merging topics ("[1] Fake ETH Tokens" and "[1] Deceptive ERC20 Tokens" into "[1] Fake Tokens")
Topic List:
[1] Fake ETH Tokens: Mentions deceptive Ethereum tokens designed to trick users
[1] Deceptive ERC20 Tokens: Mentions fraudulent ERC20 standard cryptocurrency tokens
[1] Wallet Impersonation: Mentions addresses pretending to be legitimate wallet services
[1] Phishing Websites: Mentions malicious websites designed to steal user credentials

Your response:
[1] Fake Tokens: Mentions deceptive cryptocurrency tokens designed to trick users ([1] Fake ETH Tokens, [1] Deceptive ERC20 Tokens)

Example 2: Merging topics ([2] Credential Theft and [2] Private Key Scams into [2] Credential Phishing)
[2] Credential Theft: Discuss methods of stealing user login credentials and passwords
[2] Private Key Scams: Mentions deceptive practices aimed at obtaining user private keys
[2] Fake Token Swaps: Discuss deceptive token exchange practices that result in user fund loss

Your response:
[2] Credential Phishing: Discuss deceptive practices aimed at stealing user credentials or private keys ([2] Credential Theft, [2] Private Key Scams)

[Rules]
- Each line represents a topic, with a level indicator and a topic label.
- Perform the following operations as many times as needed:
- Merge relevant topics into a single topic.
- Do nothing and return "None" if no modification is needed.
- When merging, the output format should contain a level indicator, the updated label and description, followed by the original topics.

[Topic List]
{Topics}

Output the modification or "None" where appropriate. Do not output anything else.
[Your response]
"""

PromptTemplate4AssigningTopics = """
You will receive a document and a topic hierarchy. Assign the document to the most relevant topics the hierarchy. Then, output the topic labels, assignment reasoning and supporting quotes from the document. DO NOT make up new topics or quotes.

Here is the topic hierarchy:
{tree}

[Examples]
Example 1: Assign "[1] Fake Tokens" to the document
Document:
This is a fake ETH token. Please exercise caution when interacting with it.

Your response:
[1] Fake Tokens: Mentions deceptive cryptocurrency token designed to trick users ("...fake ETH token...")

Example 2: Assign "[2] Credential Phishing" to the document
Document:
Warning! There are reports that this address was used in a Phishing scam to steal user private keys. Please exercise caution when interacting with this address. Reported byBlockchainSecurityTeam.

Your response:
[1] Phishing
    [2] Credential Phishing: Mentions deceptive practices aimed at stealing user private keys ("...Phishing scam to steal user private keys...")

[Instructions]
1. Topic labels must be present in the provided topic hierarchy. You MUST NOT make up new topics.
2. The quote must be taken from the document. You MUST NOT make up quotes.
3. If the assigned topic is not on the top level, you must also output the path from the top-level topic to the assigned topic.

[Document]
{Document}

Double check that your assignment exists in the hierarchy!
[Your response]
"""

# 读取所有alerts
with open("alerts.txt", "r", encoding="utf-8") as f:
    alerts = [line.strip() for line in f.readlines()]

def generate_first_level_topics(documents_batch, example, system_prompt="You are an expert in blockchain security and phishing detection.", model=MODEL_NAME, max_tokens=4096, temperature=0.6):
    prompt = PromptTemplate4GeneratingFirstLevelFlatTopics.format(
        Example=example,
        Document="\n\n".join(documents_batch)
    )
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
        response = requests.post(API_URL, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        print(f"Network error in first-level topic generation: {e}")
        return ""
    except KeyError as e:
        print(f"KeyError in parsing first-level response: {e}")
        return ""
    except Exception as e:
        print(f"Unexpected error in first-level topic generation: {e}")
        return ""

def generate_second_level_topics(topic_branch, documents_batch, system_prompt="You are an expert in blockchain security and phishing detection.", model=MODEL_NAME, max_tokens=4096, temperature=0.6):
    prompt = PromptTemplate4GeneratingSecondLevelSubtopics.format(
        Topic=topic_branch,
        Documents="\n\n".join(documents_batch)
    )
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
        response = requests.post(API_URL, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        print(f"Network error in second-level topic generation: {e}")
        return ""
    except KeyError as e:
        print(f"KeyError in parsing second-level response: {e}")
        return ""
    except Exception as e:
        print(f"Unexpected error in second-level topic generation: {e}")
        return ""

def refine_merge_topics(topic_list_str, system_prompt="You are an expert in blockchain security and phishing detection.", model=MODEL_NAME, max_tokens=4096, temperature=0.6):
    prompt = PromptTemplate4RefiningMergingTopics.format(Topics=topic_list_str)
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
        response = requests.post(API_URL, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        print(f"Network error in topic merging: {e}")
        return ""
    except KeyError as e:
        print(f"KeyError in parsing merge response: {e}")
        return ""
    except Exception as e:
        print(f"Unexpected error in topic merging: {e}")
        return ""

def assign_document_to_topic(document, topic_tree, system_prompt="You are an expert in blockchain security and phishing detection.", model=MODEL_NAME, max_tokens=4096, temperature=0.6):
    prompt = PromptTemplate4AssigningTopics.format(
        tree=topic_tree,
        Document=document
    )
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
        response = requests.post(API_URL, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.exceptions.RequestException as e:
        print(f"Network error in document assignment: {e}")
        return ""
    except KeyError as e:
        print(f"KeyError in parsing assignment response: {e}")
        return ""
    except Exception as e:
        print(f"Unexpected error in document assignment: {e}")
        return ""

# 执行流程
def run_topicgpt_pipeline(alerts):
    # 分批处理，防止输入过长
    batch_size = 20
    batches = [alerts[i:i+batch_size] for i in range(0, len(alerts), batch_size)]

    # Step 1: 生成第一层主题
    flat_topics = set()
    flat_topics.add("[1] Fake Token")
    for batch in batches:
        result = generate_first_level_topics(batch, example='\n'.join(flat_topics))
        if result and "None" not in result:
            lines = result.strip().split("\n")
            for line in lines:
                if line.startswith("[1]"):
                    topic_label = line.split(":")[0].strip()
                    flat_topics.add(topic_label)
        time.sleep(3)  # 控制请求频率避免限流

    print("Step 1 - Flat Top-Level Topics Identified:")
    print(flat_topics)

    flat_topics = {item.replace('[1] ', '') for item in flat_topics} # 去掉[1]
    flat_topics = {item.strip() for item in flat_topics} # 去掉前后空格

    # Step 2: 构建每个主题的子主题
    topic_hierarchy = {}
    for topic in flat_topics:
        docs_for_topic = [alert for alert in alerts if topic.lower() in alert.lower()]
        if not docs_for_topic:
            continue
        full_docs = "\n\n".join(docs_for_topic[:20])
        subtopic_result = generate_second_level_topics("[1]" + topic, [full_docs])
        topic_hierarchy["[1]" + topic] = subtopic_result
        time.sleep(3)

    print("\nStep 2 - Second-Level Subtopics Generated:")
    for k, v in topic_hierarchy.items():
        print(f"{k}:\n{v}\n")

    # Step 3: 合并重复或近似主题
    merged_hierarchy = {}
    for top_topic, subtopics in topic_hierarchy.items():
        if not subtopics:
            continue
        merged = refine_merge_topics(subtopics)
        merged_hierarchy[top_topic] = merged if merged != "None" else subtopics
        time.sleep(3)

    print("\nStep 3 - Topics After Merging:")
    for k, v in merged_hierarchy.items():
        print(f"{k}:\n{v}\n")

    # Step 4: 将每条alert分配给最终主题结构
    final_assignments = []
    full_tree = "\n".join([f"{k}\n{v}" for k, v in merged_hierarchy.items()])
    
    for alert in alerts:
        assignment = assign_document_to_topic(alert, full_tree)
        final_assignments.append((alert, assignment))
        time.sleep(3)

    print("\nStep 4 - Document Assignments:")
    for doc, assignment in final_assignments:
        print(f"Document: {doc}")
        print(f"Assignment: {assignment}\n")
    
    # 保存Step 4结果
    with open("TopicGPT_gpt5.json", "w", encoding="utf-8") as f:
        json.dump(final_assignments, f, ensure_ascii=False, indent=2)

# 运行整个流程
run_topicgpt_pipeline(alerts)