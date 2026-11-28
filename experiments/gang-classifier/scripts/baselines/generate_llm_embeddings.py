"""
生成 Contract Text 的 LLM Embedding (替代 TF-IDF)
使用慧言 API text-embedding-3-large → 3072维稠密向量

用法:
  python scripts/baselines/generate_llm_embeddings.py

输出:
  contract_llm_embeddings.npy  — 所有合约文本的 embedding
  contract_llm_embeddings.json — 映射信息
"""
import os as _sgbuilder_os
import sys, os, json, time, numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# 慧言 API 配置 (复用现有 key)
API_URL = _sgbuilder_os.getenv("LLM_API_URL", "")
API_KEY = _sgbuilder_os.getenv("LLM_API_KEY", "")
MODEL = 'text-embedding-3-large'
EMBED_DIM = 3072
BATCH_SIZE = 20          # 批量请求 (OpenAI batch API)
SLEEP_BETWEEN = 0.5      # 请求间隔

# 路径
PARQUET_PATH = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/GangClassifier/phase2_output/phase2a_full_extracts.parquet'
OUTPUT_DIR = '/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines/output'


def get_embedding_batch(texts):
    """批量获取 LLM embedding"""
    headers = {
        'Authorization': f'Bearer {API_KEY}',
        'Content-Type': 'application/json'
    }
    data = {
        'model': MODEL,
        'input': texts,
        'encoding_format': 'float'
    }
    for attempt in range(3):
        try:
            r = requests.post(API_URL, headers=headers, json=data, timeout=60)
            if r.status_code == 200:
                result = r.json()
                # OpenAI 格式: data = [{"object":"embedding","index":0,"embedding":[...]}, ...]
                embeddings = [item['embedding'] for item in sorted(result['data'], key=lambda x: x['index'])]
                return np.array(embeddings, dtype=np.float32)
            else:
                print(f'  API error {r.status_code}: {r.text[:200]}', file=sys.stderr)
        except Exception as e:
            print(f'  Attempt {attempt+1} failed: {e}', file=sys.stderr)
            time.sleep(2)
    return None


def main():
    print('=' * 60)
    print('生成 Contract Text LLM Embeddings')
    print(f'Model: {MODEL}, Dim: {EMBED_DIM}')
    print('=' * 60)

    # 1. 加载合约文本
    print(f'\n[1/3] Loading contract texts from: {PARQUET_PATH}')
    df = pd.read_parquet(PARQUET_PATH)
    print(f'  Total rows: {len(df)}')

    # 按 filename 去重 (保留第一个)
    df = df.drop_duplicates(subset=['filename'])
    print(f'  Unique filenames: {len(df)}')

    texts = df['contract_text'].fillna('').tolist()
    filenames = df['filename'].tolist()
    text_lengths = [len(t) for t in texts]
    print(f'  Avg text length: {np.mean(text_lengths):.0f} chars')
    print(f'  Empty texts: {sum(1 for t in texts if len(t) == 0)}/{len(texts)}')

    # 2. 批量生成 embedding
    print(f'\n[2/3] Generating embeddings ({len(texts)} texts, batch_size={BATCH_SIZE})...')
    all_embeddings = []
    token_estimate = 0

    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc='Embedding'):
        batch = texts[i:i + BATCH_SIZE]
        # 跳过空文本 (用零向量填充)
        batch_clean = [t if len(t) > 0 else '[EMPTY CONTRACT]' for t in batch]
        emb = get_embedding_batch(batch_clean)
        if emb is None:
            print(f'  ⚠️ Failed batch {i}-{i+BATCH_SIZE}, filling zeros')
            emb = np.zeros((len(batch), EMBED_DIM), dtype=np.float32)
        all_embeddings.append(emb)
        time.sleep(SLEEP_BETWEEN)

    embeddings = np.concatenate(all_embeddings, axis=0)
    print(f'  Embeddings shape: {embeddings.shape}')
    print(f'  Memory: {embeddings.nbytes / 1024**2:.1f} MB')

    # 3. 保存
    print(f'\n[3/3] Saving...')
    # embeddings.npy
    npy_path = os.path.join(OUTPUT_DIR, 'contract_llm_embeddings.npy')
    np.save(npy_path, embeddings)
    print(f'  Saved: {npy_path}')

    # 映射信息
    mapping = {
        'model': MODEL,
        'dim': EMBED_DIM,
        'num_texts': len(texts),
        'filenames': filenames,
        'parquet_source': PARQUET_PATH,
    }
    json_path = os.path.join(OUTPUT_DIR, 'contract_llm_embeddings.json')
    with open(json_path, 'w') as f:
        json.dump(mapping, f, indent=2)
    print(f'  Saved: {json_path}')

    # 示例
    print(f'\nDone! 示例: filename={filenames[0]}, emb[:5]={embeddings[0][:5]}')
    print(f'预计成本: ~{len(texts) * 1.5:.0f}K tokens = ¥{len(texts) * 1.5 * 0.8 / 1e6:.4f}')


if __name__ == '__main__':
    main()