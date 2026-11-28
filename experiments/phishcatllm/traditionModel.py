import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import re
import warnings
warnings.filterwarnings('ignore')

# 读取数据
with open('alerts.txt', 'r', encoding='utf-8') as f:
    descriptions = f.readlines()
descriptions = [desc.strip() for desc in descriptions if desc.strip()]

# 简单的文本预处理
def simple_preprocess(text):
    text = re.sub(r'[^a-zA-Z\s]', ' ', text.lower())
    text = ' '.join(text.split())
    return text

processed_docs = [simple_preprocess(desc) for desc in descriptions]

# 寻找最优LDA主题数
def find_optimal_topics_lda(doc_term_matrix, max_topics=10):
    """使用困惑度寻找最优主题数"""
    perplexities = []
    topic_range = range(2, min(max_topics + 1, len(processed_docs)))  # 确保不超过文档数
    
    print("Finding optimal number of LDA topics...")
    for n_topics in topic_range:
        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=50  # 减少迭代次数加速
        )
        lda.fit(doc_term_matrix)
        perplexity = lda.perplexity(doc_term_matrix)
        perplexities.append(perplexity)
        print(f"  Topics: {n_topics}, Perplexity: {perplexity:.2f}")
    
    optimal_n = topic_range[np.argmin(perplexities)]
    return optimal_n, perplexities

# 寻找最优K-means聚类数
def find_optimal_clusters_kmeans(tfidf_matrix, max_clusters=10):
    """使用轮廓系数寻找最优聚类数"""
    silhouette_scores = []
    cluster_range = range(2, min(max_clusters + 1, len(processed_docs)))  # 确保不超过文档数
    
    print("Finding optimal number of K-means clusters...")
    for n_clusters in cluster_range:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5, max_iter=100)
        cluster_labels = kmeans.fit_predict(tfidf_matrix)
        score = silhouette_score(tfidf_matrix, cluster_labels)
        silhouette_scores.append(score)
        print(f"  Clusters: {n_clusters}, Silhouette Score: {score:.3f}")
    
    optimal_n = cluster_range[np.argmax(silhouette_scores)]
    return optimal_n, silhouette_scores

# ========== 准备数据 ==========
print("Preparing data...")
vectorizer_lda = CountVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
doc_term_matrix_lda = vectorizer_lda.fit_transform(processed_docs)

vectorizer_kmeans = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
tfidf_matrix = vectorizer_kmeans.fit_transform(processed_docs)

# ========== 自动选择最优参数 ==========
optimal_lda_topics, lda_perplexities = find_optimal_topics_lda(doc_term_matrix_lda, max_topics=100)
optimal_kmeans_clusters, kmeans_scores = find_optimal_clusters_kmeans(tfidf_matrix, max_clusters=100)

print(f"\nOptimal LDA topics: {optimal_lda_topics}")
print(f"Optimal K-means clusters: {optimal_kmeans_clusters}\n")

# ========== LDA with Auto-selected Topics ==========
print("Running LDA with auto-selected topics...")
lda = LatentDirichletAllocation(
    n_components=optimal_lda_topics,
    random_state=42,
    max_iter=100
)
lda.fit(doc_term_matrix_lda)

# 获取文档主题分布
doc_topic_dist_lda = lda.transform(doc_term_matrix_lda)
lda_topics = np.argmax(doc_topic_dist_lda, axis=1)

# 提取每个主题的top-3关键词作为标签
feature_names = vectorizer_lda.get_feature_names_out()

def get_top_3_keywords_for_topic(topic_idx, model, feature_names):
    """获取主题的top-3关键词 - 传统方法"""
    topic_words = model.components_[topic_idx]
    top_word_indices = topic_words.argsort()[-3:][::-1]  # 取概率最高的3个词
    top_words = [feature_names[i] for i in top_word_indices]
    return '_'.join(top_words)

# 为每个主题生成基于top-3关键词的标签
topic_labels = {}
for topic_idx in range(lda.n_components):
    label = get_top_3_keywords_for_topic(topic_idx, lda, feature_names)
    topic_labels[topic_idx] = label
    print(f"LDA Topic {topic_idx}: {label}")

# 生成LDA结果
lda_results = []
for desc, topic_id in zip(descriptions, lda_topics):
    category = topic_labels[topic_id]
    lda_results.append({
        "alert": desc,
        "category": category
    })

with open('lda_results.json', 'w', encoding='utf-8') as f:
    json.dump(lda_results, f, ensure_ascii=False, indent=2)

print(f"LDA with auto-selected topics completed. Generated {len(lda_results)} entries")

# ========== K-means with Auto-selected Clusters ==========
print("\nRunning K-means with auto-selected clusters...")
kmeans = KMeans(n_clusters=optimal_kmeans_clusters, random_state=42, n_init=10, max_iter=150)
kmeans_labels = kmeans.fit_predict(tfidf_matrix)

# 为每个聚类提取top-3关键词作为标签
def get_top_3_keywords_for_cluster(cluster_id, labels, tfidf_matrix, feature_names):
    """获取聚类的top-3关键词 - 传统聚类分析方法"""
    # 找到属于该聚类的所有文档
    cluster_docs = tfidf_matrix[labels == cluster_id]
    
    # 计算该聚类中每个词的平均TF-IDF值
    cluster_word_importance = np.array(cluster_docs.mean(axis=0)).flatten()
    
    # 取top-3关键词
    top_word_indices = cluster_word_importance.argsort()[-3:][::-1]
    top_words = [feature_names[i] for i in top_word_indices]
    return '_'.join(top_words)

# 为每个聚类生成基于top-3关键词的标签
cluster_labels = {}
for cluster_idx in range(optimal_kmeans_clusters):
    label = get_top_3_keywords_for_cluster(cluster_idx, kmeans_labels, tfidf_matrix, 
                                         vectorizer_kmeans.get_feature_names_out())
    cluster_labels[cluster_idx] = label
    print(f"K-means Cluster {cluster_idx}: {label}")

# 生成K-means结果
kmeans_results = []
for desc, cluster_id in zip(descriptions, kmeans_labels):
    category = cluster_labels[cluster_id]
    kmeans_results.append({
        "alert": desc,
        "category": category
    })

with open('tfidf_results.json', 'w', encoding='utf-8') as f:
    json.dump(kmeans_results, f, ensure_ascii=False, indent=2)

print(f"K-means with auto-selected clusters completed. Generated {len(kmeans_results)} entries")

# 显示一些示例结果
print(f"\nSample LDA results:")
for i in range(min(5, len(lda_results))):
    print(f"  Alert: {lda_results[i]['alert'][:80]}...")
    print(f"  Category: {lda_results[i]['category']}\n")

print(f"Sample K-means results:")
for i in range(min(5, len(kmeans_results))):
    print(f"  Alert: {kmeans_results[i]['alert'][:80]}...")
    print(f"  Category: {kmeans_results[i]['category']}\n")

# 统计信息
print(f"LDA Topic Distribution:")
unique_lda, counts_lda = np.unique(lda_topics, return_counts=True)
for topic, count in zip(unique_lda, counts_lda):
    print(f"  {topic_labels[topic]}: {count} alerts")

print(f"\nK-means Cluster Distribution:")
unique_kmeans, counts_kmeans = np.unique(kmeans_labels, return_counts=True)
for cluster, count in zip(unique_kmeans, counts_kmeans):
    print(f"  {cluster_labels[cluster]}: {count} alerts")

print(f"\nFinal Results:")
print(f"- LDA used {optimal_lda_topics} topics")
print(f"- K-means used {optimal_kmeans_clusters} clusters")
print(f"- Both models generated top-3 keyword labels automatically")