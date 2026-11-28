# model_comparison_fixed.py
import pandas as pd
import numpy as np
from flaml import AutoML
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
import time

print("🚀 Loading datasets...")

# 1. 加载正样本（钓鱼）
df_phishing = pd.read_csv("./0114-labeled_sample_features.csv")[:10000]
print(f"✅ Loaded {len(df_phishing)} phishing accounts.")

# 2. 加载负样本（良性活跃账户）
df_benign = pd.read_csv("./0114-unlabeled_sample_features.csv")[:10000]
print(f"✅ Loaded {len(df_benign)} benign accounts.")

# 3. 添加标签
df_phishing['is_phishing'] = 1
df_benign['is_phishing'] = 0

# 4. 合并数据集
df = pd.concat([df_phishing, df_benign], ignore_index=True)
print(f"📊 Combined dataset size: {len(df)}")

# 5. 加载特征列
feature_cols_path = "0114-feature_columns.pkl"
if os.path.exists(feature_cols_path):
    with open(feature_cols_path, "rb") as f:
        feature_cols = pickle.load(f)
    print(f"✅ Loaded feature columns from {feature_cols_path}")
else:
    print(f"❌ Feature columns file {feature_cols_path} not found!")
    exit()

# 6. 选择特征列并处理缺失值
X = df[feature_cols].copy()
y = df['is_phishing']

# 7. 处理无穷大和过大的值
print("🔍 Checking for infinite or very large values...")
X = X.replace([np.inf, -np.inf], np.nan)  # 替换无穷大为NaN
X = X.fillna(0)  # 填充NaN为0

# 检查是否有过大的数值
X = X.astype(np.float64)  # 先转换为float64
X = X.clip(lower=-1e10, upper=1e10)  # 限制数值范围

print(f"📊 Data shape: {X.shape}")
print(f"📈 Class distribution: {y.value_counts().to_dict()}")

# 8. 加载已有的标准化器
scaler_path = "0114-feature_scaler.pkl"
if os.path.exists(scaler_path):
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    print(f"✅ Loaded scaler from {scaler_path}")
else:
    print(f"❌ Scaler file {scaler_path} not found!")
    exit()

# 9. 标准化数据
try:
    X_scaled = scaler.transform(X.astype(np.float32))
except ValueError as e:
    print(f"❌ Error in scaling: {e}")
    # 如果还是有问题，重新拟合一个新的标准化器
    print("🔄 Fitting new scaler with cleaned data...")
    scaler_new = StandardScaler()
    X_scaled = scaler_new.fit_transform(X.astype(np.float32))
    print("✅ New scaler fitted successfully")

# 10. 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# 11. 加载现有的模型
existing_model_path = "0114-binary_phishing_model.pkl"
if os.path.exists(existing_model_path):
    with open(existing_model_path, "rb") as f:
        existing_automl = pickle.load(f)
    print(f"✅ Loaded existing AutoML model from {existing_model_path}")
else:
    print(f"❌ Existing model file {existing_model_path} not found!")
    exit()

# 12. 创建其他模型
other_models = {
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
    'CatBoost': CatBoostClassifier(random_state=42, verbose=False),
    'RandomForest': RandomForestClassifier(random_state=42, n_estimators=100),
    'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(random_state=42, probability=True),
    'NaiveBayes': GaussianNB()
}

# 13. 训练其他模型
trained_models = {}
print("\n🚀 Training additional models...")

for name, model in other_models.items():
    print(f"--- Training {name} ---")
    start_time = time.time()
    
    try:
        model.fit(X_train, y_train)
        trained_models[name] = model
        end_time = time.time()
        print(f"✅ {name} completed in {end_time - start_time:.2f}s")
    except Exception as e:
        print(f"❌ {name} failed: {str(e)}")

# 14. 将所有模型加入对比列表
all_models = {
    'Existing_AutoML': existing_automl,
    **trained_models
}

# 15. 存储结果
results = []

print("\n🚀 Evaluating all models...")

for name, model in all_models.items():
    print(f"\n--- Evaluating {name} ---")
    
    try:
        if name == 'Existing_AutoML':
            # FLAML AutoML模型
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            # 其他sklearn模型
            y_pred = model.predict(X_test)
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)[:, 1]
            else:
                # 对于不支持predict_proba的模型，使用决策函数
                y_proba = model.decision_function(X_test)
                # 归一化到0-1范围
                y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())
        
        # 计算评估指标
        auc = roc_auc_score(y_test, y_proba)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results.append({
            'Model': name,
            'AUC': auc,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1_Score': f1
        })
        
        print(f"✅ {name} - AUC: {auc:.4f}, Accuracy: {accuracy:.4f}")
        
    except Exception as e:
        print(f"❌ {name} evaluation failed: {str(e)}")
        continue

# 16. 显示结果汇总
print("\n" + "="*80)
print("📊 MODEL COMPARISON RESULTS (vs Existing Model)")
print("="*80)

if results:
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('AUC', ascending=False)

    print(results_df.round(4))

    print("\n" + "="*80)
    print("🏆 PERFORMANCE RANKING")
    print("="*80)
    
    for idx, row in results_df.iterrows():
        print(f"{idx+1}. {row['Model']}: AUC={row['AUC']:.4f}, Acc={row['Accuracy']:.4f}")

    # 保存结果
    results_df.to_csv("model_comparison_vs_existing.csv", index=False)
    print(f"\n💾 Results saved to model_comparison_vs_existing.csv")
    
    print(f"\n🏆 Best model: {results_df.iloc[0]['Model']} (AUC: {results_df.iloc[0]['AUC']:.4f})")
    
    # 显示现有模型的排名
    existing_result = results_df[results_df['Model'] == 'Existing_AutoML']
    if not existing_result.empty:
        rank = results_df[results_df['AUC'] >= existing_result.iloc[0]['AUC']].shape[0]
        print(f"📊 Your existing model ranked #{rank} out of {len(results_df)} models")
        print(f"📊 Existing model AUC: {existing_result.iloc[0]['AUC']:.4f}")

else:
    print("❌ No models were evaluated successfully")

print("\n🎉 Model comparison completed successfully!")