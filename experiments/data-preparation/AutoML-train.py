# train_binary_classifier.py
import pandas as pd
import numpy as np
from flaml import AutoML
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import pickle
import os
from sklearn.preprocessing import StandardScaler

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

# df.drop(["max_repeated_target_in_contract_calls", "top_token_in_symbol", "top_token_out_symbol"], axis=1)
# df.drop(["top_token_in_symbol", "top_token_out_symbol"], axis=1)

# 5. 定义特征列（排除非特征列）
exclude_cols = {
    'address', 'category', 'is_phishing', 'first_block', 'last_block'
}
feature_cols = [col for col in df.columns if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col])]

print(f"🔍 Using {len(feature_cols)} numeric features.")

# ✅ 保存 feature_cols
with open("0114-feature_columns.pkl", "wb") as f:
    pickle.dump(feature_cols, f)
print("✅ Feature column names saved to feature_columns.pkl")

# 6. 处理缺失值（FLAML 能处理部分缺失，但最好填充）
df[feature_cols] = df[feature_cols].fillna(0)  # 或用 median/mean

# 7. （可选）下采样正样本以平衡（76万 vs 10万 → 极度不平衡）
# 方案A：保留全部正样本，训练时用 class_weight（FLAML 支持）
# 方案B：随机下采样正样本到 10万（更快，但损失信息）
# 这里我们选择 **方案A：保留全部，让 AutoML 处理不平衡**

X = df[feature_cols]
y = df['is_phishing']

scaler = StandardScaler()
X = scaler.fit_transform(X)
X = X.astype(np.float32)

# ✅ 保存 scaler
scaler_path = "0114-feature_scaler.pkl"
# with open(scaler_path, "wb") as f:
#     pickle.dump(scaler, f)
# print(f"✅ Scaler saved to {scaler_path}")

print(f"📈 Class distribution: {y.value_counts().to_dict()}")

# 8. 划分训练/测试集（分层抽样）
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# 9. 配置 AutoML
automl = AutoML()

settings = {
    "time_budget": 300,  # 20分钟（可根据需要调整）
    "metric": "roc_auc",  # 因为不平衡，AUC 比 accuracy 更好
    "task": "classification",
    "log_file_name": "flaml_log.txt",
    "eval_method": "cv",  # 交叉验证更稳
    "n_splits": 3,
    "estimator_list": ["xgboost", "catboost", "rf"],  # 主流模型
    "ensemble": True,     # 自动集成
    "seed": 42,
    # 自动处理类别不平衡
    "sample_weight": None  # FLAML 会自动根据标签分布调整
}

print("🤖 Starting AutoML training...")
automl.fit(X_train, y_train, **settings)

# 10. 评估模型
print("\n🔍 Best model:", automl.best_estimator)

# 测试集预测
y_pred = automl.predict(X_test)
y_proba = automl.predict_proba(X_test)[:, 1]

# 计算指标
auc = roc_auc_score(y_test, y_proba)
print(f"\n✅ Test AUC: {auc:.4f}")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Phishing']))

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred)
print("\n🧮 Confusion Matrix:")
print(cm)

# 11. 保存模型
model_path = "0114-binary_phishing_model.pkl"
# with open(model_path, "wb") as f:
#     pickle.dump(automl, f)
# print(f"\n💾 Model saved to {model_path}")

# 12. 保存特征重要性（如果支持）
# try:
#     importance = automl.feature_importances_
#     feat_imp = pd.DataFrame({
#         'feature': feature_cols,
#         'importance': importance
#     }).sort_values('importance', ascending=False)
#     feat_imp.to_csv("feature_importance.csv", index=False)
#     print("📈 Feature importance saved to feature_importance.csv")
#     print("\nTop 10 important features:")
#     print(feat_imp.head(10))
# except Exception as e:
#     print(f"⚠️  Could not extract feature importance: {e}")

# 13. （可选）保存测试集预测结果
# test_results = pd.DataFrame({
#     'true_label': y_test.values,
#     'predicted_label': y_pred,
#     'phishing_score': y_proba
# })
# test_results.to_csv("test_predictions.csv", index=False)
# print("🧪 Test predictions saved to test_predictions.csv")

print("\n🎉 Training completed successfully!")