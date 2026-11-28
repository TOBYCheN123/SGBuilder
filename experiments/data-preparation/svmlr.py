import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
import time
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. 数据加载与预处理 ====================
print("="*70)
print("Loading and Preprocessing Data (Balanced Setting: 1:1)")
print("="*70)

# 加载正例（诈骗账户）和反例（正常账户）
df_phishing = pd.read_csv("./0114-labeled_sample_features.csv").head(10000)   # 10,000 正例
df_benign = pd.read_csv("./0114-unlabeled_sample_features.csv").head(10000)   # 10,000 反例

# 标记标签
df_phishing['label'] = 1
df_benign['label'] = 0

# 合并并打乱
df = pd.concat([df_phishing, df_benign], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Total samples: {len(df)} (phishing: {len(df_phishing)}, benign: {len(df_benign)})")
print(f"Class distribution: {df['label'].value_counts().to_dict()}")

# 移除非特征列
non_feature_cols =  ['address', 'category', 'is_phishing', 'label', 'first_block', 'last_block', 'has_empty_input']
feature_cols = [col for col in df.columns if col not in non_feature_cols]
X = df[feature_cols].copy()
y = df['label'].copy()

# 初步检查
nan_count = X.isnull().sum().sum()
inf_count = np.isinf(X.values).sum()
max_val = X.abs().max().max()
print(f"\nRaw data check:")
print(f"  NaN values: {nan_count}")
print(f"  Inf values: {inf_count}")
print(f"  Max absolute value: {max_val:.2e}")

# 划分训练集(80%)和测试集(20%)，保持类别比例
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples (phishing: {sum(y_train)}, benign: {len(y_train)-sum(y_train)})")
print(f"Test set: {X_test.shape[0]} samples (phishing: {sum(y_test)}, benign: {len(y_test)-sum(y_test)})")

# ==================== 2. 三重数据清洗 ====================
def clean_data(X, is_train=True, imputer=None, scaler=None, clip_threshold=1e15):
    """
    三重清洗：1) 替换Inf  2) 裁剪极大值  3) 填充缺失值
    """
    # 创建副本
    X_clean = X.copy().values.astype(np.float64)  # 强制转为float64避免精度问题
    
    # 步骤1: 替换无穷大为NaN
    X_clean[np.isinf(X_clean)] = np.nan
    
    # 步骤2: 裁剪极大值（防止float32溢出）
    # 阈值1e15：以太坊最大合理值（1.2亿ETH * 1e18 wei = 1.2e26 wei，但统计特征通常<1e20）
    # 保守设置1e15避免异常值
    X_clean = np.clip(X_clean, -clip_threshold, clip_threshold)
    
    # 步骤3: 填充缺失值
    if is_train:
        imputer = SimpleImputer(strategy='mean')
        X_imputed = imputer.fit_transform(X_clean)
    else:
        X_imputed = imputer.transform(X_clean)
    
    # 步骤4: 标准化（仅用于SVM/LR）
    if is_train:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)
    else:
        X_scaled = scaler.transform(X_imputed)
    
    return X_imputed, X_scaled, imputer, scaler

# 清洗训练集
X_train_imputed, X_train_scaled, imputer, scaler = clean_data(X_train, is_train=True)

# 清洗测试集
X_test_imputed, X_test_scaled, _, _ = clean_data(X_test, is_train=False, imputer=imputer, scaler=scaler)

# 验证清洗结果
print(f"\nAfter cleaning:")
print(f"  NaN in X_train: {np.isnan(X_train_imputed).sum()}")
print(f"  Inf in X_train: {np.isinf(X_train_imputed).sum()}")
print(f"  Max abs value (train): {np.abs(X_train_imputed).max():.2e}")
print(f"  Max abs value (test):  {np.abs(X_test_imputed).max():.2e}")

# ==================== 3. 模型定义与训练 ====================
def train_and_evaluate(model_name, model, X_train, X_test, y_train, y_test):
    """训练并评估单个模型"""
    print(f"\n[Training] {model_name}...")
    start_time = time.time()
    
    try:
        # 训练（增加异常捕获）
        if isinstance(model, xgb.XGBClassifier):
            model.fit(X_train, y_train, verbose=False)
        else:
            model.fit(X_train, y_train)
    except Exception as e:
        print(f"  ✗ Training failed: {e}")
        return None
    
    train_time = time.time() - start_time
    
    # 预测
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
    else:
        y_pred = model.predict(X_test)
        y_proba = None
    
    # 评估
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0,
        'Train_Time(s)': train_time
    }
    
    return metrics

# 定义5种模型
models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    'SVM (RBF Kernel)': SVC(
        probability=True,
        kernel='rbf',
        C=1.0,
        gamma='scale',
        random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=1
    ),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    ),
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        verbose=-1
    )
}

# ==================== 4. 模型训练与评估 ====================
print("\n" + "="*70)
print("Training and Evaluating Models")
print("="*70)

results = {}
for name, model in models.items():
    # SVM/LR用标准化数据，树模型用清洗后原始数据
    if 'Logistic' in name or 'SVM' in name:
        metrics = train_and_evaluate(name, model, X_train_scaled, X_test_scaled, y_train, y_test)
    else:
        metrics = train_and_evaluate(name, model, X_train_imputed, X_test_imputed, y_train, y_test)
    
    if metrics is not None:
        results[name] = metrics
        print(f"  ✓ {name} completed in {metrics['Train_Time(s)']:.2f}s | F1: {metrics['F1-Score']:.4f}")
    else:
        print(f"  ✗ {name} failed")

# ==================== 5. 结果对比 ====================
if results:
    print("\n" + "="*70)
    print("Performance Comparison (Balanced Setting: 1:1)")
    print("="*70)
    
    # 按 F1-Score 排序
    sorted_models = sorted(results.items(), key=lambda x: x[1]['F1-Score'], reverse=True)
    
    # 打印表格
    header = f"{'Model':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUC':<10} {'Time(s)':<8}"
    print(header)
    print("-"*70)
    for i, (name, metrics) in enumerate(sorted_models):
        marker = " ← Best" if i == 0 else ""
        print(f"{name:<25} {metrics['Accuracy']:<10.4f} {metrics['Precision']:<10.4f} "
              f"{metrics['Recall']:<10.4f} {metrics['F1-Score']:<10.4f} {metrics['AUC']:<10.4f} "
              f"{metrics['Train_Time(s)']:<8.2f}{marker}")
    
    # 保存结果
    results_df = pd.DataFrame(results).T.round(4)
    results_df.to_csv('ml_model_comparison_balanced_10k_10k.csv')
    print("\n✓ Results saved to: ml_model_comparison_balanced_10k_10k.csv")
else:
    print("\n✗ No models trained successfully. Check data cleaning steps.")

print("\n" + "="*70)
print("✅ Experiment completed!")
print("="*70)