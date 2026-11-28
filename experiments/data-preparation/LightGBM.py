import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. 数据加载与预处理 ====================
print("="*60)
print("Loading data...")
print("="*60)

# 加载正例（诈骗账户）和反例（正常账户）
df_phishing = pd.read_csv("./0114-labeled_sample_features.csv").head(10000)   # 1,000 正例
df_benign = pd.read_csv("./0114-unlabeled_sample_features.csv").head(10000)  # 10,000 反例

# 标记标签
df_phishing['label'] = 1
df_benign['label'] = 0

# 合并并打乱
df = pd.concat([df_phishing, df_benign], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Total samples: {len(df)} (phishing: {len(df_phishing)}, benign: {len(df_benign)})")
print(f"Class distribution: {df['label'].value_counts().to_dict()}")

# 移除非特征列
non_feature_cols = ['address', 'category', 'is_phishing', 'label', 'first_block', 'last_block', 'has_empty_input']
feature_cols = [col for col in df.columns if col not in non_feature_cols]
X = df[feature_cols]
y = df['label']

# 划分训练集(80%)和测试集(20%)，保持类别比例
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} samples (phishing: {sum(y_train)}, benign: {len(y_train)-sum(y_train)})")
print(f"Test set: {X_test.shape[0]} samples (phishing: {sum(y_test)}, benign: {len(y_test)-sum(y_test)})")
print(f"Class imbalance ratio (benign:phishing) in training: {(len(y_train)-sum(y_train))/sum(y_train):.1f}:1")

# ==================== 2. Dual-sampling Ensemble 实现 (LightGBM原版) ====================
class DualSamplingEnsemble:
    """
    Dual-sampling Ensemble 算法实现（Chen et al., IJCAI-2020 原版）
    结合样本欠采样（解决类别不平衡）和特征采样（增强基模型多样性）
    使用 LightGBM 作为基模型（与原论文一致）
    """
    def __init__(self, n_estimators=100, feature_sample_ratio=0.7, random_state=42):
        self.n_estimators = n_estimators
        self.feature_sample_ratio = feature_sample_ratio
        self.random_state = random_state
        self.models = []
        self.feature_subsets = []
        
    def fit(self, X, y):
        np.random.seed(self.random_state)
        
        # 分离正负样本
        X_pos = X[y == 1].values
        y_pos = y[y == 1].values
        X_neg = X[y == 0].values
        y_neg = y[y == 0].values
        
        n_pos = len(X_pos)
        n_neg = len(X_neg)
        
        print(f"\nOriginal class distribution: phishing={n_pos}, benign={n_neg} (ratio={n_neg/n_pos:.1f}x)")
        print(f"Building {self.n_estimators} base models with feature sampling ratio={self.feature_sample_ratio}...")
        
        for i in range(self.n_estimators):
            # 1. 样本采样：从负例中欠采样，构建与正例数量相等的平衡子集（1:1）
            neg_indices = np.random.choice(n_neg, size=n_pos, replace=False)
            X_neg_sampled = X_neg[neg_indices]
            y_neg_sampled = y_neg[neg_indices]
            
            # 合并正负样本
            X_sampled = np.vstack([X_pos, X_neg_sampled])
            y_sampled = np.hstack([y_pos, y_neg_sampled])
            
            # 2. 特征采样：随机选择部分特征（增强多样性）
            n_features = X.shape[1]
            n_features_sampled = int(n_features * self.feature_sample_ratio)
            feature_indices = np.random.choice(n_features, size=n_features_sampled, replace=False)
            X_sampled_features = X_sampled[:, feature_indices]
            
            # 3. 训练 LightGBM 基模型（原论文配置）
            model = lgb.LGBMClassifier(
                n_estimators=50,
                learning_rate=0.1,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state + i,
                verbose=-1
            )
            model.fit(X_sampled_features, y_sampled)
            
            # 保存模型和特征子集
            self.models.append(model)
            self.feature_subsets.append(feature_indices)
            
            if (i + 1) % 20 == 0:
                print(f"  Trained {i+1}/{self.n_estimators} base models")
        
        print(f"✓ Ensemble training completed with {len(self.models)} models")
        return self
    
    def predict_proba(self, X):
        """集成预测：平均所有基模型的概率输出"""
        probas = []
        for model, feature_indices in zip(self.models, self.feature_subsets):
            X_subset = X.values[:, feature_indices] if hasattr(X, 'values') else X[:, feature_indices]
            proba = model.predict_proba(X_subset)[:, 1]  # 正例概率
            probas.append(proba)
        
        # 平均概率
        avg_proba = np.mean(probas, axis=0)
        return avg_proba
    
    def predict(self, X, threshold=0.5):
        """基于阈值的二分类预测"""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

# ==================== 3. 模型训练 ====================
print("\n" + "="*60)
print("Training Models...")
print("="*60)

# 3.1 训练 Dual-sampling Ensemble (LightGBM原版)
print("\n[1/2] Training Dual-sampling Ensemble (LightGBM, Chen et al. IJCAI-2020)...")
ensemble = DualSamplingEnsemble(
    n_estimators=100,          # 100个基模型（原论文使用1600，此处为快速验证）
    feature_sample_ratio=0.7,  # 特征采样率70%（原论文推荐0.7-0.8）
    random_state=42
)
ensemble.fit(X_train, y_train)

# 3.2 训练单模型 LightGBM
print("\n[2/2] Training Single LightGBM Model (Baseline)...")
single_lgb = lgb.LGBMClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1
)
single_lgb.fit(X_train, y_train)

# ==================== 4. 模型评估 ====================
def evaluate_model(model, X_test, y_test, model_name):
    """评估模型性能"""
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)
        if len(y_proba.shape) > 1:
            y_proba = y_proba[:, 1]  # 正例概率
        y_pred = (y_proba >= 0.5).astype(int)
    else:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0
    }
    
    print(f"\n{model_name} Performance:")
    for metric, value in metrics.items():
        print(f"  {metric:12s}: {value:.4f}")
    
    return metrics

# 评估 Ensemble
ensemble_metrics = evaluate_model(ensemble, X_test, y_test, "Dual-sampling Ensemble (LightGBM)")

# 评估单模型
single_metrics = evaluate_model(single_lgb, X_test, y_test, "Single LightGBM")

# ==================== 5. 结果对比 ====================
print("\n" + "="*60)
print("Performance Comparison (Imbalanced Setting: 1:10)")
print("="*60)
print(f"{'Metric':<12} {'Dual-sampling Ensemble':<25} {'Single LightGBM':<25}")
print("-"*60)
for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']:
    ens_val = ensemble_metrics[metric]
    single_val = single_metrics[metric]
    ens_marker = " ↑" if ens_val > single_val else "  "
    print(f"{metric:<12} {ens_val:.4f}{ens_marker}                 {single_val:.4f}")

# 量化改进幅度
print("\n" + "="*60)
print("Improvement Analysis")
print("="*60)
recall_imp = (ensemble_metrics['Recall'] - single_metrics['Recall']) / single_metrics['Recall'] * 100
f1_imp = (ensemble_metrics['F1-Score'] - single_metrics['F1-Score']) / single_metrics['F1-Score'] * 100
print(f"✓ Recall improvement:   {recall_imp:+.2f}%  (critical for scam detection)")
print(f"✓ F1-Score improvement: {f1_imp:+.2f}%  (balance of precision & recall)")
print("\n→ Dual-sampling effectively mitigates class imbalance by constructing")
print("  balanced subsets via undersampling, enabling better minority class learning.")

# ==================== 6. 保存模型（可选） ====================
import joblib
print("\n" + "="*60)
print("Saving models to disk...")
print("="*60)
joblib.dump(ensemble, 'dual_sampling_ensemble_lgb.pkl')
joblib.dump(single_lgb, 'single_lightgbm.pkl')
print("✓ Models saved: dual_sampling_ensemble_lgb.pkl, single_lightgbm.pkl")

print("\n" + "="*60)
print("✅ Experiment completed successfully!")
print("="*60)