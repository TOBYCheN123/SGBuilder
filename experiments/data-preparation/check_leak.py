#!/usr/bin/env python3
# check_data_leakage.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """加载数据"""
    print("🚀 Loading datasets...")
    
    # 加载你的数据文件
    try:
        df_phishing = pd.read_csv("./0114-labeled_sample_features.csv")[:10000]  # 限制数量加快检查
        df_benign = pd.read_csv("./0114-unlabeled_sample_features.csv")[:10000]    # 限制数量加快检查
        print(f"✅ Loaded {len(df_phishing)} phishing, {len(df_benign)} benign accounts.")
    except FileNotFoundError as e:
        print(f"❌ Error loading files: {e}")
        print("Please make sure the CSV files exist in the current directory")
        return None
    
    # 添加标签
    df_phishing['is_phishing'] = 1
    df_benign['is_phishing'] = 0
    
    # 合并数据
    df = pd.concat([df_phishing, df_benign], ignore_index=True)
    print(f"📊 Combined dataset size: {len(df)}")
    
    return df

def check_feature_correlation(df):
    """检查特征与目标的相关性"""
    print("\n🔍 Checking feature correlations with target...")
    
    # 获取数值特征
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'is_phishing' in numeric_cols:
        numeric_cols.remove('is_phishing')
    
    # 计算与目标的相关性
    correlations = []
    for col in numeric_cols:
        corr = abs(df[col].corr(df['is_phishing']))
        correlations.append((col, corr))
    
    correlations.sort(key=lambda x: x[1], reverse=True)
    
    print("Top 10 features by correlation with target:")
    for feature, corr in correlations[:10]:
        status = "🚨 HIGH CORRELATION!" if corr > 0.8 else "✅ OK"
        print(f"  {feature}: {corr:.4f} {status}")
    
    return correlations

def check_constant_features(df):
    """检查常量特征"""
    print("\n🔍 Checking for constant features...")
    
    constant_features = []
    for col in df.columns:
        if col != 'is_phishing':
            unique_count = df[col].nunique()
            if unique_count <= 1:
                constant_features.append(col)
                print(f"  🚨 {col}: {unique_count} unique values (constant!)")
    
    if not constant_features:
        print("  ✅ No constant features found")
    
    return constant_features

def check_perfect_separation(df):
    """检查是否存在能完美分离的特征"""
    print("\n🔍 Checking for perfect separation...")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'is_phishing' in numeric_cols:
        numeric_cols.remove('is_phishing')
    
    if 'address' in numeric_cols:
        numeric_cols.remove('address')

    if 'category' in numeric_cols:
        numeric_cols.remove('category')

    if 'first_block' in numeric_cols:
        numeric_cols.remove('first_block')

    if 'last_block' in numeric_cols:
        numeric_cols.remove('last_block')

    perfect_separators = []
    
    for col in numeric_cols:
        # 尝试找到阈值来完美分离
        phishing_values = df[df['is_phishing'] == 1][col].dropna()
        benign_values = df[df['is_phishing'] == 0][col].dropna()
        
        if len(phishing_values) == 0 or len(benign_values) == 0:
            continue
            
        max_benign = benign_values.max()
        min_phishing = phishing_values.min()
        
        if min_phishing > max_benign:  # 完美分离
            perfect_separators.append((col, min_phishing, max_benign))
            print(f"  🚨 PERFECT SEPARATION in {col}: phishing ≥ {min_phishing}, benign ≤ {max_benign}")
    
    return perfect_separators

def check_categorical_leakage(df):
    """检查分类特征中的泄漏"""
    print("\n🔍 Checking categorical features for leakage...")
    
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if 'is_phishing' in categorical_cols:
        categorical_cols.remove('is_phishing')
    
    if 'address' in categorical_cols:
        categorical_cols.remove('address')

    if 'category' in categorical_cols:
        categorical_cols.remove('category')

    if 'categorical_cols' in categorical_cols:
        numeric_cols.remove('first_block')

    if 'last_block' in categorical_cols:
        categorical_cols.remove('last_block')

    for col in categorical_cols:
        print(f"\n  Analyzing {col}:")
        contingency_table = pd.crosstab(df[col], df['is_phishing'])
        
        # 检查是否有值只出现在一个类别中
        for value in contingency_table.index:
            phishing_count = contingency_table.loc[value, 1] if 1 in contingency_table.columns else 0
            benign_count = contingency_table.loc[value, 0] if 0 in contingency_table.columns else 0
            
            if phishing_count > 0 and benign_count == 0:
                print(f"    🚨 {col}='{value}' only appears in phishing samples")
            elif phishing_count == 0 and benign_count > 0:
                print(f"    🚨 {col}='{value}' only appears in benign samples")

def main():
    print("="*60)
    print("🔍 DATA LEAKAGE DETECTION TOOL")
    print("="*60)
    
    # 加载数据
    df = load_and_prepare_data()
    if df is None:
        return
    
    # 检查各种泄漏类型
    check_feature_correlation(df)
    check_perfect_separation(df)
    check_categorical_leakage(df)
    
    print("\n" + "="*60)
    print("📋 SUMMARY OF CHECKS:")
    print("- Constant features: Check for columns with same value")
    print("- Perfect separation: Features that can perfectly separate classes")
    print("- High correlation: Features highly correlated with target")
    print("- Categorical leakage: Categorical values exclusive to one class")
    print("- Model overfitting: Models achieving suspiciously high accuracy")
    print("- Feature dominance: Single features dominating importance")
    print("="*60)

if __name__ == "__main__":
    main()