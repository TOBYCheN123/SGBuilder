# evaluate_model_by_category.py
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def load_model_and_data():
    """加载训练好的模型和数据"""
    print("🚀 Loading model and data...")
    
    # 加载模型
    with open("binary_phishing_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded")
    
    # 加载特征列
    with open("feature_columns.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    print(f"✅ Feature columns loaded ({len(feature_cols)} features)")
    
    # 加载标准化器
    with open("feature_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    print("✅ Scaler loaded")
    
    # 加载数据
    df_phishing = pd.read_csv("./phishing_features.csv")
    df_benign = pd.read_csv("./unlabeled_sample_features.csv")
    
    # 为良性数据添加category列（假设为'benign'）
    df_benign['category'] = 'benign'
    
    # 添加标签
    df_phishing['is_phishing'] = 1
    df_benign['is_phishing'] = 0
    
    # 合并数据
    df = pd.concat([df_phishing, df_benign], ignore_index=True)
    
    # 选择特征列
    exclude_cols = {'address', 'category', 'is_phishing', 'first_block', 'last_block'}
    available_feature_cols = [col for col in feature_cols if col in df.columns]
    
    print(f"✅ Data loaded: {len(df)} samples, {df['category'].nunique()} categories")
    
    return model, scaler, available_feature_cols, df

def evaluate_by_category(model, scaler, feature_cols, df):
    """按category评估模型AUC"""
    print("\n📊 Evaluating model performance by category...")
    
    # 获取所有category
    categories = df['category'].unique()
    results = []
    
    print(f"Found categories: {list(categories)}")
    print("-" * 80)
    
    for category in categories:
        print(f"\n🔍 Processing category: {category}")
        
        # 筛选当前category的数据
        cat_data = df[df['category'] == category].copy()
        
        if len(cat_data) == 0:
            print(f"  ⚠️  No data for category: {category}")
            continue
            
        # 检查正负样本分布
        label_dist = cat_data['is_phishing'].value_counts()
        print(f"  📊 Samples: {len(cat_data)}, Labels: {dict(label_dist)}")
        
        # 如果某个类别只有一种标签，无法计算AUC
        if len(label_dist) < 2:
            print(f"  ❌ Cannot calculate AUC - only one class present: {label_dist.index.tolist()[0]}")
            results.append({
                'category': category,
                'total_samples': len(cat_data),
                'phishing_samples': label_dist.get(1, 0),
                'benign_samples': label_dist.get(0, 0),
                'auc_score': np.nan,
                'status': 'insufficient_data'
            })
            continue
        
        # 准备特征和标签
        X_cat = cat_data[feature_cols].fillna(0)
        y_cat = cat_data['is_phishing']
        
        # 标准化
        X_cat_scaled = scaler.transform(X_cat.values.astype(np.float32))
        
        # 预测概率
        try:
            y_proba = model.predict_proba(X_cat_scaled)[:, 1]
            
            # 计算AUC
            auc = roc_auc_score(y_cat, y_proba)
            
            results.append({
                'category': category,
                'total_samples': len(cat_data),
                'phishing_samples': label_dist.get(1, 0),
                'benign_samples': label_dist.get(0, 0),
                'auc_score': auc,
                'status': 'success'
            })
            
            print(f"  ✅ AUC: {auc:.4f}")
            
        except Exception as e:
            print(f"  ❌ Error calculating AUC: {str(e)}")
            results.append({
                'category': category,
                'total_samples': len(cat_data),
                'phishing_samples': label_dist.get(1, 0),
                'benign_samples': label_dist.get(0, 0),
                'auc_score': np.nan,
                'status': 'error'
            })
    
    return pd.DataFrame(results)

def print_detailed_results(results_df):
    """打印详细结果"""
    print("\n" + "="*80)
    print("📋 DETAILED EVALUATION RESULTS BY CATEGORY")
    print("="*80)
    
    # 按AUC排序（排除NaN值）
    valid_results = results_df[results_df['auc_score'].notna()].sort_values('auc_score', ascending=False)
    
    if len(valid_results) > 0:
        print("\n📊 Valid Categories (AUC > 0.5):")
        print("-" * 60)
        for _, row in valid_results.iterrows():
            status_icon = "🟢" if row['auc_score'] >= 0.7 else "🟡" if row['auc_score'] >= 0.6 else "🔴"
            print(f"{status_icon} {row['category']:<20} | AUC: {row['auc_score']:.4f} | "
                  f"Total: {row['total_samples']:<6} | Phishing: {row['phishing_samples']:<4} | "
                  f"Benign: {row['benign_samples']:<4}")
        
        print(f"\n📈 Overall Statistics:")
        print(f"   Total categories: {len(results_df)}")
        print(f"   Valid categories: {len(valid_results)}")
        print(f"   Average AUC: {valid_results['auc_score'].mean():.4f}")
        print(f"   Best AUC: {valid_results['auc_score'].max():.4f} ({valid_results.iloc[0]['category']})")
        print(f"   Worst AUC: {valid_results['auc_score'].min():.4f} ({valid_results.iloc[-1]['category']})")
    else:
        print("❌ No valid AUC scores found!")
    
    # 显示有问题的类别
    invalid_results = results_df[results_df['auc_score'].isna()]
    if len(invalid_results) > 0:
        print(f"\n⚠️  Categories with issues: {len(invalid_results)}")
        for _, row in invalid_results.iterrows():
            print(f"   {row['category']}: {row['status']} ({row['total_samples']} samples)")

def save_results(results_df):
    """保存结果到CSV"""
    results_df.to_csv("category_evaluation_results.csv", index=False)
    print(f"\n💾 Results saved to category_evaluation_results.csv")

def main():
    """主函数"""
    print("🎯 Model Evaluation by Category")
    print("="*50)
    
    try:
        # 加载模型和数据
        model, scaler, feature_cols, df = load_model_and_data()
        
        # 按category评估
        results_df = evaluate_by_category(model, scaler, feature_cols, df)
        
        # 打印详细结果
        print_detailed_results(results_df)
        
        # 保存结果
        save_results(results_df)
        
        print(f"\n🎉 Evaluation completed successfully!")
        
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("   Please make sure you have the following files:")
        print("   - binary_phishing_model.pkl")
        print("   - feature_columns.pkl") 
        print("   - feature_scaler.pkl")
        print("   - phishing_features.csv")
        print("   - unlabeled_sample_features.csv")
    except Exception as e:
        print(f"❌ Error during evaluation: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()