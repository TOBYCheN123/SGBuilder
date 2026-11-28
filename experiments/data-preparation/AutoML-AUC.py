# evaluate_model_by_category.py
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
import warnings
import argparse
import re
warnings.filterwarnings('ignore')

def load_model_and_data():
    """加载训练好的模型和数据"""
    print("🚀 Loading model and data...")
    
    # 加载模型
    with open("/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/WeightedAPPR/utils/binary_phishing_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded")
    
    # 加载特征列
    with open("/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/WeightedAPPR/utils/feature_columns.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    print(f"✅ Feature columns loaded ({len(feature_cols)} features)")
    
    # 加载标准化器
    with open("/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/WeightedAPPR/utils/feature_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    print("✅ Scaler loaded")
    
    # 加载数据
    df_phishing = pd.read_csv("./phishing_features.csv")
    df_benign = pd.read_csv("./unlabeled_sample_features.csv")
    
    # 为良性数据添加category列（假设为'benign'）
    df_benign['category'] = 'benign'
    df_benign['is_phishing'] = 0  # 良性标签
    
    # 为钓鱼数据添加标签
    df_phishing['is_phishing'] = 1
    
    print(f"✅ Data loaded: {len(df_phishing)} phishing samples, {len(df_benign)} benign samples")
    
    return model, scaler, feature_cols, df_phishing, df_benign

def clean_data(X):
    """清理数据：处理无穷大、NaN和超大值"""
    # 替换无穷大值为NaN
    X = np.where(np.isinf(X), np.nan, X)
    
    # 替换超大值为合理的上下界
    max_val = 1e10
    X = np.clip(X, -max_val, max_val)
    
    # 用0填充NaN
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    return X

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

def evaluate_single_category(model, scaler, feature_cols, cat_data, benign_data, category_name):
    """评估单个category的AUC"""
    print(f"\n🔍 Processing category: {category_name}")
    
    if len(cat_data) == 0:
        print(f"  ⚠️  No data for category: {category_name}")
        return {
            'category': category_name,
            'phishing_samples': 0,
            'benign_samples': 0,
            'auc_score': np.nan,
            'status': 'no_data'
        }
    
    # 确定样本数量（使用较小的那个作为基准）
    n_samples = min(len(cat_data), len(benign_data))
    
    print(f"  📊 Category samples: {len(cat_data)} -> using {n_samples}")
    print(f"  📊 Benign samples: {len(benign_data)} -> using {n_samples}")
    
    # 随机采样等量的category数据和benign数据
    cat_sample = resample(cat_data, n_samples=n_samples, random_state=42)
    benign_sample = resample(benign_data, n_samples=n_samples, random_state=42)
    
    # 合并数据
    eval_data = pd.concat([cat_sample, benign_sample], ignore_index=True)
    
    # 准备特征和标签
    X_eval = eval_data[feature_cols].fillna(0)
    y_eval = eval_data['is_phishing']
    
    # 检查并清理数据
    X_eval_values = X_eval.values.astype(np.float64)  # 使用float64先处理
    
    # 检查是否有无穷大或NaN
    if np.any(np.isinf(X_eval_values)) or np.any(np.isnan(X_eval_values)):
        print(f"  ⚠️  Found inf/NaN values, cleaning data...")
        X_eval_values = clean_data(X_eval_values)
    
    # 标准化
    try:
        X_eval_scaled = scaler.transform(X_eval_values)
        
        # 再次检查标准化后的数据
        if np.any(np.isinf(X_eval_scaled)) or np.any(np.isnan(X_eval_scaled)):
            print(f"  ⚠️  Found inf/NaN after scaling, cleaning again...")
            X_eval_scaled = clean_data(X_eval_scaled)
        
        # 转换为float32（但保持在合理范围内）
        X_eval_scaled = X_eval_scaled.astype(np.float32)
        
    except ValueError as e:
        print(f"  ❌ Error during scaling: {str(e)}")
        return {
            'category': category_name,
            'phishing_samples': n_samples,
            'benign_samples': n_samples,
            'total_samples': n_samples * 2,
            'auc_score': np.nan,
            'status': 'scaling_error'
        }
    
    # 预测概率
    try:
        y_proba = model.predict_proba(X_eval_scaled)[:, 1]
        
        # 检查预测结果是否有问题
        if np.any(np.isnan(y_proba)) or np.any(np.isinf(y_proba)):
            print(f"  ⚠️  Found inf/NaN in predictions, using alternative approach...")
            # 尝试使用predict方法
            y_pred = model.predict(X_eval_scaled)
            # 为二分类问题创建一个简单的概率估计
            y_proba = np.where(y_pred == 1, 0.9, 0.1)
        
        # 计算AUC
        auc = roc_auc_score(y_eval, y_proba)
        
        # 添加预测结果到eval_data中
        eval_data_copy = eval_data.copy()
        eval_data_copy['predicted_probability'] = y_proba
        
        # 输出到CSV文件
        safe_category_name = re.sub(r'[^\w\-_\. ]', '_', category_name)
        csv_filename = f"./AUC-result/{safe_category_name}_predictions.csv"
        eval_data_copy[['address', 'predicted_probability', 'is_phishing']].to_csv(csv_filename, index=False)
        print(f"  📁 Saved predictions to: {csv_filename}")
        
        # 筛选概率大于50%的地址，输出到TXT文件
        high_prob_addresses = eval_data_copy[eval_data_copy['predicted_probability'] > 0.5]['address']
        txt_filename = f"./AUC-result/{safe_category_name}_high_prob_addresses.txt"
        
        with open(txt_filename, 'w', encoding='utf-8') as f:
            for address in high_prob_addresses:
                f.write(f"{address}\n")
        
        print(f"  📁 Saved high probability addresses to: {txt_filename}")
        print(f"  📊 Number of high probability addresses (>50%): {len(high_prob_addresses)}")
        
        result = {
            'category': category_name,
            'phishing_samples': n_samples,
            'benign_samples': n_samples,
            'total_samples': n_samples * 2,
            'auc_score': auc,
            'status': 'success',
            'output_csv': csv_filename,
            'output_txt': txt_filename,
            'high_prob_count': len(high_prob_addresses)
        }
        
        print(f"  ✅ AUC: {auc:.4f}")
        return result
        
    except Exception as e:
        print(f"  ❌ Error calculating AUC: {str(e)}")
        return {
            'category': category_name,
            'phishing_samples': n_samples,
            'benign_samples': n_samples,
            'total_samples': n_samples * 2,
            'auc_score': np.nan,
            'status': 'prediction_error'
        }

def evaluate_by_category(model, scaler, feature_cols, df_phishing, df_benign, categories):
    """按category评估模型AUC"""
    print("\n📊 Evaluating model performance by category...")
    print(f"Using {len(df_benign)} benign samples as negative class for all evaluations")
    
    # 获取所有钓鱼数据的categories
    if categories == ['ALL']:
        categories = df_phishing['category'].unique()
    results = []
    
    print(f"Found {len(categories)} categories: {list(categories)}")
    print("-" * 80)
    
    for category in categories:
        # 筛选当前category的数据
        cat_data = df_phishing[df_phishing['category'] == category].copy()
        
        # 评估该category
        result = evaluate_single_category(model, scaler, feature_cols, cat_data, df_benign, category)
        results.append(result)
    
    return pd.DataFrame(results)

def print_detailed_results(results_df):
    """打印详细结果"""
    print("\n" + "="*80)
    print("📋 DETAILED EVALUATION RESULTS BY CATEGORY")
    print("="*80)
    
    # 按AUC排序（排除NaN值）
    valid_results = results_df[results_df['auc_score'].notna()].sort_values('auc_score', ascending=False)
    
    if len(valid_results) > 0:
        print("\n📊 Category Performance (sorted by AUC):")
        print("-" * 80)
        print(f"{'Category':<20} | {'AUC':<8} | {'Phishing':<10} | {'Benign':<10} | {'Total':<10}")
        print("-" * 80)
        
        for _, row in valid_results.iterrows():
            status_icon = "🟢" if row['auc_score'] >= 0.7 else "🟡" if row['auc_score'] >= 0.6 else "🔴"
            print(f"{status_icon} {row['category']:<19} | {row['auc_score']:<8.4f} | "
                  f"{row['phishing_samples']:<10} | {row['benign_samples']:<10} | {row['total_samples']:<10}")
        
        print(f"\n📈 Overall Statistics:")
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
            print(f"   {row['category']}: {row['status']}")

def save_results(results_df):
    """保存结果到CSV"""
    results_df.to_csv("category_evaluation_results.csv", index=False)
    print(f"\n💾 Results saved to category_evaluation_results.csv")
    
    # 同时保存详细的结果说明
    with open("evaluation_report.txt", "w") as f:
        f.write("Model Evaluation by Category\n")
        f.write("="*50 + "\n\n")
        f.write(f"Total categories evaluated: {len(results_df)}\n")
        f.write(f"Valid evaluations: {results_df['auc_score'].notna().sum()}\n")
        f.write(f"Average AUC: {results_df['auc_score'].mean():.4f}\n\n")
        
        if len(results_df) > 0:
            f.write("Detailed Results:\n")
            for _, row in results_df.iterrows():
                f.write(f"  {row['category']}: AUC = {row['auc_score']:.4f}, "
                       f"Samples = {row['total_samples']}\n")

def main():
    """主函数"""
    print("🎯 Model Evaluation by Category (Each category vs Benign)")
    print("="*60)
    
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description='Model Evaluation by Category')
    parser.add_argument('--categories', nargs='+', required=True, 
                       help='List of categories to evaluate (space-separated)')
    
    args = parser.parse_args()
    categories = args.categories
    
    print(f"📋 Categories to evaluate: {categories}")
    
    try:
        # 加载模型和数据
        model, scaler, feature_cols, df_phishing, df_benign = load_model_and_data()
        
        # 按category评估
        results_df = evaluate_by_category(model, scaler, feature_cols, df_phishing, df_benign, categories=categories)
        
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