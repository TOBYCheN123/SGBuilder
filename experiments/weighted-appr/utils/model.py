# phishing_detector.py
# 0114修改：换用识别知名大型服务商地址的ML模型。与原始逻辑刚好相反，将predict结果取反即可。
import pandas as pd
import numpy as np
import pickle
from scipy.stats import entropy
import os

class PhishingDetector:
    def __init__(self, model_path, scaler_path, feature_cols_path, threshold=0.5):
        """
        初始化钓鱼账户检测器
        
        Args:
            model_path (str): FLAML 模型文件路径 (.pkl)
            scaler_path (str): StandardScaler 文件路径 (.pkl)
            feature_cols_path (str): 特征列名文件路径 (.pkl)
            threshold (float): 预测阈值，默认 0.5
        """
        # 加载模型
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        # 加载 scaler
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        # 加载特征列名
        with open(feature_cols_path, 'rb') as f:
            self.feature_cols = pickle.load(f)
        
        self.threshold = threshold
        print(f"✅ PhishingDetector loaded successfully!")
        print(f"   Model: {model_path}")
        print(f"   Scaler: {scaler_path}")
        print(f"   Feature columns: {len(self.feature_cols)} features")
        print(f"   Prediction threshold: {threshold}")

    def extract_account_features(self, address, addr_tx_list):
        """
        从交易列表中提取账户特征
        
        Args:
            address (str): 账户地址
            addr_tx_list (list): 交易记录列表，每个元素是字典
            
        Returns:
            dict: 特征字典，如果失败返回 None
        """
        print("extract_account_features")
        try:
            df = pd.DataFrame(addr_tx_list)
        except Exception as e:
            print(f"❌ Failed to create DataFrame: {e}")
            return None

        if len(df) == 0:
            return None

        required_cols = [
            'source', 'target', 'amount', 'block',
            'gas', 'tx_input', 'type', 'callType', 'trace_type'
        ]

        for col in required_cols:
            if col not in df.columns:
                if col == 'amount':
                    df[col] = 0.0
                elif col in ['gas', 'block']:
                    df[col] = 0
                elif col == 'tx_input':
                    df[col] = '0x'
                else:
                    df[col] = ''

        token_cols = ['token_address', 'token_symbol', 'token_name', 'decimals']
        for col in token_cols:
            if col not in df.columns:
                df[col] = None

        # ========================
        # 📊 基础交易行为特征
        # ========================
        features = {}
        in_df = df[df['target'] == address]
        out_df = df[df['source'] == address]

        features['in_degree'] = len(in_df)
        features['out_degree'] = len(out_df)
        features['total_tx_count'] = len(df)
        features['unique_in_counterparties'] = in_df['source'].nunique() if len(in_df) > 0 else 0
        features['unique_out_counterparties'] = out_df['target'].nunique() if len(out_df) > 0 else 0

        df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0)

        features['avg_in_amount'] = in_df['amount'].mean() if len(in_df) > 0 else 0
        features['avg_out_amount'] = out_df['amount'].mean() if len(out_df) > 0 else 0
        features['std_in_amount'] = in_df['amount'].std() if len(in_df) > 1 else 0
        features['std_out_amount'] = out_df['amount'].std() if len(out_df) > 1 else 0
        features['max_in_amount'] = in_df['amount'].max() if len(in_df) > 0 else 0
        features['max_out_amount'] = out_df['amount'].max() if len(out_df) > 0 else 0
        features['min_in_amount'] = in_df['amount'].min() if len(in_df) > 0 else 0
        features['min_out_amount'] = out_df['amount'].min() if len(out_df) > 0 else 0
        features['total_in_value'] = in_df['amount'].sum()
        features['total_out_value'] = out_df['amount'].sum()

        if 'type' in df.columns:
            erc20_in = in_df[in_df['type'] == 'erc20'] if len(in_df) > 0 else pd.DataFrame()
            erc20_out = out_df[out_df['type'] == 'erc20'] if len(out_df) > 0 else pd.DataFrame()
        else:
            erc20_in, erc20_out = pd.DataFrame(), pd.DataFrame()

        features['in_erc20_ratio'] = len(erc20_in) / features['in_degree'] if features['in_degree'] > 0 else 0
        features['out_erc20_ratio'] = len(erc20_out) / features['out_degree'] if features['out_degree'] > 0 else 0

        features['has_self_tx'] = int(((df['source'] == address) & (df['target'] == address)).any())

        df['block'] = pd.to_numeric(df['block'], errors='coerce')
        df = df.dropna(subset=['block']).sort_values('block')
        if len(df) > 0:
            # features['first_block'] = int(df['block'].min())
            # features['last_block'] = int(df['block'].max())
            features['block_span'] = int(df['block'].max()) -  int(df['block'].min()) + 1
            features['tx_per_block'] = features['total_tx_count'] / features['block_span'] if features['block_span'] > 0 else 0

            if features['block_span'] > 0:
                bins = np.arange(int(df['block'].min()), int(df['block'].max()) + 500, 500)
                block_bucket = pd.cut(df['block'], bins=bins, include_lowest=True)
                bucket_counts = block_bucket.value_counts().sort_index()
                bucket_probs = bucket_counts / bucket_counts.sum()
                features['block_dist_entropy'] = entropy(bucket_probs.replace(0, 1e-9))
            else:
                features['block_dist_entropy'] = 0.0
        else:
            # features['first_block'] = 0
            # features['last_block'] = 0
            features['block_span'] = 0
            features['tx_per_block'] = 0
            features['block_dist_entropy'] = 0.0

        features['has_empty_input'] = int((df['tx_input'] == '0x').sum() > 0)
        features['has_complex_input'] = int((df['tx_input'] != '0x').sum() > 0)

        def parse_gas(x):
            if isinstance(x, str) and x.startswith('0x'):
                try:
                    return int(x, 16)
                except:
                    return 0
            else:
                try:
                    return int(x)
                except:
                    return 0

        df['gas'] = df['gas'].apply(parse_gas)
        features['avg_gas_used'] = df['gas'].mean()
        features['max_gas_used'] = df['gas'].max()
        features['min_gas_used'] = df['gas'].min()
        features['median_gas_used'] = df['gas'].median()
        features['gas_std'] = df['gas'].std() if len(df) > 1 else 0

        # ========================
        # 🤖 合约调用特征
        # ========================
        contract_call_mask = df['tx_input'] != '0x'
        contract_calls = df[contract_call_mask]
        normal_calls = df[~contract_call_mask]

        features['num_contract_calls'] = len(contract_calls)
        features['contract_call_ratio'] = len(contract_calls) / len(df) if len(df) > 0 else 0
        features['unique_targets_in_contract_calls'] = contract_calls['target'].nunique() if len(contract_calls) > 0 else 0
        features['unique_sources_in_contract_calls'] = contract_calls['source'].nunique() if len(contract_calls) > 0 else 0
        features['avg_gas_contract_call'] = contract_calls['gas'].mean() if len(contract_calls) > 0 else 0
        features['avg_gas_normal_tx'] = normal_calls['gas'].mean() if len(normal_calls) > 0 else 0
        features['gas_ratio_contract_vs_normal'] = (
            features['avg_gas_contract_call'] / features['avg_gas_normal_tx']
            if features['avg_gas_normal_tx'] > 0 else 0
        )

        if len(contract_calls) > 0:
            target_counts = contract_calls['target'].value_counts()
            features['max_repeated_target_in_contract_calls'] = target_counts.max()
            features['num_targets_called_more_than_once'] = (target_counts > 1).sum()
        else:
            features['max_repeated_target_in_contract_calls'] = 0
            features['num_targets_called_more_than_once'] = 0

        received_contract_calls = in_df[in_df['tx_input'] != '0x']
        features['received_contract_calls'] = len(received_contract_calls)
        features['received_from_unique_contracts'] = received_contract_calls['source'].nunique() if len(received_contract_calls) > 0 else 0

        small_contract_calls = contract_calls[contract_calls['amount'] < 0.01]
        features['num_small_amount_contract_calls'] = len(small_contract_calls)

        if len(contract_calls) >= 2:
            contract_calls_sorted = contract_calls.sort_values('block')
            block_diffs = contract_calls_sorted['block'].diff().dropna()
            features['min_blocks_between_contract_calls'] = block_diffs.min()
            features['avg_blocks_between_contract_calls'] = block_diffs.mean()
        else:
            features['min_blocks_between_contract_calls'] = -1
            features['avg_blocks_between_contract_calls'] = -1

        # ========================
        # 💰 Token特征
        # ========================
        features['unique_token_in'] = in_df['token_symbol'].nunique() if 'token_symbol' in in_df.columns else 0
        features['unique_token_out'] = out_df['token_symbol'].nunique() if 'token_symbol' in out_df.columns else 0

        # top_in_token = in_df['token_symbol'].mode() if 'token_symbol' in in_df.columns else pd.Series()
        # top_out_token = out_df['token_symbol'].mode() if 'token_symbol' in out_df.columns else pd.Series()
        # features['top_token_in_symbol'] = top_in_token.iloc[0] if len(top_in_token) > 0 else 'None'
        # features['top_token_out_symbol'] = top_out_token.iloc[0] if len(top_out_token) > 0 else 'None'

        # 添加地址和标签
        features['address'] = address
        features['category'] = 'Unknown'

        print(f"===features: {features}")
        return features

    def predict(self, features_dict):
        """
        预测账户是否为钓鱼账户
        
        Args:
            features_dict (dict): 特征字典（来自 extract_account_features）
            
        Returns:
            bool: True 表示钓鱼账户，False 表示正常账户
        """
        try:
            print("predict")
            # 创建 DataFrame 并确保列顺序与训练时一致
            feature_df = pd.DataFrame([features_dict])
            
            # 确保所有特征列都存在
            missing_cols = set(self.feature_cols) - set(feature_df.columns)
            if missing_cols:
                # 用 0 填充缺失的特征列
                for col in missing_cols:
                    feature_df[col] = 0
            
            # 按训练时的列顺序排列
            feature_df = feature_df[self.feature_cols].copy()
            
            # 处理缺失值（与训练时一致）
            feature_df = feature_df.fillna(0)
            
            # 应用标准化
            feature_scaled = self.scaler.transform(feature_df)
            feature_scaled = feature_scaled.astype(np.float32)
            
            # 预测概率
            proba = self.model.predict_proba(feature_scaled)[0, 1]
            
            # 返回布尔结果
            print(f"===predict: {proba}")
            # return proba >= self.threshold
            return proba < self.threshold # 0114修改: 若预测其为知名大型服务商的概率小于0.5，那么返回True
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return False

    def predict_proba(self, features_dict):
        """
        返回钓鱼概率（可选方法）
        
        Args:
            features_dict (dict): 特征字典
            
        Returns:
            float: 钓鱼概率 [0, 1]
        """
        try:
            feature_df = pd.DataFrame([features_dict])
            missing_cols = set(self.feature_cols) - set(feature_df.columns)
            for col in missing_cols:
                feature_df[col] = 0
            feature_df = feature_df[self.feature_cols].copy()
            feature_df = feature_df.fillna(0)
            feature_scaled = self.scaler.transform(feature_df).astype(np.float32)
            return self.model.predict_proba(feature_scaled)[0, 1]
        except Exception as e:
            print(f"❌ Probability prediction error: {e}")
            return 0.0