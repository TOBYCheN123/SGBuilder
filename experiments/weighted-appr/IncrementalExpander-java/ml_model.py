import sys
import json
from utils.model import PhishingDetector # 假设 PhishingDetector 在 utils.model 模块中

def main():
    # 从标准输入读取 JSON 格式的特征
    try:
        input_data = sys.stdin.read().strip()
        if not input_data:
            print("No input received", file=sys.stderr)
            sys.exit(1)
        features_dict = json.loads(input_data)
    except json.JSONDecodeError as e:
        print(f"Failed to parse JSON input: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading input: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Received features: {features_dict}", file=sys.stderr) # 可选：打印接收到的特征到标准错误

    try:
        # 初始化检测器 (参数路径需要根据实际情况调整)
        Detector = PhishingDetector(
            model_path="utils/model/binary_phishing_model.pkl",
            scaler_path="utils/model/feature_scaler.pkl",
            feature_cols_path="utils/model/feature_columns.pkl",
            threshold=0.5
        )

        # 直接使用接收到的 features_dict 进行预测
        isGangMemberProba = Detector.predict_proba(features_dict) # 获取概率
        isGangMember = isGangMemberProba > 0.5 # 获取二分类结果

        # 将结果打印到标准输出，Java 程序会读取这一行
        # 格式：is_phishing,probability
        print(f"{isGangMember},{isGangMemberProba}")

    except Exception as e:
        print(f"Error processing features: {e}", file=sys.stderr)
        sys.exit(1) # 非零退出码表示错误

if __name__ == "__main__":
    main()