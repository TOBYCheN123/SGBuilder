import json
from collections import defaultdict

# --- 配置 ---
# 你的 Thematic-LM 输出文件路径
INPUT_JSON_PATH = "ThematicLM_gpt5.json" # 或者 "thematic_lm_output.json" 如果是 API 版本
# 你的原始 alert 文件路径
INPUT_ALERTS_PATH = "alerts.txt"
# 输出的映射文件路径
OUTPUT_MAPPING_PATH = "ThematicLM_step2_gpt5.json" # 更新输出文件名

def load_alerts(file_path):
    """从文本文件加载 alerts 到一个列表中，保持原始顺序和内容"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            # 使用 strip() 移除行尾换行符，但保留行内空格
            # filter(None, ...) 用于过滤掉完全空的行（如果有的话）
            alerts = [line.strip('\n') for line in f] # 只去掉换行符，保留其他空白
        print(f"成功加载 {len(alerts)} 条 alerts 从 {file_path}")
        return alerts
    except FileNotFoundError:
        print(f"错误: 找不到原始 alerts 文件 {file_path}")
        return None
    except Exception as e:
        print(f"加载 alerts 文件时出错: {e}")
        return None

def main():
    """主函数，执行解析和映射生成"""
    
    # 1. 加载原始 alerts 文本
    alerts_list = load_alerts(INPUT_ALERTS_PATH)
    if alerts_list is None:
        return # 如果加载失败则退出

    try:
        # 2. 加载 Thematic-LM 的输出 JSON 文件
        with open(INPUT_JSON_PATH, 'r', encoding='utf-8') as f:
            thematic_lm_output = json.load(f)
    except FileNotFoundError:
        print(f"错误: 找不到输入文件 {INPUT_JSON_PATH}")
        return
    except json.JSONDecodeError as e:
        print(f"错误: 无法解析 JSON 文件 {INPUT_JSON_PATH}。原因: {e}")
        return

    # 3. 从 final_themes 构建 code -> theme 的映射
    code_to_themes_map = defaultdict(set)
    final_themes_data = thematic_lm_output.get("final_themes", [])
    for theme_obj in final_themes_data:
        theme_name = theme_obj.get("theme", "Unknown Theme")
        relevant_items = theme_obj.get("relevant_codes_and_quotes", [])
        for item in relevant_items:
            code = item.get("code", "")
            if code:
                code_to_themes_map[code].add(theme_name)

    # 4. 读取 codebook
    codebook_data = thematic_lm_output.get("codebook", [])
    if not codebook_data:
        print("警告: codebook 为空或不存在。")
        # 仍然可以生成空的映射文件
        # return

    # 5. 构建 alert_text -> {final_theme: [...], code: [...]} 的映射
    alert_mapping = defaultdict(lambda: {"final_theme": set(), "code": set()})

    for item in codebook_data:
        code = item.get("code", "")
        quote = item.get("quote", "").strip() # 获取 quote 并清理
        quote_id_str = item.get("quote_id", "")

        if not quote_id_str:
            continue

        try:
            # 将 quote_id_str 转换为整数索引
            alert_index = int(quote_id_str)
        except ValueError:
            print(f"警告: 无效的 quote_id '{quote_id_str}'，跳过。")
            continue

        # --- 关键改动：使用原始 alert 文本作为键 ---
        # 检查索引是否有效
        if 0 <= alert_index < len(alerts_list):
            # 获取原始 alert 文本 (根据索引)
            alert_text = alerts_list[alert_index].strip() # 再次清理可能的首尾空格
             # 使用清理后的 quote 与清理后的 alert_text 进行严格匹配验证
            if quote and quote != alert_text:
                 print(f"警告: quote_id {alert_index} 的 quote 与原始 alert 文本不完全匹配。")
                 print(f"      Quote: '{quote}'")
                 print(f"      Alert Text: '{alert_text}'")
                 # 可以选择跳过或继续，这里选择继续，因为可能有轻微的格式差异（如行尾空格）
                 # 如果要求严格匹配，可以取消下面两行的注释
                 # print("       由于不匹配，跳过此项。")
                 # continue

        else:
            print(f"警告: quote_id {alert_index} 超出范围 (0-{len(alerts_list)-1})，跳过。")
            continue

        # 使用原始 alert 文本作为字典的键
        # 注意：如果 output.txt 中有完全重复的行，它们会被映射到同一个键下，codes 和 themes 会合并。
        # 如果需要区分，可以考虑使用 (alert_text, alert_index) 作为复合键，或者仍然使用 index 但存储 text。
        # 这里按照需求，直接使用 alert_text 作为键。
        # --- 关键改动结束 ---

        # 添加 code 到该 alert_text 的 code 集合中 (自动去重)
        if code:
            alert_mapping[alert_text]["code"].add(code)

        # 查找该 code 关联的所有 final_theme 并添加到该 alert_text 的 final_theme 集合中 (自动去重)
        associated_themes = code_to_themes_map.get(code, set())
        alert_mapping[alert_text]["final_theme"].update(associated_themes)

    # 6. 将集合转换为列表，以便于 JSON 序列化和使用
    final_alert_mapping = {}
    for alert_text, themes_and_codes in alert_mapping.items():
        # 将 set 转换为 list
        theme_list = sorted(list(themes_and_codes["final_theme"])) # 排序使输出更一致
        code_list = sorted(list(themes_and_codes["code"]))       # 排序使输出更一致

        final_alert_mapping[alert_text] = {
            "final_theme": theme_list,
            "code": code_list
        }

    # 7. 保存结果到新的 JSON 文件
    try:
        with open(OUTPUT_MAPPING_PATH, 'w', encoding='utf-8') as f:
            json.dump(final_alert_mapping, f, indent=4, ensure_ascii=False)
        print(f"成功: Alert 文本到主题和代码的映射已保存到 {OUTPUT_MAPPING_PATH}")
        print(f"总共映射了 {len(final_alert_mapping)} 个唯一的 alert 文本。")

    except Exception as e:
        print(f"错误: 保存映射文件时出错。原因: {e}")

if __name__ == "__main__":
    main()