import json

# 读取原始文件
with open('ThematicLM_step2_dsv3.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 构造输出结构
output = []
for alert_text, content in data.items():
    final_themes = content.get("final_theme", [])
    codes = content.get("code", [])

    # 优先使用 final_theme[0]，否则使用 code[0]
    category = final_themes[0] if final_themes else (codes[0] if codes else "Unknown")

    output.append({
        "alert": alert_text,
        "category": category
    })

# 写入输出文件
with open('ThematicLM_dsv3_toBeEvaled.json', 'w', encoding='utf-8') as f:
    json.dump(output, f, indent=4, ensure_ascii=False)