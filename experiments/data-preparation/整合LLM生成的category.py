import json
import re

supplement = {
    "This is a fake Arbitrum token. The official token can be found at thisaddress.": "Counterfeit Tokens/NFTs & Fake Mints",
    "There are reports that this token was used in aPhishing scam. Please exercise caution when interacting with it. Reported byZachXBT.": "Phishing & Impersonation (Websites/Apps/Support)",
    "This is a fake BUЅD token. Please exercise caution when interacting with it.": "Counterfeit Tokens/NFTs & Fake Mints",
    "There are reports that this address was used in aPhishing scam.Please exercise caution when interacting with it. Reported bySlowMist.": "Phishing & Impersonation (Websites/Apps/Support)",
    "This is a fake LIΝЕА token. Please exercise caution when interacting with it.": "Counterfeit Tokens/NFTs & Fake Mints",
    "Warning! This is a fake Galaxy token. Please proceed with caution.": "Counterfeit Tokens/NFTs & Fake Mints",
    "There are reports that this address was used in ahack.Please exercise caution when interacting with it. Reported byCyversAlerts.": "Sanctioned/Threat Actor/Hack-Linked Addresses",
    "This is a fake BigBlackRock  token. Please exercise caution when interacting with it.": "Counterfeit Tokens/NFTs & Fake Mints",
    "This is a fake DogLibre token. Please exercise caution when interacting with it.": "Counterfeit Tokens/NFTs & Fake Mints",
}

# 清理字符串：移除所有空白字符（空格、换行等）
def clean_alert(alert):
    return re.sub(r'\s+', '', alert)

# 加载 PhishCatLLM_gpt5.json 并构建 alert -> category 映射
def load_category_map(phish_cat_file):
    with open(phish_cat_file, 'r', encoding='utf-8') as f:
        phish_data = json.load(f)
    
    category_map = {}
    for item in phish_data:
        cleaned_alert = clean_alert(item['alert'])
        category_map[cleaned_alert] = item['category']
    return category_map

# 补充 eth_sum_OtherSourcesAdded.json 中的数据
def enrich_eth_sum(eth_sum_file, category_map, output_file):
    with open(eth_sum_file, 'r', encoding='utf-8') as f:
        eth_data = json.load(f)

    unmatched_alerts = []

    for key, value in eth_data.items():
        try:
            original_alert = value.get("alert", "")
            cleaned_alert = clean_alert(original_alert)

            if cleaned_alert in category_map:
                eth_data[key]["category"] = category_map[cleaned_alert]
            elif original_alert in supplement:
                eth_data[key]["category"] = supplement[original_alert]
            else:
                unmatched_alerts.append({
                    "address": key,
                    "alert": original_alert
                })
            
        except:
            print(f"{original_alert} 失败")

    # 写入增强后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(eth_data, f, indent=2, ensure_ascii=False)

    # 打印未匹配项
    if unmatched_alerts:
        print("❌ 以下 alert 未能匹配，请手动处理：")
        for item in unmatched_alerts:
            print(json.dumps(item, indent=2, ensure_ascii=False))
    else:
        print("✅ 所有 alert 均已成功匹配并添加 category。")

# 主函数入口
if __name__ == "__main__":
    phish_cat_file = "./PhishCatLLM_gpt5.json"
    eth_sum_file = "./eth_sum_OtherSourcesAdded.json"
    output_file = "./eth_sum_OtherSourcesAdded_enriched.json"

    category_map = load_category_map(phish_cat_file)
    enrich_eth_sum(eth_sum_file, category_map, output_file)