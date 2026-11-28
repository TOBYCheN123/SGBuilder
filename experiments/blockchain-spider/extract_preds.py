#!/usr/bin/env python3
"""从 blockSpider-0203 三法输出目录提取每个 seed 的扩展集合，生成 results JSON。
扩展集合 = 该 seed 子图 CSV 中所有唯一 from/to 地址（排除 seed 本身）。
用法: python _extract_baseline_preds.py <strategy_dir> <out_json>
"""
import csv
import json
import os
import sys

strategy_dir = sys.argv[1]
out_json = sys.argv[2]

seed_to_expanded = {}
for seed_dir in sorted(os.listdir(strategy_dir)):
    seed = seed_dir.lower()
    seed_dir_path = os.path.join(strategy_dir, seed_dir)
    if not os.path.isdir(seed_dir_path):
        continue
    csv_path = os.path.join(seed_dir_path, seed_dir + ".csv")
    if not os.path.exists(csv_path):
        print(f"缺少CSV: {csv_path}", file=sys.stderr)
        continue
    addrs = set()
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            fr = (row.get("from") or "").strip().lower()
            to = (row.get("to") or "").strip().lower()
            if fr:
                addrs.add(fr)
            if to:
                addrs.add(to)
    addrs.discard(seed)
    seed_to_expanded[seed] = sorted(addrs)
    print(f"{seed} -> {len(addrs)} 个扩展地址")

results = {"seed_to_expanded_nodes": seed_to_expanded}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print(f"已写入 {out_json}: {len(seed_to_expanded)} 个 seed")
