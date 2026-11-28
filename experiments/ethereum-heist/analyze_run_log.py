#!/usr/bin/env python3
"""从 expander 运行日志按 seed/gang 统计失败归因证据。

统计项（每个 seed 一段）：
- 该 seed 的地址（进度行）
- -CREATOR-> / -SG1-> / -SG2-> / -FUNDER-> 各扩展出多少节点（启发式贡献）
- ML 拒绝次数（'不是高风险节点' 或 '不是钓鱼账户'）
- 超时提示次数（'总体超时'）
- Etherscan 不可达次数
- 该 seed 段的处理耗时（按进度行时间戳）
"""
import re
import sys
from collections import defaultdict

def analyze(path):
    seeds = []          # [(seed, start_line)]
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()

    # 先定位每个 seed 段：进度行
    prog = re.compile(r"进度: (\d+)/(\d+) \([^)]*\) \| 现在正要处理的种子: (\S+)")
    seg = []  # (seed, line_index)
    for i, ln in enumerate(lines):
        m = prog.search(ln)
        if m:
            seg.append((m.group(3).lower(), i))
    seg.append(("__END__", len(lines)))

    out = []
    for k in range(len(seg) - 1):
        seed, s = seg[k]
        e = seg[k + 1][1]
        body = "\n".join(lines[s:e])
        stats = {"creator": 0, "sg1": 0, "sg2": 0, "funder": 0, "ml_reject": 0,
                 "timeout": 0, "etherscan_err": 0, "create_add": 0}
        # 启发式贡献：每行 -CREATOR-> {...} 解析集合大小
        for m in re.finditer(r"-CREATOR-> (\{.*\})", body):
            try:
                stats["creator"] += len(eval(m.group(1)))
            except Exception:
                stats["creator"] += 0
        for m in re.finditer(r"-SG1-> (\{.*\})", body):
            try:
                stats["sg1"] += len(eval(m.group(1)))
            except Exception:
                pass
        for m in re.finditer(r"-SG2-> (\{.*\})", body):
            try:
                stats["sg2"] += len(eval(m.group(1)))
            except Exception:
                pass
        for m in re.finditer(r"-FUNDER-> (\{.*\})", body):
            try:
                stats["funder"] += len(eval(m.group(1)))
            except Exception:
                pass
        stats["ml_reject"] = len(re.findall(r"不是高风险节点，不添加|不是钓鱼账户", body))
        stats["timeout"] = len(re.findall(r"总体超时", body))
        stats["etherscan_err"] = len(re.findall(r"Etherscan不可达", body))
        stats["create_add"] = len(re.findall(r"通过CREATE交易自动添加成员", body))
        out.append((seed, stats))
    return out

if __name__ == "__main__":
    path = sys.argv[1]
    for seed, st in analyze(path):
        print(f"{seed[:16]:18s} CRE={st['creator']:5d} SG1={st['sg1']:5d} SG2={st['sg2']:5d} "
              f"FUND={st['funder']:5d}  MLrej={st['ml_reject']:6d}  to={st['timeout']:3d} "
              f"eth_err={st['etherscan_err']:3d}  create_add={st['create_add']:6d}")
