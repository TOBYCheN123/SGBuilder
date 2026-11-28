#!/bin/bash
# 三法（APPR → TTRRedirect → BFS）全量 23 seed 串行后台运行
# 串行原因：与全量 Proposed 共享同一 Etherscan 出口（~10/s 天花板），同跑会互相拖慢
# 用法: setsid nohup bash start_baselines_eh.sh > start_baselines_eh.log 2>&1 &
cd -- "$(dirname -- "$0")" || exit 1

KEYS="${ETHERSCAN_API_KEYS:?Set ETHERSCAN_API_KEYS to a comma-separated list}"


for STRATEGY in APPR TTRRedirect BFS; do
    echo "===== $(date '+%F %T') 启动 $STRATEGY ====="
    python -u start_eh.py --strategy $STRATEGY --start-num 0 --end-num 23 --api-keys "$KEYS"
    echo "===== $(date '+%F %T') $STRATEGY 完成，退出码 $? ====="
done
echo "===== $(date '+%F %T') 三法全部完成 ====="
