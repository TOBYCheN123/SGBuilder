#!/bin/bash
# baselines63 目录：50 个待跑 seed 增量重跑 APPR/TTRRedirect/BFS（三法串行，共享 Etherscan 10/s 出口）
# seed 已在 baselines63/sampled_seeds_eh23.txt（50 个）。结果写入 ./{STRATEGY}/ 子目录。
cd -- "$(dirname -- "$0")" || exit 1

KEYS="${ETHERSCAN_API_KEYS:?Set ETHERSCAN_API_KEYS to a comma-separated list}"


for STRATEGY in APPR TTRRedirect BFS; do
    echo "===== $(date '+%F %T') 启动 $STRATEGY ====="
    python -u start_eh.py --strategy "$STRATEGY" --start-num 0 --end-num 50 --api-keys "$KEYS"
    echo "===== $(date '+%F %T') $STRATEGY 完成 退出码 $? ====="
done
echo "===== $(date '+%F %T') 全部完成 ====="