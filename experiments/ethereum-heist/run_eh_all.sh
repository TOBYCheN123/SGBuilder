#!/bin/bash
cd -- "$(dirname -- "$0")" || exit 1
export PYTHONIOENCODING=utf-8
PY=python
mkdir -p results
# 4 parallel processes over 23 seeds (0-22)
$PY -u EXP-true_gang_updated.py --start_num 0  --end_num 6  --api_controller 0 > results/log_p0_0-6.log 2>&1 &
P1=$!
$PY -u EXP-true_gang_updated.py --start_num 6  --end_num 12 --api_controller 1 > results/log_p1_6-12.log 2>&1 &
P2=$!
$PY -u EXP-true_gang_updated.py --start_num 12 --end_num 18 --api_controller 2 > results/log_p2_12-18.log 2>&1 &
P3=$!
$PY -u EXP-true_gang_updated.py --start_num 18 --end_num 23 --api_controller 3 > results/log_p3_18-23.log 2>&1 &
P4=$!
echo "launched P1=$P1 P2=$P2 P3=$P3 P4=$P4"
wait $P1 $P2 $P3 $P4
echo "ALL DONE $(date)"
