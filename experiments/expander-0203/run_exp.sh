#!/bin/bash

# 检查参数数量
if [ $# -ne 4 ]; then
    echo "Usage: $0 <start_num> <end_num> <api_start_num> <process_number>"
    echo "Example: $0 0 1000 0 4"
    exit 1
fi

START_NUM=$1
END_NUM=$2
API_START_NUM=$3
PROCESS_NUMBER=$4

# 验证参数
if [ $START_NUM -ge $END_NUM ]; then
    echo "Error: start_num must be less than end_num"
    exit 1
fi

if [ $PROCESS_NUMBER -le 0 ]; then
    echo "Error: process_number must be greater than 0"
    exit 1
fi

# 计算每个进程处理的数量
TOTAL_RANGE=$((END_NUM - START_NUM))
PER_PROCESS=$((TOTAL_RANGE / PROCESS_NUMBER))
REMAINING=$((TOTAL_RANGE % PROCESS_NUMBER))

echo "Total range: $START_NUM to $END_NUM"
echo "Total processes: $PROCESS_NUMBER"
echo "Items per process: $PER_PROCESS (with $REMAINING remaining)"

# 创建日志目录
mkdir -p logs

eval "$(conda shell.bash hook)"
conda activate py311

# 启动进程
for ((i=0; i<PROCESS_NUMBER; i++)); do
    # 计算当前进程的起始和结束位置
    CURRENT_START=$((START_NUM + i * PER_PROCESS))
    
    # 如果是最后一个进程，需要处理剩余的项目
    if [ $i -eq $((PROCESS_NUMBER - 1)) ]; then
        CURRENT_END=$END_NUM
    else
        CURRENT_END=$((START_NUM + (i + 1) * PER_PROCESS))
    fi
    
    # 计算当前进程使用的API编号
    CURRENT_API_NUM=$((API_START_NUM + i))
    
    echo "Starting process $i: range $CURRENT_START-$CURRENT_END, API controller $CURRENT_API_NUM"
    
    # 启动后台进程
    nohup python -u EXP-true_gang_updated.py --start_num $CURRENT_START --end_num $CURRENT_END --api_controller $CURRENT_API_NUM > logs/process_${i}_${CURRENT_START}_${CURRENT_END}.log 2>&1 &
    
    # 可选：添加延迟避免同时启动过多进程
    sleep 1
done

echo "All processes started successfully!"
echo "Check logs in the 'logs' directory for output."
