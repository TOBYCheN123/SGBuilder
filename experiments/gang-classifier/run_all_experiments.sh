#!/bin/bash
# 按顺序跑3种模式，自动保存结果
cd -- "$(dirname -- "$0")" || exit 1
export PYTHONUNBUFFERED=1
PYTHON=/path/to/sgbuilder-data/.conda/envs/llm/bin/python

echo "=========================================="
echo "开始运行所有GNN基线实验"
echo "时间: $(date)"
echo "=========================================="

echo ""
echo ">>> [1/3] v1: 纯GNN (无graph_x, 无权重)"
echo ""
$PYTHON run_gnn_baseline.py --mode v1
V1_EXIT=$?
echo "v1 完成, exit code=$V1_EXIT"

echo ""
echo ">>> [2/3] v2_noweight: 融合graph_x (无权值)"
echo ""
$PYTHON run_gnn_baseline.py --mode v2_noweight
V2NW_EXIT=$?
echo "v2_noweight 完成, exit code=$V2NW_EXIT"

echo ""
echo ">>> [3/3] v2: 融合graph_x + 类别权重"
echo ""
$PYTHON run_gnn_baseline.py --mode v2
V2_EXIT=$?
echo "v2 完成, exit code=$V2_EXIT"

echo ""
echo "=========================================="
echo "全部完成! 时间: $(date)"
echo "v1=$V1_EXIT v2_noweight=$V2NW_EXIT v2=$V2_EXIT"
echo "=========================================="
