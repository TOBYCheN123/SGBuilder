#!/bin/bash
# ==============================================================
# 批量运行 GNN baseline + signal features（独有选择器 one-hot）
# 使用 precomputed one-hot 数据集
# ==============================================================
BASE_DIR="/path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/baselines"
OUTPUT_DIR="$BASE_DIR/output"
DATASET_WITH_SIGNALS="/tmp/pyg_dataset_with_signals.pt"
DATASET_ENHANCED="/tmp/pyg_subgraphs_dataset_named.pt"
INDICES="/tmp/gnn_test_indices_augmented.json"
LOG_DIR="$BASE_DIR/logs_signal"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR"

# === Step 0: 等待 precompute_onehot_signals.py 完成 ===
echo "等待信号特征预计算完成..."
while [ ! -f "$DATASET_WITH_SIGNALS" ]; do
  sleep 60
done
echo "信号特征数据集就绪"

# === Step 1: 构建增强测试集 ===
echo "构建增强测试集..."
python3 /path/to/sgbuilder-data/SGBuilderExp/GangClassifier/scripts/build_balanced_test_set.py

# === Step 2: 运行各 baseline（不加权） ===
# 注意：每个 baseline 现在都从 dataset 读取 signal_feat，无需额外参数

run_experiment() {
  local name=$1
  local script=$2
  local logfile="$LOG_DIR/${name}_signal.log"

  echo "================================================"
  echo "运行: $name"
  echo "日志: $logfile"
  echo "================================================"

  nohup python3 -u "$script" \
    --dataset-path "$DATASET_ENHANCED" \
    --indices-path "$INDICES" \
    --no-weighted-loss \
    --use-signal \
    --batch-size 1024 \
    > "$logfile" 2>&1

  local exit_code=$?
  if [ $exit_code -eq 0 ]; then
    echo "[OK] $name 完成"
  else
    echo "[FAIL] $name 退出码=$exit_code"
  fi
  echo ""
}

# 顺序运行（GPU 内存限制）
# G2GNN 先，因为它之前结果最好
run_experiment "G2GNN+signal" "$BASE_DIR/g2gnn/run_with_text.py"

# RAHNet
run_experiment "RAHNet+signal" "$BASE_DIR/rahnet/run_with_text.py"

# N2G
run_experiment "N2G+signal" "$BASE_DIR/07_n2g/run_with_text.py"

# GraphGPS (batch=256 因为 transformer 更吃内存)
echo "================================================"
echo "运行: GraphGPS+signal"
echo "================================================"
nohup python3 -u "$BASE_DIR/08_graphgps/run_with_text.py" \
  --dataset-path "$DATASET_ENHANCED" \
  --indices-path "$INDICES" \
  --no-weighted-loss \
  --use-signal \
  --batch-size 256 \
  > "$LOG_DIR/GraphGPS_signal.log" 2>&1

echo "================================================"
echo "所有实验完成！"
echo "结果保存在: $OUTPUT_DIR"
echo "日志保存在: $LOG_DIR"
echo "================================================"