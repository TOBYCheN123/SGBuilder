#!/bin/bash
cd -- "$(dirname -- "$0")" || exit 1
export PYTHONIOENCODING=utf-8
python -u EXP-true_gang_updated.py --start_num $1 --end_num $2 --api_controller 0
