#!/bin/sh
# PZ Studio 测试入口。
# 固定用 clean venv（numpy 2.2.6）；BLAS 单线程；临时目录放项目内。
# 用法: sh run_tests.sh [pytest args]      （默认: tests -q）
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTEST_DEBUG_TEMPROOT="$(pwd)/.pytest_tmp/pid-$$"
mkdir -p "$PYTEST_DEBUG_TEMPROOT"
PY="C:/Users/arisp/.workbuddy/binaries/python/envs/clean/Scripts/python.exe"
if [ "$#" -eq 0 ]; then
  exec "$PY" -X frozen_modules=off -m pytest tests -q
else
  exec "$PY" -X frozen_modules=off -m pytest "$@"
fi
