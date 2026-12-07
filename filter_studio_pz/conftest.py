"""Pytest 引导：线程钉死 + 临时目录 + 包路径。

本机 BLAS 多线程在大量小矩阵运算下会偶发段错误/内存损坏（见 v3 记忆），
这里在 numpy 被导入前把线程池钉到 1。pytest 临时目录放在项目内并按进程
隔离，避免 %TEMP% 下的垃圾目录触发批量删除确认、吞掉测试汇总行。
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

_ROOT = os.path.dirname(os.path.abspath(__file__))
_TMPROOT = os.path.join(_ROOT, ".pytest_tmp", "pid-%d" % os.getpid())
os.makedirs(_TMPROOT, exist_ok=True)
os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", _TMPROOT)

if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
