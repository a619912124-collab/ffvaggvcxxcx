# Filter Studio

微波滤波器综合与 HFSS 闭环优化工具集（对标 CST / SynMatrix）。

| 目录 | 说明 |
| --- | --- |
| `filter_studio_pz/` | **当前主力：PZ Studio**。零极点为一等公民的综合 + HFSS 空间映射（ASM）闭环，Web 界面端口 8770 |
| `filter_studio_v3/` | 上一代：N+2 耦合矩阵综合 + 拓扑旋转，HFSS 联动（矩阵拟合链已删除，待重写） |
| `filter_studio_v2/` | 完整旧实现：VFSp 提取 + ASM 闭环 + 双工器综合（重写 v3 时的对照） |
| `filter_studio/` | 更早的停滞快照，仅作参考 |

## 运行（filter_studio_pz）

```sh
# 启动 Web 界面 http://127.0.0.1:8770/
start_pz.bat

# 跑测试
sh run_tests.sh          # 默认 tests -q
sh run_tests.sh tests/test_matrix.py -q
```

依赖：Python 3.13 + numpy **2.2.6**（2.5.x 在大量小矩阵求逆下会段错误）、
pytest；HFSS 联动另需 PyAEDT 1.8.0 + Ansys EM 2024 R2。

## 口径约定

- 归一化频率 Ω = s/j；`S21 = P/(εE)`、`S11 = F/E`、`R = F² + P²/ε²`（取 Im > 0 的根）
- E 的首项系数 = `sqrt(1 + 1/ε²)`（不可归一化为首一）
- 极点 Q = `|Re Ω| / (2 Im Ω)`
- 耦合矩阵约定：S = 0、L = N+1

## 未纳入版本库的内容

- 各项目的 `out/` 运行产物、`.s10p/.s2p/.npz` 仿真数据、HFSS 工程（`*.aedt`）
- `.venv/`、`.pytest_tmp/` 等缓存
- `vendor/` 与 `filter_studio_v3/reference/`：第三方论文附带代码，各有 LICENSE，未随本仓库分发
- 三个旧项目（v3 / v2 / 旧版）原有的 git 历史保留在各自本地目录中，本仓库只含工作区快照

## 注意

`run_tests.sh` / `start_pz.bat` 里的 Python 解释器路径为本机绝对路径，换机器需改。
部分测试依赖本机桌面上的真实 `.s10p`，文件不存在时自动跳过。
