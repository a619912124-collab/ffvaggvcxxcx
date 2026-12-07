# filter_studio

微波滤波器综合 + HFSS 闭环调试工具（内网 Web 版）。

## 阶段总结（截至 2026-10-08）

| 阶段        | 内容                                              | 状态                   |
| --------- | ----------------------------------------------- | -------------------- |
| Phase 1   | 综合内核：Chebyshev / 广义 Chebyshev g 值 → 耦合矩阵 → 理想响应 | ✅ 完成                 |
| Phase 1.5 | 广义综合 + GUI（对标 CST Filter Designer / SynMatrix）  | ✅ 完成                 |
| Phase 2   | HFSS 闭环 = **空间映射 ASM**（不再有 S 域拟合器）              | ✅ 链路打通并已在真实 HFSS 上迭代 |
| Phase 3   | 内网 Web 工具（stdlib + numpy 单文件后端，零依赖部署）           | ✅ 完成                 |
| Phase 4   | 双工器/多工器、公差良率、更多物理实现接入同一闭环                       | ⏳ 未开始                |

**Phase 2 在 2026-10-05 做了架构替换**：原先的 S 参数域 `JacobianFitter`
  
（`filtersyn/hfss/fitting.py`）、几何映射（`geommap.py`）、矩阵域残差
  
（`matresid.py`）**已全部删除**，收敛方式换成教材 §15.3 的 ASM，只有一条闭环。
  
现在的实现见 `filtersyn/hfss/spacemap.py`。

## 技术路线

主线是一条闭环：**综合出理想耦合矩阵 → 用户在 HFSS 里建自己的模型 →
  
软件读 s2p → 反算并写回 HFSS 变量 → 迭代几轮收敛到理想响应。**

> **为什么不做"物理尺寸初估"**：腔体/波导的解析尺寸公式误差远大于仿真误差，
>   
> 初估值仍需仿真修正，等于多走一步。改为在响应域做反算后，尺寸准确性由
>   
> HFSS 本身担保，软件只负责收敛。`filtersyn/physical/cwg.py` 只保留为辅助用途：
>   
> 把腔数折算成无载 Q（Q(N)=Q_ref·N_ref/N）供插损估算，不产出建模尺寸。

## 模块地图

```
filtersyn/
  gui_server.py      单页 Web 后端（JSON API + 静态页），HFSS 闭环调度
  generalized.py     广义综合：任意阶 × RL × 有限零点 × 拓扑 → N+2 耦合矩阵
  prototype.py       Phase 1 Chebyshev / 广义 Chebyshev g 值
  diplexer.py        双工器联合综合
  hfss/
    automation.py    PyAEDT 驱动：连 AEDT、读/写变量、求解、导出 s2p
    sim_worker.py    求解/写/读 的子进程隔离（见「HFSS 求解隔离」）
    s2p.py           Touchstone 读写（含频带锚定的单位救援）
    vfsp.py          PE 引擎 VFSp：高阶 S21 拟合 + 传输零点选择（唯一引擎）
    pe_core.py       PE 共用底座：低通映射 / 去嵌入 / 横向矩阵
    mvf.py           PE 入口 mvf_extract / mvf_from_s2p（历史名 → VFSp）
    spacemap.py      ASM 空间映射：粗模型/精细模型/Broyden/步长与判据
    target.py        理想响应（网格钉住带边与纹波极值点）
  static/index.html  前端单页
projects/            保存的设计（<name>.json，含 HFSS 变量快照）
out/                 运行时状态（见下）
tools/               可复跑的诊断脚本（diag_step / diag_vfsp*）
```

`out/` 只放**运行时状态**，迭代调试产物已清理，正常应只有：
`last_synthesis.json`（步骤①结果缓存，服务器重启自动恢复）、
`hfss_bindings.json`（变量绑定/步长/上下限）、
`_sm_base.s2p` / `_sm_probe_N.s2p`（闭环当轮产物）、
`hfss_run.s2p`（最近一次单次仿真）、`server_errors.log`（500 的 traceback）。

---

## HFSS 闭环 = 空间映射 ASM（改动前必读）

**权威出处**：Cameron / Kudsia / Mansour《Microwave Filters for Communication
  
Systems》**§15.3.1.2，pp. 496–504**。式号：(15.19) `B·h = −f`、(15.21) Broyden
  
秩-1 更新。教材的 Rosenbrock 例子 4 次、六腔微带 8 次收敛。

三层变量：

- **x_f** = HFSS 几何（mm）
- **x_c** = 耦合矩阵条目（MHz）
- **B** = ∂x_c/∂x_f

**粗糙模型（耦合矩阵）从不要求准，只要求物理同源**；失配全部由 B 吸收。

一轮 = ① 精细仿真 1 次 → ② PE 参数提取（从 s2p 反算矩阵，默认引擎 VFSp）→
  
③ 解 `B·Δx_f = x_c* − x_c` → ④ Broyden 秩-1 更新 B →
  
⑤ **用响应** ‖R_f − R_target‖ 判定达标（不是用矩阵残差）。

### 求解预算

首轮 1 次 + **初始雅可比 1 次**，之后**每轮 1 次**。初始雅可比免不了
  
（x_c 是 MHz、x_f 是 mm，`B=I` 量纲都不对），但只花 1 次：默认 `jac_init="diag"`
  
= 全体变量一起动一次 → **`B⁰ = diag(Δx_c/Δx_f)`，非对角置 0**（各旋钮一阶独立，
  
滤波器调谐文献的标准初始化）。交叉项不测，交给后续 Broyden 白送。

| `jac_init`   | 初始雅可比求解次数 | 说明                |
| ------------ | --------- | ----------------- |
| **diag**（默认） | 1         | 一起动一次，只取对角        |
| group        | 3         | 按族（谐振/耦合/抽头）各一次   |
| full         | N         | 逐变量，最贵            |
| prior        | 0         | 纯解析先验（符号未知，直到被测到） |

实测（8 阶 17 变量、起始 ±200 MHz 失谐）：**3–4 次求解 → 0.01 MHz**；
  
带 25% 交叉灵敏度 7–8 次 → 0.03 MHz。与文献"3–6 次精细仿真"一致。
  
diag 与 group 的收敛曲线逐位相同，group 只是多花 2 次求解。

### 提取跳变门（2026-10-08，防拟合跳变的病态发散）

PE 是「每轮独立的多候选拟合」（窗口 × 极点种子 × 去嵌入），其答案只是
**分段连续**：候选排名互换或所选零点跨过分支点时，提取矩阵会在轮间**跳变**，
即使几何是平滑移动的。把这种 (dx_f, dx_c) 喂给 Broyden，写进 B 的是「切换」
而不是物理——此后闭环连续数轮走错方向，就是病态发散的来源。

**判据**（`spacemap.JUMP_RATIO=3.0`、`JUMP_FLOOR_MHZ=10`）：健康轮的实测
Δx_c 与 B 的预测一致到运行残差以内（步长本来就是从该残差解出的）；切换
候选则偏差是残差的很多倍。超限即判跳变：**跳过该次 Broyden 更新**（B 保持
干净），x_f/x_c 照常推进（保留旧 x_c 会让后续差分基点错位、门永久锁死——
实测教训）。跳变轮与回弹轮各拦一次，之后差分恢复干净；若分歧持续，
`needs_rebuild`（连续两轮未降 → 重测 B）仍是兜底。

实测（Stand 合成模型，第 3 轮注入全耦合 +50% 跳变）：75.9 → 29.7 →
(跳变被拦) → 24.0 → 4.7 → **0.23 → 0.01 MHz，第 6-7 轮收敛**，10 轮预算
富余。测试：`test_a_mid_run_extraction_jump_does_not_derail_ten_rounds`、
`test_the_jump_gate_stays_quiet_on_a_smooth_run`（平滑下降零误报）。

### 自定义拓扑的提取重拟合（2026-10-09，"1-4 拟合值恒为 0"的根因）

PE 管线返回的是**折叠规范形**，而折叠形的非零位置 = 主线 + 两族折叠边
（i+j = n2−1 或 n2，与综合器 `_fold_free_indices` 同一集合）。自定义拓扑的
旁路边（CT 的 1-3、CQ/平行的 1-4 等）**不在其中**——提取在这位置读出的是
精确 0（实测：目标 M[1,4] = −0.1336，提取 3.2e-17，每轮如此），雅可比列恒
0，闭环永远调不动这些旋钮。

修复（`pe_core.fit_pattern_response` + `needs_topology_refit`）：提取后把
**目标稀疏模式**的矩阵 LM 拟合到提取响应（横向矩阵 `res["transversal"]`，
精确承载响应含损耗）。要点（全部实测）：

- **种子决定盆地**：固定拓扑的响应有多个近等价实现（失谐指派、CT 符号组
  合的离散分支），LM 锁定种子所在的盆地。种子=真值时 rms 3e-11；种子=理想
  矩阵时失谐 ≲0.5 带宽内精确，超过则停在不收敛（rmse ≥3e-3）。
- **闭环用 continuation**：种子=上一轮成功的拟合（`sm.topo_seed`），一旦某
  轮落对盆地，后续每轮精确；未落对时 `ok=False` 回退折叠形（修复前行为），
  几何调近后下一轮自动重试。本轮失败后不再重试（`topo_fit_gave_up`）。
- **判据 cap=1e-5**：成功解 rmse 在 1e-11..5e-9、失败解 ≥3e-3，中间空四个
  量级；rmse 大小与条目误差无关（实测 rmse 3e-3 的解条目偏 0.35，rmse 6e-2
  的解条目反而偏 0.014）——只有"VF 精度级"是可信标志。
- **两阶段拟合**：先冻结旁路解失谐/主线（大失谐时旁路与失谐纠缠会把一步
  拟合困进局部极小），再放开旁路。
- 对角**复数自由**（损耗）；S21 取幅度（偶阶 N+2 的常数相位约定）、S11 取
  复数锁相位——与 `synthesize_custom` 的 even_n2 配方相同。
- 旁路耦合旋钮在绑定表里归独立族「旁路耦合」——其 MHz/mm 灵敏度与相邻
  虹膜窗不同量级，混进「耦合窗」族会被探针族一致性检查拉去中位数。
- 提取卡（action=extract）同样接上：种子用理想矩阵（单次操作无 continuation）。

测试：`test_vfsp.py` 3 个（判定/真值种子恢复含损耗/理想种子半带宽存活）+
`test_spacemap.py` 集成 1 个（CQ 目标整轮：log 有拓扑重拟合、r1r3/r1r4 的
meas/sens 非零、族归属正确）。

### 三条硬规矩

1. **必须 `gauge_fix()`**（耦合矩阵只定义到节点符号翻转 `D·M·D`）。
2. 回退决策在 `verdict()`；**被拒绝的那次测量仍要进 Broyden**（已经付过求解的钱了）。
3. 连续两轮不降 → `needs_rebuild()` 重建 B（HASM 兜底）。

### 步长：限制加在响应空间，不是 mm  ← 2026-10-05 修

`B⁻¹r` 是牛顿步，只在局部成立。原先唯一的限制是绑定表的"位移上限 mm"，
  
而**留空 = 完全不限**，实测首轮就要求一步移动 164 MHz（≈一个带宽），
  
把设计甩出 PE 可信区，Broyden 再把虚构数据写进 B —— 表现为"拟合跳变"。

现在按"这一轮把矩阵项推动多少 MHz"来限制：

- `DEFAULT_STEP_FRAC_BW = 0.5` —— 一轮最多移动**半个带宽**。只缩长度、不改方向。
    
  同一个 mm 对谐振器是轻拍、对耦合窗是深渊，所以不能统一按 mm 限。
- `EXTRACT_MAX_FRAC_BW = 3.0` —— 提取结果偏离目标 >3 个带宽即**停机报错**，
    
  提示先把各腔手工调回通带。因为拟合残差 rms **不是证据**：离开可信区后它
    
  返回一个"看起来合理但不是本设计"的矩阵，rms 依然低。
- `MAX_PROBE_MM = 0.05` —— 探针步长上限（推荐步长 10%×值会把腔推离 276 MHz）。

> **最好的处方仍是让起始设计失谐 ≲1 个带宽**，不能指望 ASM 从很远的地方拉回来。



---

## 参数提取 PE（VFSp，唯一引擎）

从 s2p **反算**耦合矩阵，纯拟合、**完全不看理想矩阵**，所以对比结果是真的。

| 模块                          | 职责                                                                                                 |
| --------------------------- | -------------------------------------------------------------------------------------------------- |
| `filtersyn/hfss/vfsp.py`    | **提取引擎**：S11/S12/S22 联合矢量拟合，**S21 分子取满 N 阶**，再挑 Nz 个实频零点；分母由 Feldtkeller 恒等式 `E·T = F·F22 − P²` 重建 |
| `filtersyn/hfss/pe_core.py` | **共用底座**：低通映射、相位去嵌入、横向矩阵、拟合窗挑选                                                                     |
| `filtersyn/hfss/mvf.py`     | 入口 `mvf_extract` / `mvf_from_s2p`（历史名保留，内部只调 VFSp）                                                 |

### 为什么只有 VFSp（MVF 已移除）

出处：谢晗宇、吴边等《高阶S21拟合策略在耦合矩阵提取方法中的运用》，
  
西安电子科技大学学报 2024；上游 MATLAB 参考实现
  
`Yellowbooker/Coupling-Matrix-Extraction-Method-With-High-Order-Transmission-Coefficient-Fitting-Strategy`
  
（`VFSp.m` / `VFSp_R1.m`，本机克隆在 `vendor/` 下）。

步骤：① 低通映射 → ② 去嵌入 → ③ **S11/S12/S22 联合 VF**，
  
`S21 = [Σ c_k s^k]/∏(s−a_k)`，分子 **N+1 个系数（满是 N 阶）**，
  
S12 分块按 `1/|S12|^0.5` 加权（VFSp_R1）→ ④ 从 N 个零点里挑 **Nz 个
  
|Re s| ≤ 0.25** 的实频零点 → ⑤ 纹波因子 Er 用 `|S12/S11|` 最小二乘定标 →
  
⑥ `TE = F·F22 − P²` 的 **2N 个根**按实部排序劈成两半
  
（`E = poly(前半)`、`T = poly(后半)`）→ ⑦ 残数
  
`y11=(E−F+F22−T)/Yd`、`y12=−2P/Yd`、`y22=(E+F−F22−T)/Yd`
  
（`Yd = E+F+F22+T`）→ ⑧ 横向矩阵 → `to_folded`。
  
Feldtkeller 那一步对任意有损互易二端口是**恒等式**（见 `vfsp.py` 模块 docstring
  
里的推导），所以它既给出 N 极点横向网络，又不用假设无损。

**为什么用它**：`Nz` 猜错时，被移除的 MVF 会用多余的耦合路径去"解释"一个假
  
零点，长出一个**寄生腔**；VFSp 把分子取满 N 阶后**丢掉**多余零点即可，矩阵形状
  
始终合理。实测 S1（9 阶 3 零点，多要一个零点）：MVF 把第 4 个零点扔到
  
**~860 MHz**（离 1950 MHz 的通带一个 GHz），VFSp 的候选都还在带附近
  
（`test_vfsp_does_not_grow_a_cavity_where_mvf_does` 仍守这条）。17 份上游样例上
  
VFSp 全部给出 |M|max ≈ 1.02–1.12、带内 S21 误差 ≤ 0.24 dB（MVF 的通带 S11
  
误差最差到 15.7 dB，D9）。

- 合成往返（无损、无噪）精度 **1e−14** —— 该方法是恒等式。
- **零点预算是可见的**（`n_all`/`n_found`/`n_dropped`/`nz_stats`）：满 N 阶分子
    
  永远产生 N 个根，选择步骤只留 Nz 个，其余**丢弃**。GUI 在拟合图上把零点画出来
    
  ——**橙色实线**= 落在虚轴上的物理零点（底部实心点），**灰色虚线**= 复频率赝像
    
  （只是分子多项式的性质，不参与响应）。落在扫频范围外的钉在图边缘并计数。
    
  结论行直接写「要求 N 个 / 选出 M 个（丢弃 K 个）/ 其中虚轴上 P 个」；少于目标
    
  时标红提示「数据本身不支持这么多零点」。这正是「有没有多出虚拟零点」的直接答案。
- `rms` 是窗口内线性 rms；它只作报数用，**不作为可信度判据**
    
  （残差被带外 |S11|≈1 主导），所以告警阈值随结果走：`res["rms_warn"]`。
    
  另给 `res["rms_inband"]`（|Ω|≤1 内）用于跨引擎比较。
- 论文默认拟合窗 **|Ω| ≤ 3.5**（`w_lim`）；多起点再叠加"整段扫频"候选。

## HFSS 求解隔离（GUI 不会再卡死）

精细仿真是**一条同步的 AEDT COM 调用**。它一旦挂住（AEDT 弹了模态框、或求解器
  
不返回），调用线程会**握着 GIL 一起卡住**，于是整个 Web 服务冻住：端口还在
  
LISTENING、TCP 也还能连上，但任何请求（页面、状态轮询、「停止」）都没有回包——
  
表现就是"点了没反应"。

对策是**把求解放进子进程**（`filtersyn/hfss/sim_worker.py`）：

- 父进程只 `proc.communicate(timeout=…)` 等待，**期间释放 GIL**，所以服务器永远
    
  响应；界面不冻，「停止」也能立刻从外面 `taskkill /F /T` 掉那个子进程。
- 循环逻辑（PE / Broyden / 响应判定）仍留在父进程，`_SM` 跨轮状态不受影响。
- **写变量同样走子进程**（`action="write"`）。只隔离求解是不够的：父进程的
    
  `GetVariables` 会报 *AEDT API Error*，而新起的子进程连同一个 design 完全正常；
    
  那条「探针后恢复几何」的写一旦抛出，仿真/PE/探针就全白干了。恢复现已改为
    
  **非致命**（记 ⚠ 继续跑），因为它只是礼节，下一轮仿真会重写变量。
- `action="read"` 是**恢复路径**：父进程读到 0 个变量时先在子进程重读一次，
    
  成功则带 `recovered` 返回；仍空才报「COM 失效，请重新连接」——不再让绑定表
    
  静默清空。
- 子进程回来后由 `_parse_sim_result` 解析 stdout 的一行 JSON。
- 测试替身（`FakeHFSS`，不是真正的 `HFSSDriver`）走 inline，不隔离。

**导出必须校验**（`_verify_export`）：闭环跨轮复用固定文件名
  
（`_sm_base.s2p`、`_sm_probe_N.s2p`），一旦某轮导出失败，旧文件还在，"文件存在"
  
就是真的而数据是**上一轮**的——于是矩阵从旧几何反算出来，闭环悄悄去追一个
  
并不存在的滤波器。所以每轮都要求：文件是**本轮新写的**（mtime）、**能解析**、
  
频点数 ≥ 3、S21 齐全，否则直接停轮，绝不拿去拟合。

求解超时默认 900 s，可用环境变量 `FS_SIM_TIMEOUT` 调。

## s2p 读取与"频带锚定单位救援"

HFSS 的导出**不一致**：同一次闭环、同一轮里，`_sm_base.s2p` 有时**完全没有
  
`#` 选项行**（GHz 数值裸奔），`_sm_probe_1.s2p` 却正常带 `# HZ S MA R 50`。
  
解析器不硬要 `R`（否则会丢掉整行声明、把 GHz 读成 Hz —— 曾经就这样产生过
  
1e10 的"耦合矩阵"和 1e23 MHz 的残差）。

读 s2p 时由调用方传入已知工作频带 `band_hz=[f0±BW/2]`；无选项行或单位矛盾时，
  
按 `UNIT_RESCUE` 逐个 decade 试，唯一能把网格落到频带的就采用，否则拒绝。
  
不传 `band_hz` 时直接拒绝。

## AEDT 会话生命周期（自动断连）

`HFSSDriver.disconnect()` 原先只把引用置空、**从不调用 `release_desktop()`**，
  
于是 AEDT 桌面进程（和它锁着的工程）一直活着 —— 用户报的"关了 GUI，HFSS
  
还是被占用中"。现在：

- **归属判定 `_spawned`**：`new_session=True`，或连接前 `tasklist` 查不到
    
  `ansysedt.exe` → 会话是我们启动的，断开时**关掉它**；否则只解除 COM 引用，
    
  **绝不 quit 用户自己开着的 HFSS**。
- 三层自动断连：关闭页面（`pagehide` → `sendBeacon`）、服务器退出
    
  （`atexit` + SIGINT/SIGTERM/SIGBREAK）、闲置看门狗（默认 1800 s，
    
  `FS_HFSS_IDLE_SECONDS` 可调，且只在无 HFSS 请求在飞时动作）。
- 前端有「断开连接」按钮；绑定表新增「**首步值**」列（闭环第 1 步的取值，
    
  步长/上下限都对照它来定）。

### 父进程 grip 自愈（2026-10-08，“点开始没反应”的根因之一）

**实测**：sim_worker 子进程每跑完一次（solve/write/read），**父进程自己的
AEDT grip 就陈旧**——重连后读 17 个变量正常，子进程写一次，父进程立刻读到
0 个 / 闭环里 `GetProjectList` 抛 `GrpcApiError`。闭环因此在第一秒就 500，
前端只弹一条顶部 banner，从页面下方看就是“点了没反应”。

对策（`gui_server._hfss_grip_alive` + `_hfss_ensure_live`）：

- fit / variables 入口先做一次**真实 gRPC 探测**（读变量表，空 = 死）；
- 死了就**静默重连**（约 1.6 s），**绝不 release 旧 grip**（对自有会话
  release = 关掉 AEDT），`_spawned` 归属标记手工继承；
- 步骤①的综合结果持久化到 `out/last_synthesis.json`，服务器重启自动
  恢复——否则每次重启后「开始闭环」都退回“请先综合一次”；
- 500 响应带 `where`（出错文件:行号），traceback 落 `out/server_errors.log`；
  前端把闭环失败同时写进状态区，并给每一轮加“已用时”秒表。

### 几何越界 = 上下限的职责（护栏已按用户要求移除）

早期版本在预测步长会把正尺寸推到 ≤0 时**拒绝写入**。已移除（2026-10-08，
用户定论）：非正值可能只是建模约定，越界防护交给绑定表的**每变量上下限**
（`lo/hi`，预测后 clamp），闭环不做特殊拦截。固化测试
`test_a_collapsing_step_is_written_anyway_the_guard_is_gone`。

---

## 用法

```bash
# 启动（clean venv，见文末运行环境）
python -m filtersyn.gui_server            # http://127.0.0.1:8765
```

1. **连接** → 挂到已打开的 AEDT（v242），列出全部设计变量；
2. **绑定** → 每个自由度的角色（谐振 / 耦合 / 抽头）自动识别，可手动改；
     
   每变量设 探测步长 / 位移上限 / 上下限（首步值列给出起始参照）；
3. **目标** → 用步骤 ① 综合出的矩阵算理想响应（`hfss/target.py`）；
4. **迭代** → 开始空间映射闭环；`只算不写入` 为预览模式，达标或最好的几何
     
   需要点「把优化后的数值写入 HFSS 工程」才落地。

变量写入 HFSS 统一保留 **4 位小数**（`automation.round4`）—— 这不只是好看：
  
雅可比用的是 `(x_pert, S(x_pert))` 差分，x 必须是 HFSS 真正持有的那个值。

## 运行 / 测试

```bash
pip install -r requirements.txt
sh run_tests.sh                 # 全量：431 passed / 2 skipped（约 6–10 min）
PYTHONPATH=. python examples/synth_demo.py
```

- `run_tests.sh` 固定用 clean venv 并钉住 BLAS 单线程。
- **pytest 的临时目录走项目内 `.pytest_tmp/`**（`PYTEST_DEBUG_TEMPROOT`，
    
  在 `conftest.py` 里 setdefault）。默认落在 `%TEMP%` 时，被中断的运行会留下
    
  `garbage-*` 树并累积，清理时触发批量删除闸门 → 统计行被吞 + exit=1，
    
  **看起来像测试失败其实 0 失败**。
- `tests/test_env.py` 是环境守卫：numpy ≥2.3 或 BLAS 没钉到 1 → 直接失败。
- 前端没有浏览器环境，用 `node tests/smoke_dom.js` 做 stub-DOM 冒烟。

## 本机运行环境备注

- Python 3.13.14；**numpy 必须 2.2.6（<2.3）**。
    
  两个 venv 都已修到该版本，可互换：
  - `C:/Users/arisp/.workbuddy/binaries/python/envs/clean/Scripts/python.exe`
  - `C:/Users/arisp/.workbuddy/binaries/python/envs/default/Scripts/python.exe`
- venv python 启动加 `-X frozen_modules=off`。
- 装包走 PowerShell 工具通道（bash 前台跑 pip 会被 SIGTERM）。注意 pip 的
    
  notice 走 stderr 会让调用方报 `NativeCommandError`，但 `Successfully installed`
    
  说明装好了 —— 别被末尾红字误导。
- HFSS：Ansys EM 2024 R2 (v242)，PyAEDT **1.8.0**。1.8 起导入名是
    
  `from ansys.aedt.core import Hfss`（不是 `pyaedt`），构造参数是
    
  `new_desktop` / `version`（不是 `new_desktop_session` / `specified_version`）。
- 导出 s2p 必须给 `export_touchstone` 传**绝对路径**，否则落到 AEDT 工作目录。
- 单次真实求解 ~30–40 s。偶发 `analyze_setup` 返回 False，已重试 2 次。

## 内核数学说明

耦合谐振器网络采用理想导纳逆变器 + 并联谐振器（L=C=1）模型，节点方程：

```
A(w) = diag(1/Qe1, 0, ..., 0, 1/Qe2) + j(x(w) I + K),  x = w/w0 - w0/w

S11 = 1 - 2 J01^2 [A^-1]_11
S21 = -2 J01 JNL [A^-1]_N1
```

由于理想逆变器与频率无关、谐振器电纳恰为 j·x，该模型与低通原型在
  
Ω = x/FBW 处**严格**等价（非窄带近似）。测试以机器精度对照解析 Chebyshev
  
响应 |S21|² = 1/(1 + ε² Tn²(Ω)) 验证。

设计公式：κ\_{i,i+1} = FBW/sqrt(g_i g\_{i+1})，Qe1 = g0 g1/FBW，
  
Qe2 = gN g\_{N+1}/FBW。偶数阶为不等终端（g\_{N+1} ≠ 1）。

**有损插损的多项式位移恒等式**：A = G + jΩC + jM，其中 C = diag(0,1,…,1,0)
  
恰为谐振器投影 ⇒ 均匀 Q 损耗 δ=1/(Q_u·FBW) 加对角 ⇒ **A_loss(Ω) = A(Ω − jδ)**。
  
插损因此只依赖响应多项式、与拓扑无关，毫秒级可算，不需要矩阵综合。

## v3（2026-10-25）：矩阵拟合整体移除，准备重写

- **已删除**：`hfss/vfsp.py`、`hfss/mvf.py`、`hfss/pe_core.py`、
  `hfss/diplexer_pe.py`、`hfss/spacemap.py`（ASM 闭环，依赖提取）及其
  测试；GUI 提取卡与 ASM 卡换成占位说明；`/api/hfss` 的
  `extract / compare / fit / apply / clear_stop` 为占位桩（`stop` 保留
  杀求解子进程能力）。
- **保留**：综合全链（prototype / generalized / topology /
  coupling_matrix / diplexer / optimizer）、HFSS 连接与变量绑定
  （s2p / automation / sim_worker / target）、双工器综合、GUI 页 1。
- 旧实现完整保留在 `../filter_studio_v2/`，重写时可随时对照。
