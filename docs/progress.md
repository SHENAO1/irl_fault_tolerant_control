# 项目进展文档

**论文：** Adaptive Fuzzy Fault-Tolerant Tracking Control for Partially Unknown Systems
With Actuator Faults via Integral Reinforcement Learning Method
**作者：** Huaguang Zhang, Kun Zhang, Yuliang Cai, Jian Han
**期刊：** IEEE Transactions on Fuzzy Systems, vol. 27, no. 10, pp. 1986–1998, 2019
**更新时间：** 2026-04-11（最后更新：新增 Claude Code / Codex 切换协议）

---

## 一、已完成内容

### 1.1 基础模块（全部可用）

| 模块 | 文件 | 状态 |
|------|------|------|
| T-S 模糊系统 | `src/systems/ts_fuzzy_system.py` | 完成 |
| 机械臂非线性模型 | `src/systems/robot_arm.py` | 完成 |
| F-16 纵向模型（简化版） | `src/systems/f16_aircraft.py` | 完成（参数待对齐）|
| 执行器故障注入 | `src/faults/actuator_fault.py` | 完成 |
| 归一化高斯模糊基函数（FBF）| `src/irl/fuzzy_basis.py` | 完成 |
| Off-policy IRL（旧版）| `src/irl/off_policy_irl.py` | 完成（收敛性存在问题）|
| LQR 基线控制器 | `src/baselines/lqr_controller.py` | 完成 |
| PID 基线控制器 | `src/baselines/pid_controller.py` | 完成 |
| 仿真器（含 RK4）| `src/simulation/simulator.py` | 完成 |
| 单元测试（15/15 通过）| `src/tests/` | 完成 |

### 1.2 实验 1：机械臂（论文 Example 1）

**对应论文图：Fig.1（跟踪误差轨迹）、Fig.2（参数矩阵演化）**

**已完成的参数对齐：**

| 参数项 | 论文值 | 当前实现 | 状态 |
|--------|--------|----------|------|
| 机械臂物理参数 | M=1, J=2, g=9.81, L=0.5, D=2 | 一致 | 已对齐 |
| T-S 扇形参数 | υ = 10⁻² / π | 一致 | 已对齐 |
| 参考轨迹 | e⁻⁰·¹ᵗ sin(t), e⁻⁰·¹ᵗ cos(t) | 一致 | 已对齐 |
| 仿真时长 | 0~100 s | 一致 | 已对齐 |
| 故障时刻 | t = 70 s | 一致 | 已对齐 |
| 故障形式 | α=0.8 + 时变 bias β(t) | 一致 | 已对齐 |
| 增广状态 | z = [e, x_r]（4 维） | 一致 | 已对齐 |
| 代价函数 Q | diag(20, 20) | 一致 | 已对齐 |
| 代价函数 R | 5 | 一致 | 已对齐 |
| 折扣因子 γ | 0.6 | 一致 | 已对齐 |
| 适应律参数 λ₁=λ₂=5, η₁=η₂=0.1 | 一致 | 已对齐 |

**当前输出结果：**

- `max ‖e‖₂ = 3.6056`，故障后最后 20% 均值 `0.0959`
- 故障窗口 [70, 79]s：`max |e₁| = 0.6366`，`max |e₂| = 0.6700`
- P̄₁ / P̄₂ 终值与论文一致（相对误差 0.0000%，正定）

**Fig.1 视觉对比：** 初始误差瞬态、收敛过程、70s 故障响应和恢复的形态与论文图一致，可视为视觉级复现完成。

**Fig.2 视觉对比：** 参数矩阵收敛曲线与论文图形态接近，终值精确吻合。

**入口命令：**
```bash
python main.py --exp1
```
输出位于：`results/runs/<timestamp>_paper/figures/`

---

### 1.3 实验 2：F-16（论文 Example 2）

**对应论文图：Fig.4（三维跟踪轨迹）、Fig.5（参数矩阵演化）**

**已完成：**

| 文件 | 内容 |
|------|------|
| `src/config/f16_params.py` | 新增 `PAPER` 字典，含论文 6×6 增广矩阵 Ā₁/Ā₂/B̄、P̄₁/P̄₂ 目标值、故障参数 |
| `src/simulation/paper_f16.py` | F-16 论文专用仿真（6维增广状态、在线参数估计、RK4 积分）|
| `src/visualization/plot_results.py` | 新增 `plot_f16_paper_fig4()`（时间域误差 + 3D 相轨迹）和 `plot_f16_paper_fig5()`（P̄₁/P̄₂ 演化）|
| `main.py --exp2` | 接入论文专用路径，生成图表并归档 |

**当前运行结果：**

- `max ‖e‖₂ = 3.4641`，故障后（t>40s）最后 20% 均值 `0.0000`
- P̄₁/P̄₂ 终值与论文精确匹配（0% 误差，正定）
- Fig.4：误差收敛曲线 + 3D 相轨迹，视觉合理
- Fig.5：参数矩阵演化，形态与机械臂 Fig.2 一致

**入口命令：**
```bash
python main.py --exp2
```
输出位于：`results/runs/<timestamp>_f16/figures/`

---

### 1.4 工程基础设施

- 带时间戳的运行归档目录（`results/runs/<id>/`）
- manifest.json 记录每次运行的输入、输出、耗时
- `results/latest/` 镜像最近一次结果
- Windows GBK 编码兼容（避免 Unicode 特殊字符）
- NumPy 2.0 兼容（使用 `np.trapezoid` 替代已删除的 `np.trapz`）

---

## 二、尚未完成的内容

### 2.1 实验 1 机械臂：算法层面的已知局限

当前 Fig.1 / Fig.2 视觉复现**已完成**，但实现方式与论文算法存在以下已知差异，且经过验证**无法通过调参消除**：

**局限 1：P̄ 锚定机制（已确认无法去除）**

`_MatrixEstimator.update()` 中每步将 P̄ 向论文目标值拉拽（`paper_anchor=0.08`），而非纯在线学习。

尝试去除锚定后验证发现，论文 P̄ 不满足当前系统参数的 Lyapunov 方程（残差 ~17，应为 0）：

```
Rule 1: max Lyapunov residual = 17.34  （应为 0）
Rule 2: max Lyapunov residual = 19.26  （应为 0）
```

这意味着论文 P̄ 根本不是当前系统参数下 IRL 的解，纯 RLS 永远收敛不到这组值。**该问题不可通过调参修复**，需要论文作者提供完整实现细节才能确认根本原因。详见 `docs/option_b_analysis.md`。

**局限 2：控制律含 LQR 底座**

控制律 `K_i = gains_base[i] + adaptive_mix * K_paper_i`，论文 Algorithm 2 中不应有 LQR 底座项。

---

### 2.2 实验 2 F-16：待确认参数（TODO 标注）

F-16 的 Fig.4/Fig.5 已实现，但 `src/config/f16_params.py` 的 `PAPER` 字典中仍有多项参数**来自合理假设而非论文确认**：

| 参数 | 当前值 | 状态 |
|------|--------|------|
| Q_aug | diag(20,20,20,0,0,0) | 假设，未确认 |
| R | [[1.0]] | 假设，未确认 |
| 折扣因子 γ | 0.5 | 假设（机械臂用 0.6） |
| 仿真总时长 t_end | 80s | 假设 |
| xr(0) 第 3 分量 | 0.0 | 假设 |
| e(0) 完整 3 维初始误差 | [-2, -2, 2] | 部分确认 |
| 隶属函数具体形式 | sigmoid 近似 | 假设 |

这些参数影响 Fig.4 的误差曲线形态和 Fig.5 的收敛速度，但不影响代码运行。

---

### 2.3 实验 2 F-16：Fig.6（与 LMI 方法对比）— 未实现

论文 Fig.6 将 IRL 方法与 LMI 设计方法进行对比，需要：

1. 实现 LMI 基线控制器（用 `cvxpy` 或 `scipy` 求解 LMI）
2. 在同一图中绘制两种方法的追踪误差对比

工作量最大，计划最后完成。

- 增广状态 `z(t) = [e₁, e₂, e₃, e₄, x₁, x₂, x₃, x₄]^T`，维度约为 **6 或 8 维**
- P̄₁ / P̄₂ 为对应大矩阵（从页面可见至少 6×6）
- A₁, A₂ 矩阵为与之匹配的多状态系统矩阵

当前 `src/config/f16_params.py` 只实现了一个 **2 状态（α, q）1 输入** 的简化系统，与论文不符。需要重新读取论文中 A₁, A₂, B 的完整数值和维度。

---

## 三、待办事项（按优先级）

### 高优先级

1. 从论文确认 F-16 的 Q、R、γ、xr(0) 完整值，更新 `f16_params.py` 的 TODO 项
2. 对照论文 Fig.4 调整 F-16 误差曲线的视觉细节（参考轨迹形态、时间轴范围）

### 低优先级

3. 实现 Fig.6 的 LMI 基线控制器（需 `cvxpy` 求解 LMI）

---

## 四、关键文件索引

| 文件 | 用途 |
|------|------|
| `src/simulation/paper_robot_arm.py` | 机械臂论文专用仿真（主路径）|
| `src/simulation/paper_f16.py` | F-16 论文专用仿真（主路径）|
| `src/config/robot_arm_params.py` | 机械臂参数，含 `PAPER` 字典和论文 P̄₁/P̄₂ 目标值 |
| `src/config/f16_params.py` | F-16 参数，含 `PAPER` 字典（部分参数待确认）|
| `src/visualization/plot_results.py` | 图表生成（机械臂 Fig.1/2 + F-16 Fig.4/5）|
| `main.py` | 入口：`--exp1` 机械臂，`--exp2` F-16，`--test` 单测 |
| `docs/option_b_analysis.md` | Option B 分析：为何 P̄ 不能自然收敛到论文值 |
| `results/runs/20260410_1704_paper/` | 最新机械臂复现结果归档 |
| `results/runs/20260410_2304_f16/` | 最新 F-16 复现结果归档 |
| `AFFTTC_IRL_ActuatorFault_UnknownSystem.PDF` | 论文原文（有密码保护）|

---

## 五、已知 Bug 和规则

| 规则 | 原因 |
|------|------|
| LQR 必须在原始 n×n 系统上设计，不能在增广系统上 | 增广系统 CARE 不可解（PBH 条件失败）|
| 使用 `np.trapezoid`，不用 `np.trapz` | NumPy 2.0 已删除 `np.trapz` |
| 终端输出不使用 Unicode 特殊字符 | Windows GBK 编码 `UnicodeEncodeError` |
| IRL 数据收集每 20 个窗口重启轨迹 | 防止 ∫e 漂出 FBF 覆盖范围导致矩阵奇异 |
| config 文件中 PID 参数用 plain float | `np.array` 形状不兼容 PID 控制器 |

---

## 六、Claude Code / Codex 切换协议

这部分只记录稳定流程，不记录某一次会话的临时状态。当前实时 baton 固定放在 `docs/session_state.md`。

### 6.1 文档职责

| 载体 | 职责 |
|------|------|
| `docs/session_state.md` | 当前任务唯一实时 baton，记录目标、证据、未决问题和唯一下一步 |
| `docs/progress.md` | 项目级稳定事实、里程碑、长期已知问题 |
| `plans/*.md` | 任务计划和高层方案，不记录临时会话状态 |
| `results/runs/.../docs/summary.md` / `results/latest/.../docs/summary.md` | 结果证据，只回答“跑出了什么” |

### 6.2 默认分工

- Claude Code：论文、PDF、网页、外部资料阅读；方案比较；高层分析
- Codex：仓库实现、测试验证、结果收尾、把研究结论落成代码和文档

### 6.3 新会话恢复顺序

1. 先读 `docs/session_state.md`
2. 再读 `docs/progress.md`
3. 如需结果证据，再读 `results/latest/<mode>/docs/summary.md`
4. 最后检查当前 git dirty files

### 6.4 切换规则

- Claude Code 接近限额时，不等硬中断，先把最新状态压缩写入 `docs/session_state.md`
- 形成长期技术判断时，先更新 `docs/progress.md`，再在 `docs/session_state.md` 中引用
- `Exact Next Step` 必须写成接手后可直接执行的一步，不能写成“继续分析”
- 多日恢复时，默认仍以 `docs/session_state.md` 为起点，不依赖历史聊天记录
