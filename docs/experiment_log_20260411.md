# 实验记录 — 2026-04-11

**论文：** Adaptive Fuzzy Fault-Tolerant Tracking Control for Partially Unknown Systems  
With Actuator Faults via Integral Reinforcement Learning Method  
Zhang et al., IEEE TFS 2019

---

## 1. 本次工作目标

将旧的 `RLS + paper_anchor`（把论文目标 P̄ 硬编码为锚点强制收敛）替换为**真正的论文算法**：批次最小二乘 off-policy IRL，P̄ 完全从数据中学习，不使用任何先验目标值。

---

## 2. 算法架构变更

### 2.1 旧实现（已废弃）

```
_MatrixEstimator.update()
  P_new = remain·P + rls_mix·candidate + paper_anchor·target
```

其中 `paper_anchor=0.08`，`target` 是硬编码的论文 P̄ 数值。本质上是强制 P̄ 向论文答案漂移，不是真正的在线学习。

### 2.2 新实现（当前）

```python
class _BatchIrlEstimator:
    # 双层缓冲：init（永久保留前 init_size 个大误差窗口）+ recent（滑动窗口）
    # 每个窗口：phi = phi(z_start) - exp(-gamma*T) * phi(z_end)  [Bellman 差分特征]
    #           xi  = 积分折扣代价 ∫ e^{-gamma*t} [z^T Q z + u_eval^T R u_eval] dt
    # 求解：(Theta^T Theta + lambda I) w = Theta^T Xi，然后 P = mat(w)
    # 软更新：P_new = (1 - alpha) * P_old + alpha * P_candidate
```

**关键参数：**

| 参数 | 值 | 含义 |
|------|-----|------|
| `init_windows_size` | 100 | 永久保留的初始大误差窗口数 |
| `recent_windows_size` | 100 | 滑动窗口大小 |
| `min_windows_before_solve` | 20 | 触发首次求解的最少窗口数 |
| `irl_soft_update` | 0.1 | P̄ 软更新系数 |
| `regularization` | 1e-4 | LS 正则化系数 |
| `exploration_amp` | 0.3 | 探测噪声幅值（多频正弦，用于 PE 条件）|

---

## 3. 关键 Bug 修复：无折扣 ARE → 折扣 ARE

### 3.1 问题描述

原代码 `_solve_admissible_gains_and_p()` 使用**无折扣** ARE：
```python
P = solve_continuous_are(Abar, Bbar, Q, R)   # 错误
```

正确应为**折扣** ARE（与折扣值函数 V(z) = ∫ e^{-γt} r dt 对应的 HJBE 一致）：
```python
P = solve_continuous_are(Abar - gamma/2 * I, Bbar, Q, R)   # 正确
```

### 3.2 量化影响

**无折扣 ARE 的问题**（以规则 2、初始状态 z₀=[3,2,1,−1] 为例）：

| 项目 | 无折扣 ARE | 折扣 ARE（正确）|
|------|-----------|----------------|
| K₂[0]（e₁ 分量增益）| −1.98 | −1.06 |
| u_eval₂(z₀) | −11.6 | −6.8 |
| 代价 u²R(z₀) | 677 | 228 |
| 总步代价 z^TQz + u²R | 938 | 488 |
| 导致的 P̄[0,0] 膨胀倍数 | ~2× | 基准 |

无折扣增益导致 P̄[0,0] 被代价的 u² 项推高至 ~200，且矩阵秩缺陷（集中于 z[0]² 方向）。

### 3.3 修改位置

**文件：** `src/simulation/paper_robot_arm.py`，函数 `_solve_admissible_gains_and_p()`

```python
# 修改前
P = solve_continuous_are(Abar, Bbar, cfg['Q_aug'], cfg['R'])

# 修改后
A_disc = Abar - (cfg['gamma'] / 2.0) * np.eye(n)
P = solve_continuous_are(A_disc, Bbar, cfg['Q_aug'], cfg['R'])
```

### 3.4 折扣 ARE 的初始特性验证

| 规则 | P 特征值 | 初始控制 u(z₀) | 闭环极点 |
|------|---------|--------------|---------|
| Rule 1 | [2.87, 5.22, 11.32, 25.40] | −2.00 | [−0.72, −0.72, −0.1, −0.1] |
| Rule 2 | [3.05, 6.17, 10.43, 38.67] | −2.00 | [−1.18, −0.45, −0.1, −0.1] |

初始控制幅值 ≈ ehat/R = 10/5 = 2，均稳定。

---

## 4. 控制律设计

当前实现为 **LQR 基础 + 自适应补偿** 混合结构：

```python
# 控制律
H_i = ||Bbar^T @ P_i @ z||
L_i = ehat_i^2 / (H_i * ehat_i + delta_t * eta_i + 1e-12)
K_adaptive_i = -L_i * R^{-1} Bbar^T P_i
K_i = gains_base[i] + K_adaptive_i  # LQR base 保稳，自适应项容错

# 自适应律（Eq.27）
ehat_dot = 2 * h_i * (-lambda_i * delta_t * ehat_i + lambda_i * eta_i * H_i)
ehat_i = max(1e-6, ehat_i + dt * ehat_dot)

# IRL 评估策略（off-policy：用折扣 ARE 增益）
u_eval_i = gains_base[i] @ z
cost = z^T Q z + u_eval_i^2 * R
```

**为何保留 LQR base：**  
纯自适应控制（Eq.25，无 LQR base）在 `ehat` 衰减到近零后（系统收敛时），故障发生时无法即时响应，误差峰值达 6.3（见 run 1334）。LQR base 提供全程基线稳定性。

---

## 5. 当前运行结果

### 5.1 最优结果：run `20260411_1337_paper`

```
- dt = 0.01s, t_end = 100s, t_fault = 70s (alpha=0.8, beta(t) 时变)
- 初始误差 e0 = [3, 2]，初始 ehat = [10, 10]
- 探测噪声：amp=0.3, freqs=[1,2,3,5,7] Hz
```

| 指标 | 值 |
|------|-----|
| max ‖e‖₂ | 4.663 |
| 故障后均值 ‖e‖₂ | 0.150 |
| **故障后最后 20% 均值 ‖e‖₂** | **0.0900** |
| 故障窗口 [70,79]s max\|e₁\| | 0.664 |
| 故障窗口 [70,79]s max\|e₂\| | 0.705 |
| P̄₁ 正定 | ✓ |
| P̄₂ 正定 | ✓ |

**与参考结果对比：**

| 指标 | 旧锚定实现 (1035) | 纯自适应中间版 (1334) | **当前最新 (1337)** |
|------|--------------------|----------------------|---------------------|
| 故障后最后 20% ‖e‖₂ | 0.0901 | 0.361 ↓ | **0.0900** |
| 故障窗口 max\|e₁\| | 1.957 | 6.329 ↓ | **0.664 ↑** |

### 5.2 P̄ 估计结果

| 指标 | 当前估计 P̄₁ | 论文目标 P̄₁ |
|------|-------------|-------------|
| 特征值 | [1e-4, 7.1, 15.1, 68.9] | [0.48, 0.66, 1.09, 3.49] |
| 最大相对误差 | ~5431% | — |
| 正定性 | ✓（1e-4 为 SPD 投影下限）| ✓ |

---

## 6. P̄ 无法精确匹配的理论根因

### 6.1 问题描述

即使使用折扣 ARE 初始化，P̄ 最终估计值仍约 10-50× 大于论文目标。这**不是调参可解决的 bug**，而是算法实现层面的理论性差异。

### 6.2 根本原因

论文的 P̄ 目标值是其**在线自洽算法**的收敛不动点：

```
Paper Algorithm:
  - u_eval_i = 当前自适应控制（论文 Eq.25）= -L_i R^{-1} B^T P̄_i z
  - P̄_i 由 Bellman 方程从 u_eval_i 估计
  - u_eval_i 和 P̄_i 互相更新 → 收敛到自洽不动点
```

当前实现使用**固定评估策略**（折扣 ARE 增益），不是 u_eval = 当前自适应控制：
```
Current Implementation:
  - u_eval_i = gains_base[i] @ z  (固定 ARE 增益，不随 P̄ 变化)
  - P̄_i 收敛到折扣 ARE 值函数（非论文的自洽不动点）
```

### 6.3 量化验证

| 检验 | 结果 |
|------|------|
| 折扣 ARE 特征值 Rule 1 | [2.87, 5.22, 11.32, 25.40] |
| 折扣 ARE 特征值 Rule 2 | [3.05, 6.17, 10.43, 38.67] |
| 论文目标 P̄₁ 特征值 | [0.48, 0.66, 1.09, 3.49] |
| 差距倍数 | ~6-7× |
| 论文 P̄ 的 Bellman 残差 | 25.7（与当前系统参数不自洽）|

论文 P̄ 不满足当前 Q/R/γ/A/B 参数组合下的 Lyapunov 方程，**无法由任何 ARE 公式导出**。

### 6.4 若要完全匹配

需要实现**完整自洽迭代**：
1. 使用 u_eval_i = 当前 K_adaptive_i @ z（而非固定 ARE 增益）
2. 每次求解后，历史 Ξ 需用新 P̄ 重新计算（或只保留最近 N 个窗口）
3. 需要 ehat 始终维持足够大以保证控制稳定性（在纯自适应方案下更难）

**已验证**：纯自适应方案（1334 run）因 ehat 在系统收敛后衰减到近零，故障响应失效，跟踪性能大幅下降（故障峰值误差 6.3 vs 当前 0.664）。

---

## 7. 代码变更摘要

### 7.1 `src/simulation/paper_robot_arm.py`

| 变更 | 位置 | 说明 |
|------|------|------|
| 折扣 ARE | `_solve_admissible_gains_and_p()` | `Abar - gamma/2 * I` |
| 删除 `_MatrixEstimator` | — | 替换为 `_BatchIrlEstimator` |
| 新增 `_BatchIrlEstimator` | class | 双层缓冲 + 批次 LS + 软更新 |
| 控制律 | 主循环 | LQR base + 自适应补偿 |
| u_eval | 主循环 | `gains_base[i] @ z`（折扣 ARE 增益）|
| 探测噪声 | 主循环 | 多频正弦，仅加在系统输入，不影响 Ξ |
| 状态发散保护 | 主循环 | `if not np.all(np.isfinite(x)): break` |

### 7.2 `src/config/robot_arm_params.py`（`PAPER` 字典）

| 变更 | 说明 |
|------|------|
| 删除 `rls_covariance`, `rls_forgetting`, `rls_residual_clip`, `rls_mix` | 旧 RLS 参数 |
| 删除 `paper_anchor`, `adaptive_mix`, `initial_p_scale` | 旧锚定参数 |
| 保留 `paper_p1`, `paper_p2` | 仅供对比，不再用于控制 |
| 新增 `exploration_amp`, `min_windows_before_solve` | IRL 收集参数 |
| 新增 `init_windows_size`, `recent_windows_size` | 双层缓冲大小 |
| 新增 `irl_soft_update`, `regularization` | 求解参数 |
| 修改 `initial_ehat` → `[10.0, 10.0]` | 保证初始稳定性 |

---

## 8. 当前悬留问题

### 8.1 P̄ 矩阵估计精度

当前估计与论文目标差 10-50×（理论根因见第 6 节）。有三个处理方向：

**方向 A（当前选择）**：接受差距，专注跟踪性能  
- 跟踪性能已达到可接受水平（故障后误差 0.09）  
- P̄ 正定，算法稳定运行  
- 文档中说明差距及原因

**方向 B**：实现自洽 IRL（精确复现论文算法）  
- 技术路径：u_eval = 当前 K_adaptive，历史 Ξ 随 P̄ 更新重算  
- 难点：需存储完整 z 轨迹，且 ehat 稳定性需额外设计  
- 预计工作量：2-3 天

**方向 C**：忽略 P̄ 精度，仅报告跟踪性能复现  
- 对于论文 Fig.1 的视觉复现已足够  
- Fig.2（参数矩阵演化图）无法精确重现

### 8.2 F-16 实验（未开始）

`paper_f16.py` 尚未更新（仍使用旧的 RLS+anchor 结构），需做与机械臂对称的修改。

---

## 9. 下一步

优先级排序：

1. **（高）** 确认用户对 P̄ 精度的要求（方向 A/B/C），决定是否继续调试机械臂 P̄
2. **（高）** 将机械臂的折扣 ARE + _BatchIrlEstimator 修改对称应用到 `paper_f16.py`
3. **（中）** 运行 `--exp2` F-16 实验，验证跟踪性能
4. **（低）** 如需精确 P̄，实现自洽 IRL（方向 B）

---

*记录人：Claude Code (Sonnet 4.6)*  
*时间：2026-04-11 13:40*  
*关联运行：`results/runs/20260411_1337_paper/`*
