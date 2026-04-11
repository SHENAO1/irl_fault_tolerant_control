# Robot Arm Exact Path Formula Mapping

本文档对应机械臂 `Example 1` 的 strict paper path，实现文件为
`src/simulation/paper_robot_arm_exact.py`。该路径不使用 `LQR baseline`、
`solve_continuous_are`、或论文目标矩阵锚定。

## Scope

- 入口：`python main.py --exp1-exact`
- 运行模式：`paper_exact`
- 主实现：`run_paper_robot_arm_exact_experiment`
- 结果摘要：`write_paper_robot_arm_exact_summary`

## Formula Mapping

| 论文位置 | 论文符号/公式 | 代码实现 | 代码位置 | 实现说明 | 是否与论文一致 |
| --- | --- | --- | --- | --- | --- |
| Eq. (8) | 模糊增广跟踪系统 `z=[e, x_r]` | `_paper_augmented_matrices_exact` | `src/simulation/paper_robot_arm_exact.py` | 构造 `Ā_1/Ā_2/B̄`，将误差状态和参考模型拼成 4 维增广系统 | 是 |
| Eq. (9) | 总体模糊控制 `u(t)=Σ h_i u_i(t)` | `run_paper_robot_arm_exact_experiment` | 同上，主循环中 `u_now = memberships @ u_rules` | 用规则隶属度加权两条规则控制 | 是 |
| Eq. (11) | 折扣性能指标 | `cost_buffers` 与窗口积分 | 同上，主循环和 `summarize` 前的窗口积分段 | 每条规则使用 `z^T Q z + u_i^T R u_i` 组成折扣窗口代价 | 是，采用数值积分 |
| Eq. (25) | 规则控制律 `u_i(t)` | `_paper_exact_rule_control` | 同上 | 直接按 `-(Ê_i^2/(H_i Ê_i + δ)) R^{-1} B̄_i^T P̄_i z` 实现，不叠加 baseline | 是 |
| Eq. (26) | `δ(t)` 条件 | `_paper_exact_rule_control` | 同上 | 采用 `δ(t)=exp(-delta_decay*t)`，与配置 `delta_decay=0.03` 对应 | 是 |
| Eq. (27) | `Ê_i` 更新律 | `run_paper_robot_arm_exact_experiment` | 同上，主循环内 `ehat_dot` | 用当前隶属度、`δ(t)`、`η_i`、`λ_i` 更新自适应参数 | 是 |
| Eq. (30) | 自适应参数和反馈更新联动 | 主循环中 `u_rules` 与 `ehat` 联动更新 | 同上 | 控制律和参数更新在同一时间推进 | 是，按离散时间数值实现 |
| Eq. (31) | 故障容错反馈控制 | `run_paper_robot_arm_exact_experiment` | 同上 | 使用 `u_i` 加权得到总控制，再经过故障模型 | 是 |
| Eq. (34) | 积分 Bellman 方程 | `phi / xi / estimator.add_window` | 同上，窗口更新段 | 用 `quad_features(z_start) - exp(-γT) quad_features(z_end)` 和折扣积分代价构成线性方程 | 是，采用批次最小二乘数值求解 |
| Algorithm 2 | 在线 fault-tolerant IRL 流程 | `run_paper_robot_arm_exact_experiment` | 同上 | 包含参考轨迹、规则控制、自适应更新、积分窗口收集和 `P̄_i` 更新 | 是 |

## Symbols and Code Ownership

| 符号 | 代码变量 | 说明 |
| --- | --- | --- |
| `h_i(θ(t))` | `memberships[i]` | 规则隶属度 |
| `z(t)` | `z_now` | 当前增广状态 `[e, x_r]` |
| `u_i(t)` | `u_rules[i]` | 第 `i` 条规则控制输入 |
| `u(t)` | `u_now` | 模糊加权后的总控制 |
| `u_F(t)` | `u_fault_now` | 经过效能损失和偏置故障后的执行器输入 |
| `P̄_i` | `estimators[i].current` | 当前规则值函数矩阵 |
| `Ê_i` | `ehat[i]` | 自适应参数 |
| `H_i` | `H_i` | `|B̄_i^T P̄_i z|` |
| `δ(t)` | `delta_t` | 正衰减函数 |
| `γ` | `cfg['gamma']` | 折扣因子 |

## Notes

- strict path 中的 `P̄_1/P̄_2` 初值来自 `PAPER_EXACT['p_init_rule1/2']`，仅作为数值初始化。
- strict path 的结果摘要会读取论文矩阵做“结果报告”，但不会在在线估计时把它们作为 target 或 anchor。
- strict path 中保留了对称化和最小特征值投影，这属于数值保护，不属于算法结构性辅助项。
