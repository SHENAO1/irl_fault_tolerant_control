# Session State

`docs/session_state.md` 是当前任务的唯一实时 baton。跨会话切换前先更新这里；没有最新状态视为未完成交接。

---

## Current Goal

两个实验的算法同步已完成。下一步：自洽 IRL 实现或 LMI 基线对比。

---

## 已完成（截至 2026-04-11 14:25）

### 机械臂实验（`--exp1`）— 算法已更新

- 替换旧 RLS+锚点 (`_MatrixEstimator`) → 真正 off-policy IRL (`_BatchIrlEstimator`)
- 修复关键 Bug：无折扣 ARE → 折扣 ARE（`Abar - gamma/2 * I`）
- 控制律：折扣 ARE LQR base + 论文 Eq.25 自适应补偿
- IRL 评估策略：`u_eval = gains_base[i] @ z`（折扣 ARE 增益）
- 探测噪声：多频正弦，off-policy
- 最优结果（run `20260411_1337_paper`）：故障后 last-20% 误差 0.0900，故障窗口峰值 0.664
- P_bar 正定但偏大（10-50x），根因：固定策略评估 vs 论文自洽迭代

### F-16 实验（`--exp2`）— 算法已同步 ✅

- 已同步 `_BatchIrlEstimator` + 折扣 ARE（与机械臂完全一致的算法框架）
- 隶属函数已修正为论文 Eq.51 sigmoid 公式（在 `f16_params.py` 的 `paper_membership()`）
- 故障模型已修正为 `cos(t/10)*(tanh(t-40)-1)`
- 最新结果（run `20260411_1425_f16`）：
  - 故障后 last-20% 误差 0.0617，故障后均值 0.0923
  - P̄₁、P̄₂ 均正定
  - P̄ 估计值与论文目标差距大（已知理论限制）
  - Fig.4 跟踪轨迹形态与论文一致

### 文档状态

- `docs/progress.md` 已更新（2026-04-11 14:25）
- `docs/experiment_log_20260411.md` 已完成机械臂实验记录

---

## 当前文件状态

| 文件 | 状态 |
| --- | --- |
| `src/simulation/paper_robot_arm.py` | 已更新（_BatchIrlEstimator，折扣 ARE，新控制律）|
| `src/config/robot_arm_params.py` | 已更新（删除旧 RLS 参数，新增 IRL 参数）|
| `src/simulation/paper_f16.py` | 已更新 ✅（_BatchIrlEstimator，折扣 ARE，新控制律）|
| `src/config/f16_params.py` | 已更新 ✅（Eq.51 sigmoid 隶属函数，IRL 参数，修正故障模型）|

---

## 未完成事项总表

### 优先级 1（中 — 影响复现完整度）

1. **自洽 IRL 实现**（方向 B）：u_eval 改为当前自适应控制，使 P_bar 收敛到论文目标值
2. **整体性能指标 J(z(t)) 计算与绘图**：论文 Eq.11

### 优先级 2（低 — 补充性内容）

3. **LMI 基线实现**：Example 2 Fig.6 对比实验（论文未给出 LMI 方程细节）
4. **Example 2 Q 维度问题确认**：论文 Q=2x2 vs 实际 3 维误差
5. **Critic NN 结构探索**：当前 FBF+LS 是否足够

---

## Exact Next Step

选择下一个任务方向：
1. 自洽 IRL 实现（使 P̄ 收敛到论文目标值）
2. LMI 基线对比实验
3. 性能指标 J(z(t)) 计算

---

## Do Not Repeat

- 不要再用 undiscounted ARE：必须是 `solve_continuous_are(Abar - gamma/2 * I, Bbar, Q, R)`
- 不要删 LQR base：纯自适应方案（1334 run）在故障后误差 6.3，失败
- 不要假设 P_bar 偏大是调参可解决的 bug；根因见 experiment_log_20260411.md 第 6 节
- 不要依赖历史聊天记录恢复上下文；接手时先读本文件
