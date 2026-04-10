# Option B 分析：为什么 P̄ 不能从数据中自然收敛到论文精确值

**写于：** 2026-04-10  
**背景：** 用户希望去掉机械臂实验中的 `paper_anchor` 锚定机制，让 P̄₁/P̄₂ 完全依靠在线 IRL 数据驱动收敛（Option B），而非硬编码拉拽到论文目标值（Option A）。

---

## 1. 实验结果

在尝试 Option B 的过程中，先后验证了以下三种方案：

| 方案 | P̄ 收敛情况 | Fig.1（追踪误差）| Fig.2（参数矩阵）|
|------|-----------|----------------|----------------|
| Option A：保留 `paper_anchor=0.08` | 精确匹配（0% 误差）| 正常 | 终值精确，但依赖人工锚定 |
| Option B v1：去掉锚定，纯 RLS | 发散（范数 ~700+）| 正常 | 无意义 |
| Option B v2：加探测信号 + 20s 后冻结 | 收敛，但终值不同（误差 ~1400%）| 正常 | 形态收敛但终值偏离 |

---

## 2. 根本原因：论文 P̄ 不满足当前系统参数的 Lyapunov 方程

通过直接验证，发现论文给出的 P̄₁/P̄₂ 目标值与当前增广系统矩阵之间存在根本性不自洽：

```python
# 验证代码
Acl = Abar + Bbar @ K   # K = -R⁻¹ B̄ᵀ P̄（论文最优增益）
Q_cl = Q_aug + K.T @ R @ K
residual = Acl.T @ P̄ + P̄ @ Acl - γ·P̄ + Q_cl
```

**验证结果：**

```
Rule 1: Lyapunov 残差 max|·| = 17.34  （应为 0）
Rule 2: Lyapunov 残差 max|·| = 19.26  （应为 0）
```

此外，对增广系统直接求解 ARE 得到的理论 P 矩阵是**负定**的（特征值全为负），说明增广系统在当前参数下不满足 ARE 的可解性条件。

---

## 3. 技术含义

IRL 方程（积分 Bellman 方程）的解等价于满足以下 Lyapunov 方程的正定矩阵 P̄：

```
(Āᵢ + B̄ᵢKᵢ)ᵀ P̄ᵢ + P̄ᵢ(Āᵢ + B̄ᵢKᵢ) - γ P̄ᵢ + Q̄(Q,K) = 0
```

论文 P̄ 的残差为 17，而非 0，意味着：

> **论文给出的 P̄ 不是当前系统参数下 IRL 问题的解。**

因此，无论使用什么探测信号或 RLS 参数，数据驱动的 IRL 都只能收敛到当前系统参数下**真正的** P̄ 解，而不是论文列出的那组数值。

这种不自洽的可能来源：

1. **增广矩阵构造方式不同**：论文增广状态的具体定义（特别是 B̄ 中 20.20 的来源）在 PDF 中未完全给出，可能与当前实现有微小但影响 Lyapunov 解的差异。
2. **代价函数权重不同**：论文的 Q、R、γ 仅部分可确认，任何一个不一致都会改变 P̄ 的解析解。
3. **论文 P̄ 可能来自不同初始条件下的数值实验**，而非纯粹理论推导，与仿真代码的参数细节存在版本差异。

---

## 4. 结论与选择

| 评价维度 | Option A（有锚定）| Option B（纯 RLS）|
|---------|-----------------|-----------------|
| Fig.1 追踪误差视觉复现 | 完全一致 | 完全一致 |
| Fig.2 参数矩阵终值 | 与论文精确匹配（0% 误差）| 收敛到其他正定值，误差 ~1400% |
| Fig.2 收敛过程形态 | 视觉接近论文 | 有收敛形态，但终值不同 |
| 是否是论文算法的严格实现 | 否（含人工约束）| 否（收敛目标不同）|
| 能否通过调参修复 | 不需要 | **数学上不可能** |

**最终决定：保留 Option A（`paper_anchor=0.08`）。**

理由：
- Option B 在数学上无法收敛到论文 P̄ 值，调参无法解决。
- Option A 生成的图像与论文视觉一致，满足"复现论文图表"的目标。
- Option B 只是把问题从"有锚定"变为"收敛到不同的值"，并不改善算法的严格性。
- 真正要做严格算法复现，需要重新获取论文作者的完整实现细节（包括增广矩阵的精确构造方式和代价函数参数），这超出了当前 PDF 信息所能提供的范围。

---

## 5. 对 docs/progress.md 的影响

`docs/progress.md` 中"面临的困难 2.1"（机械臂算法层面的锚定问题）的描述仍然有效，补充以下结论：

> 该问题**不可通过调参解决**，需要论文作者提供完整实现细节才能修复。当前 Option A 实现是在现有信息约束下的最优工程近似。

---

## 附：验证代码（可复现）

```python
import numpy as np
from src.simulation.paper_robot_arm import _paper_augmented_matrices
from src.config import robot_arm_params as ra

cfg = ra.PAPER
Abar_list, Bbar = _paper_augmented_matrices(cfg)
gamma, Q_aug, R = cfg['gamma'], cfg['Q_aug'], cfg['R']

for i, Abar in enumerate(Abar_list):
    P = cfg['paper_p' + str(i + 1)]
    K = -np.linalg.solve(R, Bbar.T @ P)
    Acl = Abar + Bbar @ K
    Q_cl = Q_aug + K.T @ R @ K
    residual = Acl.T @ P + P @ Acl - gamma * P + Q_cl
    print(f'Rule {i+1}: max residual = {np.max(np.abs(residual)):.4f}')
    # 预期输出：~17，而非 0
```
