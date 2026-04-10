# 复现计划：Adaptive Fuzzy FTC via IRL (Zhang et al. 2019, IEEE TFS)
**创建时间：2026-04-10**

## 论文信息
**标题：** Adaptive Fuzzy Fault-Tolerant Tracking Control for Partially Unknown Systems With Actuator Faults via Integral Reinforcement Learning Method  
**作者：** Huaguang Zhang, Kun Zhang, Yuliang Cai, Jian Han  
**期刊：** IEEE Transactions on Fuzzy Systems, vol. 27, no. 10, pp. 1986–1998, 2019  
**DOI：** 10.1109/TFUZZ.2019.2891237

## 目标
- 验证论文主要仿真结果（机械臂 + F-16 图表）
- 理解算法原理（代码注释详细）
- 与 LQR/PID 基线对比

## 实现语言
Python 3.x，依赖：numpy, scipy, matplotlib

---

## 项目目录结构

```
irl_fault_tolerant_control/
├── plans/                          # 计划文档（带时间戳）
│   └── 2026-04-10_AFFTTC_IRL.md
├── src/
│   ├── config/
│   │   ├── robot_arm_params.py
│   │   └── f16_params.py
│   ├── systems/
│   │   ├── ts_fuzzy_system.py
│   │   ├── robot_arm.py
│   │   └── f16_aircraft.py
│   ├── faults/
│   │   └── actuator_fault.py
│   ├── irl/
│   │   ├── fuzzy_basis.py
│   │   ├── off_policy_irl.py
│   │   └── policy_iteration.py
│   ├── baselines/
│   │   ├── lqr_controller.py
│   │   └── pid_controller.py
│   ├── simulation/
│   │   ├── simulator.py
│   │   └── run_experiments.py
│   ├── visualization/
│   │   └── plot_results.py
│   └── tests/
│       ├── test_ts_fuzzy.py
│       ├── test_fbf_gradient.py
│       └── test_irl_linear.py
├── data/                           # 仿真轨迹数据 (.npz)
├── results/
│   └── figures/                    # 生成图表 (.png)
├── main.py
└── requirements.txt
```

---

## 核心算法

### 1. T-S 模糊系统（2 规则）

机械臂（x = [θ, θ̇]，u = 力矩）：
```
ẋ = [h₁A₁ + h₂A₂]x + Bu
A₁ = [[0,1],[-9.8,  -2]],  a₁=1.0
A₂ = [[0,1],[-9.8·2/π,-2]], a₂=2/π≈0.637
B = [[0],[1]]
h₁=(sin(θ)/θ - a₂)/(a₁-a₂), h₂=1-h₁
```

### 2. 执行器故障
```
u_actual = Λ(t)·u + d(t) + ξ
```
- LOE: Λ=diag(λ), 0<λ≤1；Bias: d≠0

### 3. 增广误差系统
```
ē=[e; ∫e dt]，Ā=[[A,0],[I,0]]，B̄=[[B],[0]]
```

### 4. Off-policy IRL 回归
每个时间窗口 [tₖ, tₖ+T]：
```
Θ[k,:] = φ(ē_k)ᵀ - φ(ē_{k+1})ᵀ - ∫(∂φ/∂ē)·B̄·u dt
Ξ[k]   = ∫[ēᵀQ̄ē + uᵀRu] dt
Wc = lstsq(Θ, Ξ)
u* = -½R⁻¹B̄ᵀ(∂φ/∂ē)ᵀWc
```

### 5. 模糊基函数（归一化高斯）
```
φᵢ(ē) = ∏ⱼ exp(-(ēⱼ-cᵢⱼ)²/2σ²) / 归一化
梯度用商规则解析计算
```

---

## 关键参数

| 参数 | 机械臂 | F-16 |
|------|--------|------|
| 状态 | [θ,θ̇] | [α,q] |
| 增广维度 | 4 | 4 |
| Q | diag(10,10,1,1) | diag(100,10,10,1) |
| R | 0.1 | 0.01 |
| 基函数数 L | 20 | 20 |
| 窗口 T | 0.1 s | 0.1 s |
| 数据窗口 N | 200 | 200 |
| 最大迭代 | 50 | 50 |
| 故障时刻 | 5 s | 3 s |
| λ_fault | 0.5 | 0.6 |
| 仿真时长 | 20 s | 15 s |
| 参考轨迹 | [sin t, cos t] | 阶跃0.1 rad/s |

---

## 验证检查清单

- [ ] T-S 隶属度函数之和 = 1
- [ ] FBF 归一化之和 = 1
- [ ] FBF 梯度与数值差分误差 < 1e-6
- [ ] 线性系统上 IRL ≈ LQR（误差 < 5%）
- [ ] Θ 矩阵满秩
- [ ] 故障后 IRL-FTC 跟踪误差恢复，LQR 退化
- [ ] IRL 收敛 < 20 次迭代
