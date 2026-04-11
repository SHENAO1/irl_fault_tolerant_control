"""
单连杆机械臂仿真参数
对应论文 Zhang et al. 2019 IEEE TFS 仿真1
"""
import numpy as np

# ─── 物理参数 ───────────────────────────────────────────────
PHYSICAL = {
    'm': 1.0,        # 质量 (kg)
    'l': 1.0,        # 连杆长度 (m)
    'g': 9.8,        # 重力加速度 (m/s²)
    'B_damp': 2.0,   # 阻尼系数 (N·m·s/rad)
}

# ─── T-S 模糊模型参数 ──────────────────────────────────────
# sin(θ)/θ 的扇形非线性区间：[a2, a1]
TS_FUZZY = {
    'n_rules': 2,
    'a1': 1.0,              # lim_{θ→0} sin(θ)/θ = 1
    'a2': 2.0 / np.pi,      # sin(π/2)/(π/2) = 2/π ≈ 0.637
}

# ─── 增广状态维度 ─────────────────────────────────────────
N_STATES = 2    # 原始状态维度 [θ, θ̇]
N_AUG = 4       # 增广状态维度 [e, ∫e dt]
N_INPUTS = 1    # 控制输入数

# ─── 代价函数权重 ─────────────────────────────────────────
Q_AUG = np.diag([10.0, 10.0, 1.0, 1.0])   # 增广误差权重矩阵
R = np.array([[0.1]])                        # 控制权重矩阵

# ─── 模糊基函数 (FBF) 参数 ──────────────────────────────────
# 注：IRL 数据收集在 20s 单段轨迹上进行，误差积分状态会累积。
# 需根据实际轨迹范围设置 FBF 覆盖区间，否则 Theta 矩阵秩不足。
FBF = {
    'n_basis': 15,
    # 各维度误差范围：[e_θ, e_θ̇, ∫e_θ, ∫e_θ̇]
    # LQR 控制下误差较小，积分误差约为 ∫e·dt < 2s 范围
    'e_min': np.array([-1.5, -3.0, -3.0, -6.0]),
    'e_max': np.array([ 1.5,  3.0,  3.0,  6.0]),
    'sigma_scale': 1.8,   # σ = sigma_scale × 相邻中心间距（适当增大重叠）
}

# ─── Off-policy IRL 参数 ────────────────────────────────────
IRL = {
    'T_window': 0.1,         # 积分窗口长度 (s)
    'n_windows': 200,        # 每次迭代收集的数据窗口数
    'max_iter': 50,          # 最大策略迭代次数
    'convergence_tol': 1e-4, # 收敛阈值 ||Wc_new - Wc_old||
    'exploration_amp': 0.5,  # 探测噪声幅值
    'regularization': 1e-6,  # 最小二乘正则化系数
}

# ─── 仿真参数 ────────────────────────────────────────────────
SIM = {
    'dt': 0.001,             # 积分步长 (s)
    't_end': 20.0,           # 仿真总时长 (s)
    'x0': np.array([0.5, 0.0]),   # 初始状态 [θ₀, θ̇₀]
    'integral_e0': np.array([0.0, 0.0]),  # 积分误差初始值
}

# ─── 执行器故障参数 ───────────────────────────────────────────
FAULT = {
    't_fault': 5.0,          # 故障发生时刻 (s)
    'lambda_fault': 0.5,     # 效能损失系数（LOE）
    'bias': 0.2,             # 常值偏置 (N·m)
    'disturbance_std': 0.01, # 有界扰动标准差
}

# ─── 参考轨迹 ─────────────────────────────────────────────────
def x_d(t):
    """参考状态轨迹：正弦信号"""
    return np.array([np.sin(t), np.cos(t)])

def xd_dot(t):
    """参考轨迹导数"""
    return np.array([np.cos(t), -np.sin(t)])

# ─── PID 基线参数 ─────────────────────────────────────────────
PID = {
    'Kp': 20.0,
    'Ki': 5.0,
    'Kd': 4.0,
}


# ─── 论文 Example 1 机械臂复现参数 ──────────────────────────
PAPER = {
    'M': 1.0,                    # 论文中的载荷质量 M
    'J': 2.0,                    # 转动惯量 J
    'g': 9.81,
    'L': 0.5,
    'D': 2.0,
    'upsilon': 1e-2 / np.pi,
    'Q': np.diag([20.0, 20.0]),
    'Q_aug': np.diag([20.0, 20.0, 0.0, 0.0]),
    'R': np.array([[5.0]]),
    'gamma': 0.6,
    'lambda_adapt': np.array([5.0, 5.0]),
    'eta': np.array([0.1, 0.1]),
    'delta_decay': 0.03,
    'dt': 0.01,
    't_end': 100.0,
    'window': 0.05,
    'estimation_horizon': 100.0,  # 保留供向后兼容，新 IRL 不使用
    't_fault': 70.0,
    'fault_alpha': 0.8,
    'sim_seed': 7,
    'e0': np.array([3.0, 2.0]),
    'initial_ehat': np.array([10.0, 10.0]),  # 足够大使初始 L_i≈1，保证系统稳定
    'exploration_amp': 0.3,           # 探测噪声幅值（保证 PE 条件）
    'min_windows_before_solve': 20,  # 触发第一次 LS 求解的最少窗口数
    'init_windows_size': 100,        # 初始缓冲区大小（永久保留，保证 Θ 满秩）
    'recent_windows_size': 100,      # 滑动缓冲区大小（适应故障后变化）
    'irl_soft_update': 0.1,          # P̄ 软更新系数
    'regularization': 1e-4,          # LS 正则化系数
    'paper_p1': np.array([
        [1.2679, 0.6739, 0.4782, 0.7748],
        [0.6739, 1.4973, 0.3785, 0.7009],
        [0.4782, 0.3785, 1.0221, 0.8801],
        [0.7748, 0.7009, 0.8801, 1.9387],
    ]),
    'paper_p2': np.array([
        [1.1637, 0.7877, 1.0533, 0.4806],
        [0.7877, 1.0511, 0.5300, 0.5800],
        [1.0533, 0.5300, 1.2400, 0.6593],
        [0.4806, 0.5800, 0.6593, 1.0312],
    ]),
}


PAPER_EXACT = {
    'M': 1.0,
    'J': 2.0,
    'g': 9.81,
    'L': 0.5,
    'D': 2.0,
    'upsilon': 1e-2 / np.pi,
    'Q': np.diag([20.0, 20.0]),
    'Q_aug': np.diag([20.0, 20.0, 0.0, 0.0]),
    'R': np.array([[5.0]]),
    'gamma': 0.6,
    'lambda_adapt': np.array([5.0, 5.0]),
    'eta': np.array([0.1, 0.1]),
    'delta_decay': 0.03,
    'dt': 0.01,
    't_end': 100.0,
    'window': 0.05,
    't_fault': 70.0,
    'fault_alpha': 0.8,
    'sim_seed': 7,
    'e0': np.array([3.0, 2.0]),
    'initial_ehat': np.array([10.0, 10.0]),
    'regularization': 1e-5,
    'min_windows_before_solve': 24,
    'recent_windows_size': 240,
    'irl_soft_update': 0.08,
    'p_init_rule1': np.diag([1.6, 1.6, 0.9, 0.9]),
    'p_init_rule2': np.diag([1.4, 1.4, 0.9, 0.9]),
    'spd_floor': 1e-5,
    'max_feature_norm': 1e4,
    'max_cost_integral': 1e5,
    'max_matrix_entry': 200.0,
}


def paper_x_r(t: float) -> np.ndarray:
    """论文 Example 1 参考轨迹。

    由参考模型 ODE ẋ_r = F·x_r，F=[[-0.1,1],[-1,-0.1]]，IC xr(0)=[1,-1] 解析求解：
      xr1(t) = e^{-0.1t}·(cos(t) - sin(t))
      xr2(t) = -e^{-0.1t}·(cos(t) + sin(t))
    满足 xr(0)=[1,-1]，与论文 z(0)=[3,2,1,-1] 一致。
    """
    decay = np.exp(-0.1 * t)
    return np.array([
        decay * (np.cos(t) - np.sin(t)),
        -decay * (np.cos(t) + np.sin(t)),
    ])


def paper_x_r_dot(t: float) -> np.ndarray:
    """论文 Example 1 参考轨迹导数（ẋ_r = F·x_r）。"""
    xr = paper_x_r(t)
    # F = [[-0.1, 1], [-1, -0.1]]
    return np.array([
        -0.1 * xr[0] + xr[1],
        -xr[0] - 0.1 * xr[1],
    ])


def paper_fault_beta(t: float) -> float:
    """论文 Example 1 时变偏置故障。"""
    if t < PAPER['t_fault']:
        return 0.0
    return 0.5 + 5.0 * np.cos(t / 10.0 - 1.0) * np.exp(70.0 - t)


PAPER['x0'] = PAPER['e0'] + paper_x_r(0.0)
PAPER_EXACT['x0'] = PAPER_EXACT['e0'] + paper_x_r(0.0)
