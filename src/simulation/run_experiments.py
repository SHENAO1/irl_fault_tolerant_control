"""
实验执行器
封装单连杆机械臂和 F-16 的完整实验流程
"""
import numpy as np
import sys
import os

# 确保 src 可被导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from ..config import robot_arm_params as ra
from ..config import f16_params as f16
from ..systems.robot_arm import SingleLinkRobotArm
from ..systems.f16_aircraft import F16Aircraft
from ..faults.actuator_fault import ActuatorFaultInjector, FaultConfig
from ..irl.fuzzy_basis import FuzzyBasisFunction
from ..irl.off_policy_irl import OffPolicyIRL
from ..irl.policy_iteration import PolicyIterationIRL
from ..baselines.lqr_controller import LQRController
from ..baselines.pid_controller import PIDController
from .simulator import Simulator, Trajectory
from ..irl.policy_iteration import PolicyIterationResult
from .paper_robot_arm import run_paper_robot_arm_experiment
from .paper_robot_arm_exact import run_paper_robot_arm_exact_experiment


def run_robot_arm_experiment(verbose: bool = True):
    """
    论文 Example 1：机械臂严格复现路径

    Returns
    -------
    dict with keys:
        't', 'e', 'x', 'xr', 'u', 'p1_history', 'p2_history',
        'p1_final', 'p2_final', 'seed', 'paper_result'
    """
    paper_result = run_paper_robot_arm_experiment(verbose=verbose)
    return {
        't': paper_result.t,
        'e': paper_result.e,
        'x': paper_result.x,
        'xr': paper_result.xr,
        'u': paper_result.u,
        'p1_history': paper_result.p1_history,
        'p2_history': paper_result.p2_history,
        'p1_final': paper_result.p1_final,
        'p2_final': paper_result.p2_final,
        'seed': paper_result.seed,
        'paper_result': paper_result,
    }


def run_robot_arm_experiment_exact(verbose: bool = True):
    """
    实验1：机械臂 strict paper path

    Returns
    -------
    dict with keys:
        't', 'e', 'x', 'xr', 'u', 'p1_history', 'p2_history',
        'p1_final', 'p2_final', 'seed', 'exact_result'
    """
    exact_result = run_paper_robot_arm_exact_experiment(verbose=verbose)
    return {
        't': exact_result.t,
        'e': exact_result.e,
        'x': exact_result.x,
        'xr': exact_result.xr,
        'u': exact_result.u,
        'p1_history': exact_result.p1_history,
        'p2_history': exact_result.p2_history,
        'p1_final': exact_result.p1_final,
        'p2_final': exact_result.p2_final,
        'seed': exact_result.seed,
        'exact_result': exact_result,
    }


def run_robot_arm_experiment_legacy(verbose: bool = True):
    """
    实验1：单连杆机械臂容错跟踪控制

    Returns
    -------
    dict with keys: 'irl', 'lqr', 'pid', 'irl_result'
    """
    print("=" * 60)
    print("实验1：单连杆机械臂 IRL 容错跟踪控制")
    print("=" * 60)

    # ─── 1. 构建系统 ─────────────────────────────────────────
    robot = SingleLinkRobotArm(**ra.PHYSICAL)
    ts_model = robot.ts_fuzzy_model()

    # ─── 2. 故障配置 ─────────────────────────────────────────
    fault_cfg = FaultConfig(**ra.FAULT, n_inputs=ra.N_INPUTS)
    fault = ActuatorFaultInjector(fault_cfg)
    no_fault = ActuatorFaultInjector.no_fault(ra.N_INPUTS)

    # ─── 3. 构建模糊基函数网络 ───────────────────────────────
    fbf = FuzzyBasisFunction.create_uniform(
        n_basis=ra.FBF['n_basis'],
        e_min=ra.FBF['e_min'],
        e_max=ra.FBF['e_max'],
        sigma_scale=ra.FBF['sigma_scale'],
    )

    # ─── 4. 构建初始 LQR（名义系统，无故障）────────────────
    x_eq = np.zeros(ra.N_STATES)
    lqr = LQRController.from_ts_system(ts_model, ra.Q_AUG, ra.R, x_eq)
    if verbose:
        print(f"  LQR 增益矩阵 K = {lqr.gain}")

    # ─── 5. 构建仿真器 ────────────────────────────────────────
    def dynamics_fn(t, x, u):
        return robot.nonlinear_dynamics(t, x, u)

    sim_irl = Simulator(
        dynamics_fn=dynamics_fn,
        fault=fault,
        x_d_fn=ra.x_d,
        xd_dot_fn=ra.xd_dot,
        dt=ra.SIM['dt'],
        n_states=ra.N_STATES,
        n_inputs=ra.N_INPUTS,
    )

    # ─── 6. 构建 IRL 算法 ────────────────────────────────────
    def B_aug_fn(x):
        return ts_model.B_aug(x)

    irl_algo = OffPolicyIRL(
        fbf=fbf,
        Q_aug=ra.Q_AUG,
        R=ra.R,
        B_aug_fn=B_aug_fn,
        dt=ra.SIM['dt'],
        T_window=ra.IRL['T_window'],
        regularize=ra.IRL['regularization'],
    )

    # ─── 7. 策略迭代（IRL 训练阶段，使用无故障仿真器）───────
    # 注：训练在无故障条件下进行，学习最优跟踪策略
    # 然后在有故障条件下评估自适应效果
    sim_train = Simulator(
        dynamics_fn=dynamics_fn,
        fault=no_fault,    # 训练用无故障仿真器
        x_d_fn=ra.x_d,
        xd_dot_fn=ra.xd_dot,
        dt=ra.SIM['dt'],
        n_states=ra.N_STATES,
        n_inputs=ra.N_INPUTS,
    )

    pi = PolicyIterationIRL(
        irl_algo=irl_algo,
        simulator=sim_train,
        x0=ra.SIM['x0'],
        integral_e0=ra.SIM['integral_e0'],
        max_iter=ra.IRL['max_iter'],
        tol=ra.IRL['convergence_tol'],
        n_windows=ra.IRL['n_windows'],
        exploration_amp=ra.IRL['exploration_amp'],
    )

    if verbose:
        print("\n开始 IRL 策略迭代...")
    irl_result = pi.run(initial_policy=lqr.control, verbose=verbose)

    # 学习到的 IRL 控制策略
    learned_policy = irl_algo.make_policy(irl_result.Wc)

    # ─── 8. 有故障仿真评估 ────────────────────────────────────
    if verbose:
        print("\n在有故障条件下评估 IRL-FTC 性能...")

    traj_irl = sim_irl.run_dense(
        t_start=0.0,
        t_end=ra.SIM['t_end'],
        policy=learned_policy,
        x0=ra.SIM['x0'],
        integral_e0=ra.SIM['integral_e0'],
    )
    # 更新控制量记录（run_dense 已记录）

    # ─── 9. LQR 基线（有故障）────────────────────────────────
    traj_lqr = sim_irl.run_dense(
        t_start=0.0,
        t_end=ra.SIM['t_end'],
        policy=lqr.control,
        x0=ra.SIM['x0'],
        integral_e0=ra.SIM['integral_e0'],
    )

    # ─── 10. PID 基线（有故障）──────────────────────────────
    pid = PIDController(**ra.PID, n_states=ra.N_STATES)
    pid.reset()
    traj_pid = sim_irl.run_dense(
        t_start=0.0,
        t_end=ra.SIM['t_end'],
        policy=pid.control,
        x0=ra.SIM['x0'],
        integral_e0=ra.SIM['integral_e0'],
    )

    if verbose:
        _print_performance_summary('机械臂', traj_irl, traj_lqr, traj_pid,
                                   t_fault=ra.FAULT['t_fault'])

    return {
        'irl': traj_irl,
        'lqr': traj_lqr,
        'pid': traj_pid,
        'irl_result': irl_result,
    }


def run_f16_experiment(verbose: bool = True):
    """
    实验2：F-16 战斗机俯仰角速率容错跟踪控制

    Returns
    -------
    dict with keys: 'irl', 'lqr', 'pid', 'irl_result'
    """
    print("=" * 60)
    print("实验2：F-16 战斗机 IRL 容错跟踪控制")
    print("=" * 60)

    # ─── 1. 构建系统 ─────────────────────────────────────────
    aircraft = F16Aircraft()
    ts_model = aircraft.ts_fuzzy_model()

    # ─── 2. 故障配置 ─────────────────────────────────────────
    fault_cfg = FaultConfig(**f16.FAULT, n_inputs=f16.N_INPUTS)
    fault = ActuatorFaultInjector(fault_cfg)
    no_fault = ActuatorFaultInjector.no_fault(f16.N_INPUTS)

    # ─── 3. 构建模糊基函数网络 ───────────────────────────────
    fbf = FuzzyBasisFunction.create_uniform(
        n_basis=f16.FBF['n_basis'],
        e_min=f16.FBF['e_min'],
        e_max=f16.FBF['e_max'],
        sigma_scale=f16.FBF['sigma_scale'],
    )

    # ─── 4. LQR 初始策略 ─────────────────────────────────────
    x_eq = np.zeros(f16.N_STATES)
    lqr = LQRController.from_ts_system(ts_model, f16.Q_AUG, f16.R, x_eq)

    # ─── 5. 仿真器 ───────────────────────────────────────────
    def dynamics_fn(t, x, u):
        return aircraft.nonlinear_dynamics(t, x, u)

    sim_irl = Simulator(
        dynamics_fn=dynamics_fn,
        fault=fault,
        x_d_fn=f16.x_d,
        xd_dot_fn=f16.xd_dot,
        dt=f16.SIM['dt'],
        n_states=f16.N_STATES,
        n_inputs=f16.N_INPUTS,
    )

    sim_train = Simulator(
        dynamics_fn=dynamics_fn,
        fault=no_fault,
        x_d_fn=f16.x_d,
        xd_dot_fn=f16.xd_dot,
        dt=f16.SIM['dt'],
        n_states=f16.N_STATES,
        n_inputs=f16.N_INPUTS,
    )

    # ─── 6. IRL 算法 ─────────────────────────────────────────
    def B_aug_fn(x):
        return ts_model.B_aug(x)

    irl_algo = OffPolicyIRL(
        fbf=fbf,
        Q_aug=f16.Q_AUG,
        R=f16.R,
        B_aug_fn=B_aug_fn,
        dt=f16.SIM['dt'],
        T_window=f16.IRL['T_window'],
        regularize=f16.IRL['regularization'],
    )

    pi = PolicyIterationIRL(
        irl_algo=irl_algo,
        simulator=sim_train,
        x0=f16.SIM['x0'],
        integral_e0=f16.SIM['integral_e0'],
        max_iter=f16.IRL['max_iter'],
        tol=f16.IRL['convergence_tol'],
        n_windows=f16.IRL['n_windows'],
        exploration_amp=f16.IRL['exploration_amp'],
    )

    if verbose:
        print("\n开始 IRL 策略迭代...")
    irl_result = pi.run(initial_policy=lqr.control, verbose=verbose)

    learned_policy = irl_algo.make_policy(irl_result.Wc)

    # ─── 7. 评估 ─────────────────────────────────────────────
    traj_irl = sim_irl.run_dense(0.0, f16.SIM['t_end'], learned_policy,
                                  f16.SIM['x0'], f16.SIM['integral_e0'])
    traj_lqr = sim_irl.run_dense(0.0, f16.SIM['t_end'], lqr.control,
                                  f16.SIM['x0'], f16.SIM['integral_e0'])

    pid = PIDController(**f16.PID, n_states=f16.N_STATES)
    pid.reset()
    traj_pid = sim_irl.run_dense(0.0, f16.SIM['t_end'], pid.control,
                                  f16.SIM['x0'], f16.SIM['integral_e0'])

    if verbose:
        _print_performance_summary('F-16', traj_irl, traj_lqr, traj_pid,
                                   t_fault=f16.FAULT['t_fault'])

    return {
        'irl': traj_irl,
        'lqr': traj_lqr,
        'pid': traj_pid,
        'irl_result': irl_result,
    }


# ─────────────────────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────────────────────

def _print_performance_summary(name, traj_irl, traj_lqr, traj_pid, t_fault):
    """打印性能汇总"""
    print(f"\n--- {name} 性能汇总 ---")
    for label, traj in [('IRL-FTC', traj_irl), ('LQR', traj_lqr), ('PID', traj_pid)]:
        e_norm = np.linalg.norm(traj.e, axis=1)
        # 故障后误差
        mask_after = traj.t >= t_fault
        if mask_after.any():
            e_post = e_norm[mask_after]
            e_ss = np.mean(e_post[-len(e_post)//5:])  # 后 20% 时间的均值
        else:
            e_ss = float('nan')
        e_max = e_norm.max()
        print(f"  {label:10s}: max||e||={e_max:.4f}, "
              f"稳态||e||（故障后）={e_ss:.4f}")
