"""
仿真结果可视化
复现论文关键图表：
  - 状态跟踪性能
  - 跟踪误差范数
  - 控制输入
  - IRL 收敛曲线
  - 多方法对比
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 无图形界面时使用
import matplotlib.pyplot as plt
import os
from typing import Dict, Optional, List

from ..simulation.simulator import Trajectory
from ..irl.policy_iteration import PolicyIterationResult

# 全局字体设置（支持中文）
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150


SAVE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', '..', 'results', 'figures'
)


def _savefig(name: str):
    path = os.path.join(SAVE_DIR, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  图表已保存：{path}")


# ─────────────────────────────────────────────────────────────
# 单个图表
# ─────────────────────────────────────────────────────────────

def plot_tracking(traj: Trajectory, t_fault: float,
                  state_labels: List[str], title: str,
                  filename: str):
    """状态跟踪性能图：x(t) vs x_d(t)"""
    n = traj.x.shape[1]
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(traj.t, traj.x[:, i], 'b-', linewidth=1.5, label='实际状态')
        ax.plot(traj.t, traj.x_d[:, i], 'r--', linewidth=1.5, label='参考轨迹')
        ax.axvline(x=t_fault, color='orange', linestyle=':', linewidth=1.5,
                   label=f'故障时刻 t={t_fault}s')
        ax.set_ylabel(state_labels[i] if i < len(state_labels) else f'x[{i}]')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim([traj.t[0], traj.t[-1]])

    axes[-1].set_xlabel('时间 (s)')
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    _savefig(filename)


def plot_error_norm(trajs: Dict[str, Trajectory], t_fault: float,
                    title: str, filename: str):
    """跟踪误差范数 ||e(t)||₂ 对比图"""
    fig, ax = plt.subplots(figsize=(10, 4))

    colors = {'IRL-FTC': 'blue', 'LQR': 'red', 'PID': 'green'}
    styles = {'IRL-FTC': '-',    'LQR': '--',  'PID': '-.'}

    for name, traj in trajs.items():
        e_norm = np.linalg.norm(traj.e, axis=1)
        ax.plot(traj.t, e_norm,
                color=colors.get(name, 'black'),
                linestyle=styles.get(name, '-'),
                linewidth=1.5, label=name)

    ax.axvline(x=t_fault, color='orange', linestyle=':', linewidth=1.5,
               label=f'故障时刻 t={t_fault}s')
    ax.set_xlabel('时间 (s)')
    ax.set_ylabel('跟踪误差范数 ||e(t)||₂')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim([list(trajs.values())[0].t[0],
                 list(trajs.values())[0].t[-1]])
    plt.tight_layout()
    _savefig(filename)


def plot_control_input(traj: Trajectory, t_fault: float,
                       title: str, filename: str):
    """控制输入图"""
    m = traj.u_desired.shape[1]
    fig, ax = plt.subplots(figsize=(10, 3))

    ax.plot(traj.t, traj.u_desired[:, 0], 'b-', linewidth=1.5, label='期望控制 u')
    ax.axvline(x=t_fault, color='orange', linestyle=':', linewidth=1.5,
               label=f'故障时刻 t={t_fault}s')
    ax.set_xlabel('时间 (s)')
    ax.set_ylabel('控制输入 u')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(filename)


def plot_irl_convergence(result: PolicyIterationResult,
                         title: str, filename: str):
    """IRL 收敛曲线：||ΔWc|| vs 迭代次数"""
    iters = [r.iteration for r in result.history]
    deltas = [r.delta_Wc for r in result.history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(iters, deltas, 'b-o', markersize=4, linewidth=1.5)
    ax.axhline(y=1e-4, color='r', linestyle='--', label='收敛阈值 1e-4')
    ax.set_xlabel('迭代次数')
    ax.set_ylabel('||Wc_new - Wc_old||₂')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _savefig(filename)


def plot_comparison_all(
    trajs_irl: Trajectory,
    trajs_lqr: Trajectory,
    trajs_pid: Trajectory,
    t_fault: float,
    title_prefix: str,
    filename_prefix: str,
):
    """综合对比图：3种方法的跟踪误差"""
    trajs = {
        'IRL-FTC': trajs_irl,
        'LQR': trajs_lqr,
        'PID': trajs_pid,
    }
    plot_error_norm(
        trajs=trajs,
        t_fault=t_fault,
        title=f'{title_prefix} - 跟踪误差对比',
        filename=f'{filename_prefix}_error_comparison.png',
    )


# ─────────────────────────────────────────────────────────────
# 主入口：生成全套图表
# ─────────────────────────────────────────────────────────────

def generate_robot_arm_figures(
    traj_irl: Trajectory,
    traj_lqr: Trajectory,
    traj_pid: Trajectory,
    irl_result: PolicyIterationResult,
    t_fault: float = 5.0,
):
    """生成机械臂实验全套图表"""
    print("\n生成机械臂实验图表...")

    plot_tracking(
        traj_irl, t_fault,
        state_labels=['θ (rad)', 'θ̇ (rad/s)'],
        title='单连杆机械臂 - IRL-FTC 跟踪性能',
        filename='robot_arm_tracking_irl.png',
    )
    plot_tracking(
        traj_lqr, t_fault,
        state_labels=['θ (rad)', 'θ̇ (rad/s)'],
        title='单连杆机械臂 - LQR 跟踪性能（故障后退化）',
        filename='robot_arm_tracking_lqr.png',
    )
    plot_error_norm(
        {'IRL-FTC': traj_irl, 'LQR': traj_lqr, 'PID': traj_pid},
        t_fault=t_fault,
        title='单连杆机械臂 - 跟踪误差对比',
        filename='robot_arm_error_comparison.png',
    )
    plot_control_input(
        traj_irl, t_fault,
        title='单连杆机械臂 - IRL-FTC 控制输入',
        filename='robot_arm_control_input.png',
    )
    plot_irl_convergence(
        irl_result,
        title='单连杆机械臂 - IRL 收敛曲线',
        filename='robot_arm_irl_convergence.png',
    )


def generate_f16_figures(
    traj_irl: Trajectory,
    traj_lqr: Trajectory,
    traj_pid: Trajectory,
    irl_result: PolicyIterationResult,
    t_fault: float = 3.0,
):
    """生成 F-16 实验全套图表"""
    print("\n生成 F-16 实验图表...")

    plot_tracking(
        traj_irl, t_fault,
        state_labels=['α (rad)', 'q (rad/s)'],
        title='F-16 战斗机 - IRL-FTC 跟踪性能',
        filename='f16_tracking_irl.png',
    )
    plot_error_norm(
        {'IRL-FTC': traj_irl, 'LQR': traj_lqr, 'PID': traj_pid},
        t_fault=t_fault,
        title='F-16 战斗机 - 跟踪误差对比',
        filename='f16_error_comparison.png',
    )
    plot_irl_convergence(
        irl_result,
        title='F-16 战斗机 - IRL 收敛曲线',
        filename='f16_irl_convergence.png',
    )
