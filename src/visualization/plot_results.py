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
from pathlib import Path
from matplotlib import font_manager
from typing import Dict, List, Optional
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401（3D 绘图注册）

from ..simulation.simulator import Trajectory
from ..irl.policy_iteration import PolicyIterationResult
from ..simulation.paper_robot_arm import PaperRobotArmResult
from ..simulation.paper_robot_arm_exact import PaperRobotArmExactResult
from ..simulation.paper_f16 import PaperF16Result
from ..simulation.paper_f16_lmi import F16ComparisonResult

# 全局字体设置（支持中文）
def _configure_font_family() -> None:
    candidates = [
        'Microsoft YaHei',
        'Noto Sans SC',
        'SimHei',
        'SimSun',
        'DejaVu Sans',
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    selected = [name for name in candidates if name in available]
    if 'DejaVu Sans' not in selected:
        selected.append('DejaVu Sans')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = selected


_configure_font_family()
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150


DEFAULT_SAVE_DIR = (
    Path(os.path.dirname(os.path.abspath(__file__)))
    / '..' / '..' / 'results' / 'figures'
).resolve()


def _savefig(name: str, output_dir: Optional[Path] = None) -> Path:
    save_dir = Path(output_dir) if output_dir is not None else DEFAULT_SAVE_DIR
    path = save_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  图表已保存：{path}")
    return path


# ─────────────────────────────────────────────────────────────
# 单个图表
# ─────────────────────────────────────────────────────────────

def plot_tracking(traj: Trajectory, t_fault: float,
                  state_labels: List[str], title: str,
                  filename: str,
                  output_dir: Optional[Path] = None) -> Path:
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
    return _savefig(filename, output_dir=output_dir)


def plot_error_norm(trajs: Dict[str, Trajectory], t_fault: float,
                    title: str, filename: str,
                    output_dir: Optional[Path] = None) -> Path:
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
    ax.set_ylabel('跟踪误差范数 ||e(t)||_2')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim([list(trajs.values())[0].t[0],
                 list(trajs.values())[0].t[-1]])
    plt.tight_layout()
    return _savefig(filename, output_dir=output_dir)


def plot_control_input(traj: Trajectory, t_fault: float,
                       title: str, filename: str,
                       output_dir: Optional[Path] = None) -> Path:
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
    return _savefig(filename, output_dir=output_dir)


def plot_irl_convergence(result: PolicyIterationResult,
                         title: str, filename: str,
                         output_dir: Optional[Path] = None) -> Path:
    """IRL 收敛曲线：||ΔWc|| vs 迭代次数"""
    iters = [r.iteration for r in result.history]
    deltas = [r.delta_Wc for r in result.history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(iters, deltas, 'b-o', markersize=4, linewidth=1.5)
    ax.axhline(y=1e-4, color='r', linestyle='--', label='收敛阈值 1e-4')
    ax.set_xlabel('迭代次数')
    ax.set_ylabel('||Wc_new - Wc_old||_2')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return _savefig(filename, output_dir=output_dir)


def plot_comparison_all(
    trajs_irl: Trajectory,
    trajs_lqr: Trajectory,
    trajs_pid: Trajectory,
    t_fault: float,
    title_prefix: str,
    filename_prefix: str,
    output_dir: Optional[Path] = None,
) -> Path:
    """综合对比图：3种方法的跟踪误差"""
    trajs = {
        'IRL-FTC': trajs_irl,
        'LQR': trajs_lqr,
        'PID': trajs_pid,
    }
    return plot_error_norm(
        trajs=trajs,
        t_fault=t_fault,
        title=f'{title_prefix} - 跟踪误差对比',
        filename=f'{filename_prefix}_error_comparison.png',
        output_dir=output_dir,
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
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """生成机械臂实验全套图表"""
    print("\n生成机械臂实验图表...")

    outputs = [
        plot_tracking(
        traj_irl, t_fault,
        state_labels=[r'$\theta$ (rad)', r'$\dot{\theta}$ (rad/s)'],
        title='单连杆机械臂 - IRL-FTC 跟踪性能',
        filename='robot_arm_tracking_irl.png',
        output_dir=output_dir,
    ),
        plot_tracking(
        traj_lqr, t_fault,
        state_labels=[r'$\theta$ (rad)', r'$\dot{\theta}$ (rad/s)'],
        title='单连杆机械臂 - LQR 跟踪性能（故障后退化）',
        filename='robot_arm_tracking_lqr.png',
        output_dir=output_dir,
    ),
        plot_error_norm(
        {'IRL-FTC': traj_irl, 'LQR': traj_lqr, 'PID': traj_pid},
        t_fault=t_fault,
        title='单连杆机械臂 - 跟踪误差对比',
        filename='robot_arm_error_comparison.png',
        output_dir=output_dir,
    ),
        plot_control_input(
        traj_irl, t_fault,
        title='单连杆机械臂 - IRL-FTC 控制输入',
        filename='robot_arm_control_input.png',
        output_dir=output_dir,
    ),
        plot_irl_convergence(
        irl_result,
        title='单连杆机械臂 - IRL 收敛曲线',
        filename='robot_arm_irl_convergence.png',
        output_dir=output_dir,
    ),
    ]
    return outputs


def generate_f16_figures(
    traj_irl: Trajectory,
    traj_lqr: Trajectory,
    traj_pid: Trajectory,
    irl_result: PolicyIterationResult,
    t_fault: float = 3.0,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """生成 F-16 实验全套图表"""
    print("\n生成 F-16 实验图表...")

    outputs = [
        plot_tracking(
        traj_irl, t_fault,
        state_labels=[r'$\alpha$ (rad)', 'q (rad/s)'],
        title='F-16 战斗机 - IRL-FTC 跟踪性能',
        filename='f16_tracking_irl.png',
        output_dir=output_dir,
    ),
        plot_error_norm(
        {'IRL-FTC': traj_irl, 'LQR': traj_lqr, 'PID': traj_pid},
        t_fault=t_fault,
        title='F-16 战斗机 - 跟踪误差对比',
        filename='f16_error_comparison.png',
        output_dir=output_dir,
    ),
        plot_irl_convergence(
        irl_result,
        title='F-16 战斗机 - IRL 收敛曲线',
        filename='f16_irl_convergence.png',
        output_dir=output_dir,
    ),
    ]
    return outputs


def _paper_series_from_matrix_history(history: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        r'$\bar{P}_{11}$': history[:, 0, 0],
        r'$2\bar{P}_{12}$': 2.0 * history[:, 0, 1],
        r'$2\bar{P}_{13}$': 2.0 * history[:, 0, 2],
        r'$2\bar{P}_{14}$': 2.0 * history[:, 0, 3],
        r'$\bar{P}_{22}$': history[:, 1, 1],
        r'$2\bar{P}_{23}$': 2.0 * history[:, 1, 2],
        r'$2\bar{P}_{24}$': 2.0 * history[:, 1, 3],
        r'$\bar{P}_{33}$': history[:, 2, 2],
        r'$2\bar{P}_{34}$': 2.0 * history[:, 2, 3],
        r'$\bar{P}_{44}$': history[:, 3, 3],
    }


def plot_robot_arm_paper_fig1(result: PaperRobotArmResult,
                              filename: str = 'robot_arm_paper_fig1_tracking_errors.png',
                              output_dir: Optional[Path] = None) -> Path:
    """论文机械臂 Fig.1：跟踪误差轨迹。"""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(result.t, result.e[:, 0], color='#2a7f2e', linewidth=1.5, label=r'$e_1$')
    ax.plot(result.t, result.e[:, 1], color='#d95f02', linestyle='--', linewidth=1.5, label=r'$e_2$')
    ax.set_title('Tracking error trajectories', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Tracking error', fontsize=12)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-2.5, 4.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', frameon=False, fontsize=10)

    # 故障标注箭头
    fault_idx = np.searchsorted(result.t, 70.0)
    fault_y = max(result.e[fault_idx, 0], result.e[fault_idx, 1])
    ax.annotate(r'$t = 70$', xy=(70.0, fault_y), xytext=(55.0, fault_y + 1.0),
                fontsize=10, arrowprops=dict(arrowstyle='->', color='k', lw=1.2))

    inset = inset_axes(ax, width='35%', height='25%', loc='lower right', borderpad=3.0)
    mask = (result.t >= 70.0) & (result.t <= 79.0)
    inset.plot(result.t[mask], result.e[mask, 0], color='#2a7f2e', linewidth=1.3)
    inset.plot(result.t[mask], result.e[mask, 1], color='#d95f02', linestyle='--', linewidth=1.3)
    inset.set_xlim(70.0, 79.0)
    inset.set_ylim(-0.6, 0.6)
    inset.grid(True, alpha=0.25)
    mark_inset(ax, inset, loc1=2, loc2=4, fc='none', ec='0.2', lw=0.8)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=0.93)
    return _savefig(filename, output_dir=output_dir)


def plot_robot_arm_paper_fig2(result: PaperRobotArmResult,
                              filename: str = 'robot_arm_paper_fig2_parameter_evolution.png',
                              output_dir: Optional[Path] = None) -> Path:
    """论文机械臂 Fig.2：参数矩阵演化。"""
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 8.0), sharex=True)
    histories = [result.p1_history, result.p2_history]
    titles = ['(a)', '(b)']
    colors = [
        '#1f77b4', '#ff7f0e', '#f1b514', '#9467bd', '#2ca02c',
        '#8fd0ff', '#d62728', '#00429d', '#f4777f', '#bc8f00',
    ]

    for ax, history, title in zip(axes, histories, titles):
        for color, (label, values) in zip(colors, _paper_series_from_matrix_history(history).items()):
            ax.plot(result.t, values, color=color, linewidth=1.25, label=label)
        ax.set_xlim(0.0, 100.0)
        ax.grid(True, alpha=0.3)
        ax.set_title(title, y=-0.18)
        ax.legend(loc='center right', fontsize=8, frameon=False)

    fig.suptitle(r'Evolution of parameter matrices: (a) $\bar{P}_1$ matrix parameters; (b) $\bar{P}_2$ matrix parameters.',
                 fontsize=11, y=0.985)
    axes[1].set_xlabel('Time (s)')
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.07, top=0.94, hspace=0.07)
    return _savefig(filename, output_dir=output_dir)


def generate_robot_arm_paper_figures(
    result: PaperRobotArmResult,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """生成论文机械臂 Fig.1 / Fig.2。"""
    print("\n生成机械臂论文复现图表...")
    return [
        plot_robot_arm_paper_fig1(result, output_dir=output_dir),
        plot_robot_arm_paper_fig2(result, output_dir=output_dir),
    ]


def generate_robot_arm_paper_exact_figures(
    result: PaperRobotArmExactResult,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """生成机械臂 strict paper path 图表。"""
    print("\n生成机械臂 strict paper path 图表...")
    return [
        plot_robot_arm_paper_fig1(
            result,
            filename='robot_arm_paper_fig1_tracking_errors_exact.png',
            output_dir=output_dir,
        ),
        plot_robot_arm_paper_fig2(
            result,
            filename='robot_arm_paper_fig2_parameter_evolution_exact.png',
            output_dir=output_dir,
        ),
    ]


# ════════════════════════════════════════════════════════════
# F-16 论文图（Fig.4 / Fig.5）
# ════════════════════════════════════════════════════════════

def _f16_upper_tri_series(history: np.ndarray) -> Dict[str, np.ndarray]:
    """从 6×6 矩阵历史中提取上三角元素（含对角线），21 条曲线。"""
    n = history.shape[1]
    series = {}
    for i in range(n):
        for j in range(i, n):
            if i == j:
                label = rf'$\bar{{P}}_{{{i+1}{j+1}}}$'
                series[label] = history[:, i, j]
            else:
                label = rf'$2\bar{{P}}_{{{i+1}{j+1}}}$'
                series[label] = 2.0 * history[:, i, j]
    return series


def plot_f16_paper_fig4(result: PaperF16Result,
                        filename: str = 'f16_paper_fig4_tracking_trajectory.png',
                        output_dir: Optional[Path] = None) -> Path:
    """论文 F-16 Fig.4：追踪误差三维轨迹图。

    主图：(e₁, e₂, e₃) 三维相轨迹。
    内嵌插图：e₁, e₂, e₃ 时间域误差曲线。
    """
    fig = plt.figure(figsize=(9, 7))

    # ── 主图：3D 相轨迹 ──────────────────────────────────
    ax3 = fig.add_subplot(1, 1, 1, projection='3d')
    e1, e2, e3 = result.e[:, 0], result.e[:, 1], result.e[:, 2]
    dt = result.t[1] - result.t[0]
    t_fault_idx = int(40.0 / dt)

    ax3.plot(e1[:t_fault_idx], e2[:t_fault_idx], e3[:t_fault_idx],
             color='#1f77b4', linewidth=1.0, alpha=0.9, label='Pre-fault')
    ax3.plot(e1[t_fault_idx:], e2[t_fault_idx:], e3[t_fault_idx:],
             color='#d62728', linewidth=1.0, alpha=0.9, label='Post-fault')
    ax3.scatter([e1[0]], [e2[0]], [e3[0]], c='blue', s=40, marker='o', zorder=5, label='Start')
    ax3.scatter([0], [0], [0], c='k', s=30, zorder=5, marker='x')
    ax3.set_xlabel(r'$e_1$', fontsize=10)
    ax3.set_ylabel(r'$e_2$', fontsize=10)
    ax3.set_zlabel(r'$e_3$', fontsize=10)
    ax3.set_title('Fig. 4  3D Tracking Trajectory', fontsize=12)
    ax3.legend(loc='upper left', frameon=False, fontsize=8)
    ax3.view_init(elev=30, azim=45)

    # ── 内嵌插图：误差时间域曲线 ─────────────────────────
    inset = fig.add_axes([0.58, 0.55, 0.35, 0.30])   # [left, bottom, width, height]
    colors_e = ['#1f77b4', '#d62728', '#2ca02c']
    labels_e = [r'$e_1$', r'$e_2$', r'$e_3$']
    for j in range(result.e.shape[1]):
        inset.plot(result.t, result.e[:, j],
                   color=colors_e[j], linewidth=1.2, label=labels_e[j])
    inset.axvline(x=40.0, color='k', linestyle=':', linewidth=0.8, alpha=0.6)
    inset.set_xlabel('Time (s)', fontsize=8)
    inset.set_ylabel('Error', fontsize=8)
    inset.set_xlim(0.0, 60.0)
    inset.legend(loc='upper right', frameon=False, fontsize=7)
    inset.grid(True, alpha=0.25)
    inset.tick_params(labelsize=7)

    fig.tight_layout()
    return _savefig(filename, output_dir=output_dir)


def plot_f16_paper_fig5(result: PaperF16Result,
                        filename: str = 'f16_paper_fig5_parameter_evolution.png',
                        output_dir: Optional[Path] = None) -> Path:
    """论文 F-16 Fig.5：参数矩阵 P̄₁/P̄₂ 演化曲线。

    6×6 矩阵有 21 条独立曲线，以两个子图分别展示 P̄₁ 和 P̄₂。
    全部上三角元素均用彩色线绘制，对角线元素加粗并添加 label。
    """
    fig, axes = plt.subplots(2, 1, figsize=(9, 9), sharex=True)
    n = result.p1_history.shape[1]

    # 为 21 条曲线生成颜色（使用 tab20 色谱 + 额外 1 色）
    cmap = plt.cm.get_cmap('tab20', 20)
    all_colors = [cmap(i) for i in range(20)]
    all_colors.append('#8B4513')  # 第 21 色

    for ax, history, title_char in zip(
        axes, [result.p1_history, result.p2_history], ['1', '2']
    ):
        idx = 0
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    label = rf'$\bar{{P}}_{{{i+1}{j+1}}}$'
                    ax.plot(result.t, history[:, i, j],
                            color=all_colors[idx], linewidth=1.5, label=label)
                else:
                    label = rf'$2\bar{{P}}_{{{i+1}{j+1}}}$'
                    ax.plot(result.t, 2.0 * history[:, i, j],
                            color=all_colors[idx], linewidth=0.8, alpha=0.7)
                idx += 1
        ax.set_xlim(0.0, result.t[-1])
        ax.grid(True, alpha=0.3)
        ax.set_title(f'({chr(ord("a") + int(title_char) - 1)})', y=-0.18)
        ax.legend(loc='center right', fontsize=7, frameon=False, ncol=2)

    fig.suptitle(
        r'Evolution of parameter matrices: (a) $\bar{P}_1$; (b) $\bar{P}_2$.',
        fontsize=11, y=0.985,
    )
    axes[1].set_xlabel('Time (s)')
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.07, top=0.94, hspace=0.1)
    return _savefig(filename, output_dir=output_dir)


def generate_f16_paper_figures(
    result: PaperF16Result,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """生成论文 F-16 Fig.4 / Fig.5。"""
    print("\n生成 F-16 论文复现图表...")
    return [
        plot_f16_paper_fig4(result, output_dir=output_dir),
        plot_f16_paper_fig5(result, output_dir=output_dir),
    ]


# ════════════════════════════════════════════════════════════
# Fig. 6 — IRL vs LMI 对比（F-16 稳定问题）
# ════════════════════════════════════════════════════════════

def plot_f16_paper_fig6(result: F16ComparisonResult,
                        filename: str = 'f16_paper_fig6_irl_vs_lmi.png',
                        output_dir: Optional[Path] = None) -> Path:
    """论文 Fig.6：IRL vs LMI 方法对比。

    三子图：(a) IRL 稳定误差, (b) LMI 稳定误差, (c) 性能指标对比。
    """
    fig, axes = plt.subplots(3, 1, figsize=(9, 10))

    colors_e = ['#1f77b4', '#d62728', '#2ca02c']
    labels_e = [r'$e_1$', r'$e_2$', r'$e_3$']
    t_fault = result.t_fault

    # ── 子图 (a)：IRL 方法 ───────────────────────────────
    ax_a = axes[0]
    for j in range(3):
        ax_a.plot(result.t, result.e_irl[:, j],
                  color=colors_e[j], linewidth=1.3, label=labels_e[j])
    ax_a.axvline(x=t_fault, color='k', linestyle=':', linewidth=0.8, alpha=0.5)
    ax_a.set_ylabel('Error')
    ax_a.set_title('(a) Learning stabilization process (IRL)', fontsize=11)
    ax_a.legend(loc='upper right', frameon=False, fontsize=9)
    ax_a.grid(True, alpha=0.3)
    ax_a.set_xlim(0, 60)

    # 插图 40-60s
    inset_a = inset_axes(ax_a, width='30%', height='35%', loc='center right', borderpad=3.0)
    mask_a = (result.t >= 40.0) & (result.t <= 60.0)
    for j in range(3):
        inset_a.plot(result.t[mask_a], result.e_irl[mask_a, j],
                     color=colors_e[j], linewidth=1.0)
    inset_a.set_xlim(40, 60)
    inset_a.grid(True, alpha=0.2)
    inset_a.tick_params(labelsize=6)

    # ── 子图 (b)：LMI 方法 ───────────────────────────────
    ax_b = axes[1]
    for j in range(3):
        ax_b.plot(result.t, result.e_lmi[:, j],
                  color=colors_e[j], linewidth=1.3, label=labels_e[j])
    ax_b.axvline(x=t_fault, color='k', linestyle=':', linewidth=0.8, alpha=0.5)
    ax_b.set_ylabel('Error')
    ax_b.set_title('(b) Stabilization process (LMI)', fontsize=11)
    ax_b.legend(loc='upper right', frameon=False, fontsize=9)
    ax_b.grid(True, alpha=0.3)
    ax_b.set_xlim(0, 60)

    # 插图 40-60s
    inset_b = inset_axes(ax_b, width='30%', height='35%', loc='center right', borderpad=3.0)
    mask_b = (result.t >= 40.0) & (result.t <= 60.0)
    for j in range(3):
        inset_b.plot(result.t[mask_b], result.e_lmi[mask_b, j],
                     color=colors_e[j], linewidth=1.0)
    inset_b.set_xlim(40, 60)
    inset_b.grid(True, alpha=0.2)
    inset_b.tick_params(labelsize=6)

    # ── 子图 (c)：性能指标对比 ─────────────────────────────
    ax_c = axes[2]
    ax_c.semilogy(result.t, result.cost_irl, color='#1f77b4', linewidth=1.5, label='IRL')
    ax_c.semilogy(result.t, result.cost_lmi, color='#d62728', linewidth=1.5, linestyle='--', label='LMI')
    ax_c.axvline(x=t_fault, color='k', linestyle=':', linewidth=0.8, alpha=0.5)
    ax_c.set_xlabel('Time (s)')
    ax_c.set_ylabel(r'$\sum \|e\|^2$')
    ax_c.set_title(r'(c) Performance index comparison', fontsize=11)
    ax_c.legend(loc='lower right', frameon=False, fontsize=9)
    ax_c.grid(True, alpha=0.3)
    ax_c.set_xlim(0, 60)

    fig.suptitle('Fig. 6  IRL vs LMI Comparison', fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return _savefig(filename, output_dir=output_dir)


def generate_f16_comparison_figures(
    result: F16ComparisonResult,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """生成论文 Fig.6 对比图。"""
    print("\n生成 F-16 IRL vs LMI 对比图表...")
    return [
        plot_f16_paper_fig6(result, output_dir=output_dir),
    ]
