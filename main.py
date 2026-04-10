"""
主入口：复现 Zhang et al. 2019 IEEE TFS 论文仿真结果

运行方式：
    cd e:/wanru/irl_fault_tolerant_control
    python main.py [--exp1] [--exp2] [--test]

参数：
    --exp1 : 只运行实验1（机械臂）
    --exp2 : 只运行实验2（F-16）
    --test : 只运行单元测试
    （不带参数默认运行全部实验）
"""
import sys
import os
import argparse
import numpy as np

# 将 src 加入 Python 路径
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.simulation.run_experiments import run_robot_arm_experiment, run_f16_experiment
from src.visualization.plot_results import generate_robot_arm_figures, generate_f16_figures


def save_data(results: dict, name: str):
    """将仿真结果保存为 .npz 文件"""
    data_dir = os.path.join(ROOT, 'data')
    os.makedirs(data_dir, exist_ok=True)

    for key in ['irl', 'lqr', 'pid']:
        traj = results[key]
        path = os.path.join(data_dir, f'{name}_{key}.npz')
        np.savez(path,
                 t=traj.t,
                 x=traj.x,
                 x_d=traj.x_d,
                 e=traj.e,
                 e_aug=traj.e_aug,
                 u_desired=traj.u_desired,
                 u_actual=traj.u_actual)
        print(f"  数据已保存：{path}")

    # 保存 IRL 收敛历史
    irl_res = results['irl_result']
    history_path = os.path.join(data_dir, f'{name}_irl_history.npz')
    np.savez(history_path,
             iters=np.array([r.iteration for r in irl_res.history]),
             delta_Wc=np.array([r.delta_Wc for r in irl_res.history]),
             Wc_final=irl_res.Wc)
    print(f"  IRL 历史已保存：{history_path}")


def main():
    parser = argparse.ArgumentParser(description='IRL 容错控制论文复现')
    parser.add_argument('--exp1', action='store_true', help='只运行机械臂实验')
    parser.add_argument('--exp2', action='store_true', help='只运行F-16实验')
    parser.add_argument('--test', action='store_true', help='只运行单元测试')
    parser.add_argument('--no-plot', action='store_true', help='不生成图表')
    args = parser.parse_args()

    run_all = not (args.exp1 or args.exp2 or args.test)

    # ─── 单元测试 ────────────────────────────────────────────
    if args.test or run_all:
        print("\n运行单元测试...")
        import subprocess
        result = subprocess.run(
            [sys.executable, '-m', 'pytest', 'src/tests/', '-v'],
            cwd=ROOT
        )
        if result.returncode != 0:
            print("⚠ 部分单元测试失败，请检查后继续")
        if args.test:
            return

    # ─── 实验1：机械臂 ───────────────────────────────────────
    if args.exp1 or run_all:
        results1 = run_robot_arm_experiment(verbose=True)
        save_data(results1, 'robot_arm')

        if not args.no_plot:
            from src.config.robot_arm_params import FAULT as RA_FAULT
            generate_robot_arm_figures(
                traj_irl=results1['irl'],
                traj_lqr=results1['lqr'],
                traj_pid=results1['pid'],
                irl_result=results1['irl_result'],
                t_fault=RA_FAULT['t_fault'],
            )

    # ─── 实验2：F-16 ─────────────────────────────────────────
    if args.exp2 or run_all:
        results2 = run_f16_experiment(verbose=True)
        save_data(results2, 'f16')

        if not args.no_plot:
            from src.config.f16_params import FAULT as F16_FAULT
            generate_f16_figures(
                traj_irl=results2['irl'],
                traj_lqr=results2['lqr'],
                traj_pid=results2['pid'],
                irl_result=results2['irl_result'],
                t_fault=F16_FAULT['t_fault'],
            )

    print("\n全部实验完成！图表保存在 results/figures/")


if __name__ == '__main__':
    main()
