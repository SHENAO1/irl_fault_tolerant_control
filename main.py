"""
主入口：复现 Zhang et al. 2019 IEEE TFS 论文仿真结果

运行方式：
    cd e:/wanru/irl_fault_tolerant_control
    python main.py [--exp1] [--exp1-exact] [--exp2] [--test]

参数：
    --exp1 : 只运行实验1（机械臂）
    --exp1-exact : 只运行机械臂 strict paper path
    --exp2 : 只运行实验2（F-16）
    --test : 只运行单元测试
    （不带参数默认运行全部实验）
"""
import sys
import os
import argparse
import json
import shutil
import time
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List

# 将 src 加入 Python 路径
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
ROOT_PATH = Path(ROOT)
DATA_ROOT = ROOT_PATH / 'data'
RESULTS_ROOT = ROOT_PATH / 'results'

from src.simulation.run_experiments import (
    run_robot_arm_experiment,
    run_robot_arm_experiment_exact,
    run_robot_arm_experiment_legacy,
    run_f16_experiment,
)
from src.simulation.paper_robot_arm import write_paper_robot_arm_summary
from src.simulation.paper_robot_arm_exact import write_paper_robot_arm_exact_summary
from src.simulation.paper_f16 import (
    run_paper_f16_experiment,
    write_paper_f16_summary,
    PaperF16Result,
)
from src.simulation.paper_f16_lmi import (
    run_f16_comparison_experiment,
    F16ComparisonResult,
)
from src.config import robot_arm_params as ra
from src.visualization.plot_results import (
    generate_robot_arm_figures,
    generate_robot_arm_paper_figures,
    generate_robot_arm_paper_exact_figures,
    generate_f16_figures,
    generate_f16_paper_figures,
    generate_f16_comparison_figures,
)


@dataclass
class RunPaths:
    run_id: str
    mode: str
    run_dir: Path
    figures_dir: Path
    docs_dir: Path
    debug_dir: Path
    latest_dir: Path
    manifest_path: Path


def create_run_paths(mode: str, timestamp: str | None = None) -> RunPaths:
    """为单次实验创建结果归档目录。"""
    stamp = timestamp or datetime.now().strftime('%Y%m%d_%H%M')
    run_id = f'{stamp}_{mode}'
    run_dir = RESULTS_ROOT / 'runs' / run_id
    figures_dir = run_dir / 'figures'
    docs_dir = run_dir / 'docs'
    latest_dir = RESULTS_ROOT / 'latest' / mode

    figures_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    return RunPaths(
        run_id=run_id,
        mode=mode,
        run_dir=run_dir,
        figures_dir=figures_dir,
        docs_dir=docs_dir,
        debug_dir=run_dir / 'debug',
        latest_dir=latest_dir,
        manifest_path=run_dir / 'manifest.json',
    )


def ensure_debug_dir(run_paths: RunPaths) -> Path:
    run_paths.debug_dir.mkdir(parents=True, exist_ok=True)
    return run_paths.debug_dir


def _relative_to_root(path: Path) -> str:
    return path.resolve().relative_to(ROOT_PATH.resolve()).as_posix()


def _clear_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def mirror_directory(src: Path, dst: Path) -> None:
    _clear_directory(dst)
    if not src.exists():
        dst.mkdir(parents=True, exist_ok=True)
        return
    shutil.copytree(src, dst)


def mirror_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _collect_run_files(run_paths: RunPaths) -> List[str]:
    files: List[str] = []
    for base in [run_paths.figures_dir, run_paths.docs_dir, run_paths.debug_dir]:
        if not base.exists():
            continue
        for path in sorted(p for p in base.rglob('*') if p.is_file()):
            files.append(_relative_to_root(path))
    files.append(_relative_to_root(run_paths.manifest_path))
    return files


def write_manifest(
    run_paths: RunPaths,
    command: Iterable[str],
    data_files: Iterable[Path],
    duration_seconds: float | None = None,
    notes: Iterable[str] | None = None,
) -> None:
    payload = {
        'run_id': run_paths.run_id,
        'mode': run_paths.mode,
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'command': list(command),
        'run_dir': _relative_to_root(run_paths.run_dir),
        'data_files': [_relative_to_root(path) for path in data_files],
        'result_files': _collect_run_files(run_paths),
        'notes': list(notes or []),
    }
    if duration_seconds is not None:
        payload['duration_seconds'] = round(float(duration_seconds), 3)
        payload['duration_human'] = format_duration(duration_seconds)
    run_paths.manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )


def sync_run_outputs(
    run_paths: RunPaths,
    *,
    update_compat_figures: bool = False,
    update_paper_summary: bool = False,
) -> None:
    mirror_directory(run_paths.run_dir, run_paths.latest_dir)

    if update_compat_figures:
        mirror_directory(run_paths.figures_dir, RESULTS_ROOT / 'figures')

    if update_paper_summary:
        summary_src = run_paths.docs_dir / 'summary.md'
        if summary_src.exists():
            mirror_file(summary_src, RESULTS_ROOT / 'robot_arm_paper_summary.md')


def save_data(results: dict, name: str, run_paths: RunPaths) -> List[Path]:
    """将仿真结果保存为 .npz 文件"""
    data_files: List[Path] = []

    for key in ['irl', 'lqr', 'pid']:
        traj = results[key]
        path = DATA_ROOT / f'{run_paths.run_id}_{name}_{key}.npz'
        np.savez(path,
                 t=traj.t,
                 x=traj.x,
                 x_d=traj.x_d,
                 e=traj.e,
                 e_aug=traj.e_aug,
                 u_desired=traj.u_desired,
                 u_actual=traj.u_actual)
        print(f"  数据已保存：{path}")
        data_files.append(path)

    # 保存 IRL 收敛历史
    irl_res = results['irl_result']
    history_path = DATA_ROOT / f'{run_paths.run_id}_{name}_irl_history.npz'
    np.savez(history_path,
             iters=np.array([r.iteration for r in irl_res.history]),
             delta_Wc=np.array([r.delta_Wc for r in irl_res.history]),
             theta_rank=np.array([r.theta_rank for r in irl_res.history]),
             converged=np.array([irl_res.converged]),
             Wc_final=irl_res.Wc)
    print(f"  IRL 历史已保存：{history_path}")
    data_files.append(history_path)
    return data_files


def save_paper_robot_arm_data(results: dict, run_paths: RunPaths) -> List[Path]:
    """保存论文机械臂复现实验数据。"""
    paper = results['paper_result']
    data_path = DATA_ROOT / f'{run_paths.run_id}_robot_arm_paper.npz'
    np.savez(
        data_path,
        t=paper.t,
        x=paper.x,
        xr=paper.xr,
        e=paper.e,
        z=paper.z,
        u=paper.u,
        u_fault=paper.u_fault,
        memberships=paper.memberships,
        u_rules=paper.u_rules,
        p1_history=paper.p1_history,
        p2_history=paper.p2_history,
        p1_final=paper.p1_final,
        p2_final=paper.p2_final,
        seed=np.array([paper.seed]),
    )
    print(f"  论文复现数据已保存：{data_path}")

    summary_path = run_paths.docs_dir / 'summary.md'
    write_paper_robot_arm_summary(paper, summary_path)
    print(f"  论文复现摘要已保存：{summary_path}")
    return [data_path]


def save_paper_robot_arm_exact_data(results: dict, run_paths: RunPaths) -> List[Path]:
    """保存论文机械臂 strict path 数据。"""
    exact = results['exact_result']
    data_path = DATA_ROOT / f'{run_paths.run_id}_robot_arm_paper_exact.npz'
    np.savez(
        data_path,
        t=exact.t,
        x=exact.x,
        xr=exact.xr,
        e=exact.e,
        z=exact.z,
        u=exact.u,
        u_fault=exact.u_fault,
        memberships=exact.memberships,
        u_rules=exact.u_rules,
        p1_history=exact.p1_history,
        p2_history=exact.p2_history,
        p1_final=exact.p1_final,
        p2_final=exact.p2_final,
        ehat_history=exact.ehat_history,
        seed=np.array([exact.seed]),
        baseline_used=np.array([exact.baseline_used]),
        target_anchor_used=np.array([exact.target_anchor_used]),
    )
    print(f"  strict path 数据已保存：{data_path}")

    summary_path = run_paths.docs_dir / 'summary.md'
    write_paper_robot_arm_exact_summary(
        exact,
        summary_path,
        paper_targets=(ra.PAPER['paper_p1'], ra.PAPER['paper_p2']),
    )
    print(f"  strict path 摘要已保存：{summary_path}")
    return [data_path]


def format_duration(seconds: float) -> str:
    total_seconds = int(round(float(seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    parts: List[str] = []
    if hours:
        parts.append(f'{hours}h')
    if hours or minutes:
        parts.append(f'{minutes}m')
    parts.append(f'{secs}s')
    return ' '.join(parts)


def _trajectory_metrics(traj, t_fault: float) -> Dict[str, float]:
    e_norm = np.linalg.norm(traj.e, axis=1)
    mask_after = traj.t >= t_fault
    post_fault = e_norm[mask_after]
    post_fault_last = post_fault[-max(1, len(post_fault) // 5):] if len(post_fault) else np.array([])
    return {
        'max_error_norm': float(np.max(e_norm)),
        'post_fault_mean_error_norm': float(np.mean(post_fault)) if len(post_fault) else float('nan'),
        'post_fault_last20pct_error_norm': float(np.mean(post_fault_last)) if len(post_fault_last) else float('nan'),
        'max_desired_u': float(np.max(np.abs(traj.u_desired))) if traj.u_desired.size else 0.0,
        'max_actual_u': float(np.max(np.abs(traj.u_actual))) if traj.u_actual.size else 0.0,
    }


def write_legacy_robot_arm_summary(
    results: dict,
    run_paths: RunPaths,
    duration_seconds: float,
) -> Path:
    from src.config.robot_arm_params import FAULT as RA_FAULT

    path = run_paths.docs_dir / 'summary.md'
    irl_result = results['irl_result']
    records = irl_result.history
    final_delta = records[-1].delta_Wc if records else float('nan')
    min_rank = min((record.theta_rank for record in records if record.theta_rank > 0), default=None)

    metrics = {
        'IRL-FTC': _trajectory_metrics(results['irl'], RA_FAULT['t_fault']),
        'LQR': _trajectory_metrics(results['lqr'], RA_FAULT['t_fault']),
        'PID': _trajectory_metrics(results['pid'], RA_FAULT['t_fault']),
    }

    lines = [
        '# Robot Arm Legacy Experiment Summary',
        '',
        '- command: `python main.py --exp1-legacy`',
        f'- runtime on this machine: {format_duration(duration_seconds)} ({duration_seconds:.1f}s)',
        '- note: this legacy path is long-running because it includes off-policy IRL policy iteration before faulted evaluation.',
        '',
        '## Fault Setup',
        '',
        f"- t_fault: {RA_FAULT['t_fault']}",
        f"- lambda_fault: {RA_FAULT['lambda_fault']}",
        f"- bias: {RA_FAULT['bias']}",
        '',
        '## IRL Training Status',
        '',
        f'- converged: {irl_result.converged}',
        f'- iterations: {irl_result.n_iterations}',
        f'- final ΔWc: {final_delta:.4e}',
        f"- minimum data rank observed: {min_rank if min_rank is not None else 'unavailable in saved history'}",
        '',
        '## Tracking Metrics',
        '',
    ]

    for label, values in metrics.items():
        lines.extend([
            f'### {label}',
            '',
            f"- max ||e||₂: {values['max_error_norm']:.4f}",
            f"- post-fault mean ||e||₂: {values['post_fault_mean_error_norm']:.4f}",
            f"- post-fault last-20% mean ||e||₂: {values['post_fault_last20pct_error_norm']:.4f}",
            f"- max |u_desired|: {values['max_desired_u']:.4f}",
            f"- max |u_actual|: {values['max_actual_u']:.4f}",
            '',
        ])

    lines.extend([
        '## Reading',
        '',
        '- Current legacy IRL result is not converged and remains much worse than the LQR/PID baselines after the fault.',
        '- Use this summary as a legacy baseline reference, not as the paper-faithful reproduction path.',
        '',
    ])

    path.write_text('\n'.join(lines), encoding='utf-8')
    print(f"  Legacy 摘要已保存：{path}")
    return path


def main():
    parser = argparse.ArgumentParser(description='IRL 容错控制论文复现')
    parser.add_argument('--exp1', action='store_true', help='只运行机械臂论文复现实验')
    parser.add_argument('--exp1-exact', action='store_true', help='只运行机械臂 strict paper path')
    parser.add_argument('--exp1-legacy', action='store_true', help='运行旧版机械臂实验')
    parser.add_argument('--exp2', action='store_true', help='只运行F-16实验')
    parser.add_argument('--test', action='store_true', help='只运行单元测试')
    parser.add_argument('--no-plot', action='store_true', help='不生成图表')
    args = parser.parse_args()

    run_all = not (args.exp1 or args.exp1_exact or args.exp1_legacy or args.exp2 or args.test)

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
        run_paths = create_run_paths('paper')
        start_time = time.perf_counter()
        results1 = run_robot_arm_experiment(verbose=True)
        duration_seconds = time.perf_counter() - start_time
        data_files = save_paper_robot_arm_data(results1, run_paths)

        if not args.no_plot:
            generate_robot_arm_paper_figures(
                results1['paper_result'],
                output_dir=run_paths.figures_dir,
            )
        write_manifest(
            run_paths,
            command=sys.argv,
            data_files=data_files,
            duration_seconds=duration_seconds,
            notes=['robot arm paper reproduction'],
        )
        sync_run_outputs(
            run_paths,
            update_compat_figures=True,
            update_paper_summary=True,
        )

    if args.exp1_exact:
        run_paths = create_run_paths('paper_exact')
        start_time = time.perf_counter()
        results1_exact = run_robot_arm_experiment_exact(verbose=True)
        duration_seconds = time.perf_counter() - start_time
        data_files = save_paper_robot_arm_exact_data(results1_exact, run_paths)

        if not args.no_plot:
            generate_robot_arm_paper_exact_figures(
                results1_exact['exact_result'],
                output_dir=run_paths.figures_dir,
            )
        write_manifest(
            run_paths,
            command=sys.argv,
            data_files=data_files,
            duration_seconds=duration_seconds,
            notes=['robot arm paper exact reproduction'],
        )
        sync_run_outputs(run_paths)

    if args.exp1_legacy:
        run_paths = create_run_paths('legacy')
        start_time = time.perf_counter()
        legacy_results = run_robot_arm_experiment_legacy(verbose=True)
        duration_seconds = time.perf_counter() - start_time
        data_files = save_data(legacy_results, 'robot_arm_legacy', run_paths)
        write_legacy_robot_arm_summary(legacy_results, run_paths, duration_seconds)

        if not args.no_plot:
            from src.config.robot_arm_params import FAULT as RA_FAULT
            generate_robot_arm_figures(
                traj_irl=legacy_results['irl'],
                traj_lqr=legacy_results['lqr'],
                traj_pid=legacy_results['pid'],
                irl_result=legacy_results['irl_result'],
                t_fault=RA_FAULT['t_fault'],
                output_dir=run_paths.figures_dir,
            )
        write_manifest(
            run_paths,
            command=sys.argv,
            data_files=data_files,
            duration_seconds=duration_seconds,
            notes=['legacy robot arm comparison'],
        )
        sync_run_outputs(run_paths, update_compat_figures=True)

    # ─── 实验2：F-16 论文复现 ────────────────────────────────
    if args.exp2 or run_all:
        run_paths = create_run_paths('f16')
        start_time = time.perf_counter()
        f16_result: PaperF16Result = run_paper_f16_experiment(verbose=True)
        duration_seconds = time.perf_counter() - start_time

        # 保存数据
        data_path = DATA_ROOT / f'{run_paths.run_id}_f16_paper.npz'
        np.savez(
            data_path,
            t=f16_result.t,
            z=f16_result.z,
            e=f16_result.e,
            xr=f16_result.xr,
            u=f16_result.u,
            u_fault=f16_result.u_fault,
            memberships=f16_result.memberships,
            p1_history=f16_result.p1_history,
            p2_history=f16_result.p2_history,
            p1_final=f16_result.p1_final,
            p2_final=f16_result.p2_final,
            seed=np.array([f16_result.seed]),
        )
        print(f"  F-16 数据已保存：{data_path}")
        data_files = [data_path]

        summary_path = run_paths.docs_dir / 'summary.md'
        write_paper_f16_summary(f16_result, summary_path)
        print(f"  F-16 摘要已保存：{summary_path}")

        if not args.no_plot:
            generate_f16_paper_figures(f16_result, output_dir=run_paths.figures_dir)

            # Fig.6 IRL vs LMI 对比
            comparison_result = run_f16_comparison_experiment(verbose=True)
            generate_f16_comparison_figures(comparison_result, output_dir=run_paths.figures_dir)

        write_manifest(
            run_paths,
            command=sys.argv,
            data_files=data_files,
            duration_seconds=duration_seconds,
            notes=['f16 paper reproduction'],
        )
        sync_run_outputs(run_paths)

    print("\n全部实验完成！结果已归档到 results/runs/，latest 镜像位于 results/latest/")


if __name__ == '__main__':
    main()
