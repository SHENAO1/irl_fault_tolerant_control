# Session State

`docs/session_state.md` 是当前任务的唯一实时 baton。跨 Claude Code / Codex 切换前，先更新这里；如果这里没有最新状态，视为未完成交接。

## Current Goal

明确 `--exp1` 与 `--exp1-exact` 的定位边界，避免把“带锚定的论文主复现路径”和“无锚定 strict 路径”的结果混写到同一套结论里。

## Why It Matters

当前仓库同时存在论文主路径、strict path 和 legacy path。若不先锁定它们的职责，后续文档、结果摘要和代码入口会继续混淆，切换代理时也会重复梳理同一问题。

## Current Status

- `main.py`、`src/simulation/paper_robot_arm.py`、`src/config/robot_arm_params.py` 等文件已有未提交改动，围绕论文机械臂路径与 exact path 在继续演进
- `src/simulation/paper_robot_arm_exact.py` 和 `src/tests/test_robot_arm_paper_exact.py` 已新增，strict path 已有可运行实现
- `results/latest/paper_exact/docs/summary.md` 显示 strict path 在不使用 baseline / target anchor 时，误差可收敛到较低水平，但 `P̄1/P̄2` 与论文目标值相差很大
- `docs/progress.md` 仍以较早的项目总结为主，尚未承担跨代理 baton 职责

## Files In Play

- `main.py`
- `src/simulation/paper_robot_arm.py`
- `src/simulation/paper_robot_arm_exact.py`
- `src/config/robot_arm_params.py`
- `src/tests/test_robot_arm_paper_exact.py`
- `docs/robot_arm_exact_formula_mapping.md`
- `docs/progress.md`
- `results/latest/paper_exact/docs/summary.md`

## Evidence

- `results/latest/paper_exact/docs/summary.md`
  `baseline_used: False`、`target_anchor_used: False`，但 `P̄1/P̄2` 最大相对误差仍分别约为 `1949.8902%` 和 `17086.4408%`
- `results/latest/paper/docs/summary.md`
  当前主路径的跟踪误差较低，但 `P̄1/P̄2` 也没有自然收敛到论文目标值
- `docs/robot_arm_exact_formula_mapping.md`
  已整理 strict path 相关公式映射，可作为继续收敛 exact path 定义的依据
- `git diff --stat`
  机械臂主路径、参数、作图和测试文件仍有未提交改动，说明当前任务尚在收尾前阶段

## Open Questions

- `--exp1` 是否继续作为“论文主复现路径”，而 `--exp1-exact` 明确作为“严格公式路径 / 对照路径”
- `docs/progress.md` 里关于机械臂结果的表述，是否需要拆成“主路径结论”和“strict path 结论”两部分
- 现有未提交改动里，哪些属于准备保留的产品化入口，哪些只是中间调试痕迹

## Exact Next Step

先审阅 `main.py`、`src/simulation/paper_robot_arm_exact.py`、`src/tests/test_robot_arm_paper_exact.py` 与 `results/latest/paper_exact/docs/summary.md`，然后把 `--exp1` / `--exp1-exact` 的职责边界补写到 `docs/progress.md`，避免后续再把两条路径混作同一结论。

## Do Not Repeat

- 不要再把 strict path 的大矩阵误差当成 `--exp1` 主路径的回归结果
- 不要假设无锚定路径只靠调参就会自然收敛到论文 `P̄` 目标值；`docs/option_b_analysis.md` 已记录相反证据
- 不要依赖历史聊天记录恢复上下文；接手时先读本文件
