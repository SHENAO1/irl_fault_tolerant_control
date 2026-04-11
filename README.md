# IRL Fault-Tolerant Control Reproduction

这个仓库用于复现论文 `AFFTTC_IRL_ActuatorFault_UnknownSystem.PDF` 中的容错跟踪控制实验，并保留一条 legacy 机械臂路径用于和旧实现做对比。

## 运行入口

- 论文机械臂复现路径：`python main.py --exp1`
- 论文机械臂 strict path：`python main.py --exp1-exact`
- 旧版机械臂路径：`python main.py --exp1-legacy`
- F-16 路径：`python main.py --exp2`

## Claude Code / Codex 切换约定

跨代理切换时，不依赖聊天记录恢复上下文，统一按下面顺序读取：

1. `docs/session_state.md`
2. `docs/progress.md`
3. `results/latest/<mode>/docs/summary.md`
4. 当前 git dirty files

规则如下：

- `docs/session_state.md` 是唯一实时 baton，必须写清当前目标、证据、未决问题和唯一下一步
- `docs/progress.md` 只记录稳定事实、长期判断和里程碑
- `results/.../summary.md` 只记录运行结果，不承担“下一步做什么”的职责
- Claude Code 默认负责资料阅读和高层分析，Codex 默认负责仓库实现、验证和收尾

新开会话时可直接使用这句话：

> 请先读 `docs/session_state.md`，把它当当前唯一 baton；如果需要长期背景，再读 `docs/progress.md`；如果需要结果证据，再读最近 summary；然后直接执行 `Exact Next Step`。

## Results 目录说明

结果目录采用“按实验批次归档”的结构：

- `results/runs/<timestamp>_<mode>/`
- `results/latest/<mode>/`
- `results/figures/`
- `results/reference/paper/`

其中：

- `runs/` 保存每次运行的完整归档
- `latest/` 保存每个模式最近一次运行结果
- `figures/` 是兼容入口，保留给高频查看的最近图像
- `reference/paper/` 固定保存论文参考截图和文本摘录，供后续分析直接引用

## 为什么会有这些图

仓库里的图分成两类，不应混为一谈。

### 1. 论文对应图

论文机械臂主结果对应的是下面两张图：

- `robot_arm_paper_fig1_tracking_errors.png`
- `robot_arm_paper_fig2_parameter_evolution.png`

它们分别对应论文中的：

- Fig.1：`e1`、`e2` 跟踪误差轨迹
- Fig.2：`\bar{P}_1`、`\bar{P}_2` 参数矩阵元素演化

这两张图的目标是尽量贴近论文展示内容，用来回答“当前实现是否复现了论文的核心可视化结果”。

### 2. 工程诊断图

legacy 路径下还有下面几张图：

- `robot_arm_tracking_irl.png`
- `robot_arm_tracking_lqr.png`
- `robot_arm_error_comparison.png`
- `robot_arm_control_input.png`
- `robot_arm_irl_convergence.png`

这些图不是论文原文里的同款图，而是为了工程诊断额外保留的。设计它们的原因如下：

- `robot_arm_tracking_irl.png`
  用来看 IRL 控制器本身是否还能跟上参考轨迹，便于直接观察状态是否发散。
- `robot_arm_tracking_lqr.png`
  用来给名义控制器做基线参照，判断故障后退化程度，不把所有问题都归因到作图或数据处理。
- `robot_arm_error_comparison.png`
  用来把 `IRL / LQR / PID` 放到同一张图里比较误差量级，快速判断谁失效、谁还能稳定工作。
- `robot_arm_control_input.png`
  用来检查控制量是否异常放大。很多时候误差发散之前，控制输入会先出现不合理峰值。
- `robot_arm_irl_convergence.png`
  用来看 `IRL` 训练过程是否真的收敛。如果策略迭代本身没有收敛，那么后续故障仿真结果不能直接当作论文复现成功。

简化地说：

- 论文图回答“有没有复现论文核心现象”
- 工程图回答“代码为什么成功，或者为什么失败”

## 为什么 legacy 路径仍然保留这些额外图

legacy 路径不是论文严格复现路径，而是旧实现的对照组。它保留额外图像，是为了让下面这些问题能被直接看到：

- 旧 IRL 是否收敛
- 故障后误差是否重新收敛到零附近
- 控制输入是否失真或爆炸
- LQR、PID 是否反而比 IRL 更稳定

当前代码版本里，legacy 路径确实表现出 IRL 不收敛和故障后误差发散的问题，因此这些图是必要的，不是装饰性的。

## 运行时长说明

不同路径耗时差异很大：

- `python main.py --exp1`
  论文机械臂路径，通常是秒级
- `python main.py --exp1-legacy`
  legacy 路径包含 off-policy IRL 策略迭代，属于长时间运行任务；当前机器上最近一次完整运行约 `10m 56s`

因此，legacy 结果更适合按批次归档，而不是频繁手动重跑。
