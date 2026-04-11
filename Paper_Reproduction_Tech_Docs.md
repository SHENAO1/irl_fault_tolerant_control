# 论文复现技术文档


## Adaptive Fuzzy Fault-Tolerant Tracking Control for Partially Unknown Systems With Actuator Faults via Integral Reinforcement Learning Method —— 复现导向拆解


>
> 文档定位：本文档面向 MATLAB / Python 复现，不以摘要解读为目标，而以“可落地实现”为目标组织内容。正文持续区分三类信息：**【原文明确】**、**【推断】**、**【未说明】**。全部内容依据论文原文整理，并对复现关键处补充工程解释。
>
>
>



# 1. 论文任务与核心贡献

本文研究的问题是：针对**连续时间 T-S 模糊系统**，当系统存在**执行器故障**且部分系统动态**未知**时，如何设计一种**在线 fault-tolerant tracking control** 方法，使系统状态仍能跟踪给定参考轨迹，并保证跟踪误差最终收敛到零。【原文明确】这里的问题不是单一的调节问题，而是三个困难叠加后的联合问题：第一，目标是 tracking 而不是单纯 stabilization；第二，控制输入会经过执行器故障通道，实际作用到系统的是带失效和偏置的 $u_F(t)$；第三，系统并非完全已知，论文明确允许某些动态矩阵在控制求解时不被直接使用。【原文明确】


相对于传统方法，本文与三类路线形成明显区分。相对于标准 tracking 解法，本文不再依赖 steady-state input $u_r(t)$ 与反馈项 $u_d(t)$ 的分解，也不再要求 $B_i$ 可逆或系统完全已知；相对于普通 Policy Iteration，本文不针对固定、无干扰、完全已知的 nominal system，而是将 IRL 嵌入到模糊增广跟踪系统与执行器故障场景中；相对于 LMI 方法，本文主张使用一组解耦的 ARE / Lyapunov 结构与在线学习过程来替代传统依赖完整模型信息的离线求解。【原文明确】从复现角度看，论文最核心的创新点可以概括为四点：一是构造了 fuzzy-augmented tracking system，把 tracking 问题转化为 stabilizing problem；二是给出了规则级与整体级的模糊控制与性能指标设计；三是提出了带自适应参数 $\hat E_i$ 的 fuzzy IRL fault-tolerant 算法；四是证明在所给条件下 tracking error 最终收敛到零。【原文明确】




# 2. 问题建模


## 2.1 T-S 模糊系统模型


### 2.1.1 Plant Rule $i$

论文考虑的 T-S 模糊系统规则写为：



$$
\text{Plant Rule } i:
\quad
\text{IF } \theta_1(t)\text{ is }M_{i1}\ \text{and}\ \cdots\ \text{and}\ \theta_b(t)\text{ is }M_{ib},
\quad
\text{THEN } \dot x(t)=A_i x(t)+B_i u(t)
$$

其中 $i\in S=\{1,\dots,s\}$。【原文明确】


复现时怎么用：这一式定义了每条模糊规则对应的局部线性子系统，代码中需要先实现各规则的 $A_i,B_i$，再通过隶属度进行加权聚合。



### 2.1.2 总体模糊系统

总体系统写为：



$$
\dot x(t)=
\frac{\sum_{i=1}^{s}\mu_i(\theta(t))\left[A_i x(t)+B_i u(t)\right]}
{\sum_{i=1}^{s}\mu_i(\theta(t))}
=
\sum_{i=1}^{s} h_i(\theta(t))\left[A_i x(t)+B_i u(t)\right]
\tag{1}
$$

【原文明确】


复现时怎么用：这是主仿真中的系统微分方程。每个时间步需要先计算 $h_i(\theta(t))$，再聚合得到系统右端。



### 2.1.3 $\mu_i(\theta(t))$ 与 $h_i(\theta(t))$ 定义


$$\mu_i(\theta(t))=\prod_{j=1}^{b} M_{ij}[\theta(t)]$$

复现时怎么用：这一式给出每条规则的原始隶属度乘积，通常先根据前件变量计算各 membership grade，再相乘得到 $\mu_i$。



$$
h_i(\theta(t))=
\frac{\mu_i(\theta(t))}{\sum_{i=1}^{s}\mu_i(\theta(t))}
$$

复现时怎么用：这一式给出归一化规则权重，是所有模糊加权求和的直接输入。



### 2.1.4 权重约束

论文假设：



$$\mu_i(\theta(t))\ge 0,\quad i\in S,\qquad \sum_{i=1}^{s}\mu_i(\theta(t))>0,\ \forall t$$

因此有：



$$0\le h_i(\theta(t))\le 1,\quad i\in S,\qquad \sum_{i=1}^{s}h_i(\theta(t))=1$$

【原文明确】


复现时怎么用：数值实现时应检查 $\sum_i h_i=1$ 是否成立，这既是模型正确性的基础，也有助于排查 membership function 是否写错。



### 2.1.5 符号说明


| 符号 | 含义 | 标签 |
| --- | --- | --- |
| x(t)=[x1(t),…,xn(t)]T∈Rnx(t)=[x_1(t),\dots,x_n(t)]^T\in\mathbb R^nx(t)=[x1​(t),…,xn​(t)]T∈Rn | 系统状态向量 | 【原文明确】 |
| u(t)=[u1(t),…,um(t)]T∈Rmu(t)=[u_1(t),\dots,u_m(t)]^T\in\mathbb R^mu(t)=[u1​(t),…,um​(t)]T∈Rm | 控制输入向量 | 【原文明确】 |
| Ai∈Rn×nA_i\in\mathbb R^{n\times n}Ai​∈Rn×n | 第 iii 条规则的 drift matrix | 【原文明确】 |
| Bi∈Rn×mB_i\in\mathbb R^{n\times m}Bi​∈Rn×m | 第 iii 条规则的输入矩阵 | 【原文明确】 |
| θ(t)=[θ1(t),…,θb(t)]T\theta(t)=[\theta_1(t),\dots,\theta_b(t)]^Tθ(t)=[θ1​(t),…,θb​(t)]T | premise variables，论文假设其已知 | 【原文明确】 |
| MijM_{ij}Mij​ | 第 iii 条规则第 jjj 个前件的模糊集 | 【原文明确】 |
| sss | 模糊规则条数 | 【原文明确】 |
| bbb | 前件变量个数 | 【原文明确】 |


### 2.1.6 复现变量表


| 变量 | 在复现中的角色 | 标签 |
| --- | --- | --- |
| Ai,BiA_i,B_iAi​,Bi​ | 规则级系统矩阵输入 | 【原文明确】 |
| hi(θ(t))h_i(\theta(t))hi​(θ(t)) | 每步在线更新的模糊权重 | 【原文明确】 |
| x(t)x(t)x(t) | 被控对象状态 | 【原文明确】 |
| u(t)u(t)u(t) | 标称控制输入 | 【原文明确】 |
| uF(t)u_F(t)uF​(t) | 经过故障通道后的实际控制输入 | 【原文明确】 |
| xr(t)x_r(t)xr​(t) | 参考轨迹状态 | 【原文明确】 |
| e(t)e(t)e(t) | 跟踪误差 | 【原文明确】 |
| z(t)z(t)z(t) | 增广状态 | 【原文明确】 |






## 2.2 执行器故障模型


### 2.2.1 单执行器故障模型

论文定义第 $h$ 个 fault mode 下，第 $l$ 个执行器通道的故障模型为：



$$
u_l^h(t)=\alpha_l^h u_l(t)+\beta_l^h(t),\qquad l=1,\dots,m
\tag{2}
$$

【原文明确】


复现时怎么用：先计算标称控制 $u_l(t)$，再按这一公式逐通道注入故障。单输入系统中该式可直接退化为标量形式。



### 2.2.2 总体故障模型

论文将带故障的总体输入写成：



$$
u_F(t)=\alpha u(t)+\beta(t)
\tag{3}
$$

其中



$$
\alpha=\operatorname{diag}(\alpha_1^{h_1},\dots,\alpha_m^{h_m}),\qquad
\beta(t)=\operatorname{diag}(\beta_1^{h_1}(t),\dots,\beta_m^{h_m}(t))
$$

【原文明确】


复现时怎么用：这是系统真正接收的输入，必须在控制器输出 $u(t)$ 之后、系统积分之前执行。



### 2.2.3 四类故障模式


| 故障类型 | 条件 | 物理意义 | 数学形式 | 标签 |
| --- | --- | --- | --- | --- |
| Type 1 | αlh∈(0,1), βlh(t)=0\alpha_l^h\in(0,1),\ \beta_l^h(t)=0αlh​∈(0,1), βlh​(t)=0 | partial loss of effectiveness | ulh=αlhulu_l^h=\alpha_l^h u_lulh​=αlh​ul​ | 【原文明确】 |
| Type 2 | αlh=1, βlh(t)≠0\alpha_l^h=1,\ \beta_l^h(t)\neq 0αlh​=1, βlh​(t)=0 | bias fault | ulh=ul+βlh(t)u_l^h=u_l+\beta_l^h(t)ulh​=ul​+βlh​(t) | 【原文明确】 |
| Type 3 | αlh∈(0,1), βlh(t)≠0\alpha_l^h\in(0,1),\ \beta_l^h(t)\neq 0αlh​∈(0,1), βlh​(t)=0 | 效能损失与偏置同时发生 | ulh=αlhul+βlh(t)u_l^h=\alpha_l^h u_l+\beta_l^h(t)ulh​=αlh​ul​+βlh​(t) | 【原文明确】 |
| Type 4 | αlh=1, βlh(t)=0\alpha_l^h=1,\ \beta_l^h(t)=0αlh​=1, βlh​(t)=0 | fault-free mode | ulh=ulu_l^h=u_lulh​=ul​ | 【原文明确】 |

复现时怎么用：仿真前必须先确定故障类别，因为不同类型对应的 $\alpha$ 与 $\beta(t)$ 写法不同。



### 2.2.4 Assumption 1 与 Assumption 2 的实际含义

**Assumption 1**：论文假设在任意故障模式下，带执行器故障的 affine system 仍可控，且偏置故障有界：



$$\|\beta(t)\|\le \beta_b$$

其中 $\beta_b>0$。【原文明确】


复现时怎么用：这一假设主要服务稳定性证明，代码中无需显式写入“可控性证明”，但故障注入函数不应设计为明显发散的无界偏置。


**Assumption 2**：论文假设故障来自 stuck 或 outage fault 类型的执行器，且始终至少保留一个执行器能够完成期望控制；不同 fault modes 可以在跟踪过程中同时发生。【原文明确】


复现时怎么用：工程上意味着不要把所有通道同时完全失效到不可控，否则论文理论前提不成立。



### 2.2.5 两个例子使用的故障类型


| 例子 | 故障设置 | 对应类型 | 标签 |
| --- | --- | --- | --- |
| Example 1 | α=0.8, β(t)≠0\alpha=0.8,\ \beta(t)\neq 0α=0.8, β(t)=0，效能损失与偏置同时发生 | Type 3 | 【原文明确】 |
| Example 2 | α=0.6, β(t)≠0\alpha=0.6,\ \beta(t)\neq 0α=0.6, β(t)=0，40% loss of effectiveness 与 bias 同时发生 | Type 3 | 【原文明确】 |






## 2.3 参考轨迹与 tracking 目标


### 2.3.1 参考轨迹动力学

论文将 desired reference trajectory 由 command generator 生成，形式为：



$$
\dot x_r(t)=F x_r(t)
\tag{4}
$$

其中 $x_r(t)\in\mathbb R^n$，$F\in\mathbb R^{n\times n}$。【原文明确】


复现时怎么用：需要将参考轨迹作为一个独立动态系统与被控对象同步推进，而不是只给一个常值参考。



### 2.3.2 误差定义


$$e(t)=x(t)-x_r(t)$$

【原文明确】


复现时怎么用：后续所有 tracking 目标、增广系统构造与误差曲线绘制都基于这一变量。



### 2.3.3 tracking control 目标

论文目标是：在执行器故障存在的情况下，设计控制律使 fuzzy system 跟踪期望参考轨迹，并保证 tracking error 最终趋于零。【原文明确】


复现时怎么用：最终复现是否成功，不仅要看系统是否稳定，还要看 $e(t)$ 是否在故障注入后重新收敛到零附近。



### 2.3.4 标准 steady-state + feedback 方案为什么不适用

论文回顾标准 optimal tracking 解法时给出如下形式：



$$
\dot x_r(t)=A_i x_r(t)+B_i u_r(t),\qquad \forall i\in S
\tag{5}
$$

并将控制写为 steady-state 部分与反馈部分之和。若 $B_i$ 满足相应可逆条件，则：



$$u_r(t)=B_i^+\big[F x_r(t)-A_i x_r(t)\big]$$

并通过反馈项最小化



$$
J(x(t))=\int_t^\infty \left[Q(e(\tau))+u_d^T(\tau)R u_d(\tau)\right]d\tau
\tag{6}
$$

【原文明确】


复现时怎么用：这部分不是本文最终算法，而是说明为什么不能直接采用传统 tracking 解法。对复现者而言，重点是不要把本文误写成 “先求 $u_r$，再叠加 $u_d$” 的结构。


论文明确指出，标准解法依赖以下苛刻条件：系统动态完全已知、矩阵 $B_i$ 具有合适逆或伪逆、系统无故障、参考轨迹可按规则级动态一致表示。这些条件在本文的 fuzzy + actuator faults + partially unknown 场景下不成立，因此必须引入**增广系统**，把 tracking 问题改写成 stabilizing problem。【原文明确】


复现时怎么用：增广系统不是数学上的装饰，而是本文整个算法成立的基础。没有这一步，就无法正确连接 IRL、Lyapunov 分析与故障容错控制。




# 3. 核心算法原理拆解


## 3.1 增广跟踪系统构造


### 3.1.1 从误差定义开始


$$e(t)=x(t)-x_r(t)$$

【原文明确】


复现时用途：定义误差变量，所有 tracking 成败最终都看 $e(t)$ 的演化。



### 3.1.2 写出误差动态

由总体模糊系统与参考动态可得：



$$
\dot e(t)=
\left\{
\sum_{i=1}^{s}h_i(\theta(t))\left[A_i x(t)+B_i u_F(t)\right]
\right\}
-Fx_r(t)
$$

【原文明确】


复现时用途：这一步把 plant 与 reference 串在一起，是增广系统推导的起点。


进一步整理为：



$$
\dot e(t)=
\sum_{i=1}^{s}h_i(\theta(t))
\left[A_i x(t)-F x_r(t)+B_i u_F(t)\right]
$$

【原文明确】


复现时用途：这一步是中间代数整理，便于引入 $e(t)=x(t)-x_r(t)$。


再加减 $A_i x_r(t)$：



$$
\dot e(t)=
\sum_{i=1}^{s}h_i(\theta(t))
\left[
A_i x(t)-A_i x_r(t)+A_i x_r(t)-F x_r(t)+B_i u_F(t)
\right]
$$

【原文明确】


复现时用途：这是把误差项与参考项分离开的关键步骤。


最终得到：



$$
\dot e(t)=
\sum_{i=1}^{s}h_i(\theta(t))
\left[
A_i e(t)+(A_i-F)x_r(t)+B_i u_F(t)
\right]
\tag{7}
$$

【原文明确】


复现时用途：这一式可以直接作为代码中的误差动态，也可以继续用于构造增广状态系统。



### 3.1.3 定义增广状态


$$z^T(t)=\big[e^T(t),\ x_r^T(t)\big]$$

【原文明确】


复现时用途：程序中通常将状态从 $x$ 扩成 $z$，这样 tracking 与 reference dynamics 可以统一写成一个闭环系统。



### 3.1.4 规则级增广系统

论文给出的规则级增广系统为：



$$
\text{Plant Rule } i:
\quad
\dot z(t)=
\begin{bmatrix}
A_i & A_i-F\\
0 & F
\end{bmatrix}z(t)
+
\begin{bmatrix}
B_i\\
0
\end{bmatrix}u_F(t)
$$

【原文明确】


复现时用途：这一式定义了每条规则对应的增广矩阵 $\bar A_i,\bar B_i$，后续控制律与稳定性分析全部建立在它上面。



### 3.1.5 增广矩阵定义


$$
\bar A_i=
\begin{bmatrix}
A_i & A_i-F\\
0 & F
\end{bmatrix},
\qquad
\bar B_i=
\begin{bmatrix}
B_i\\
0
\end{bmatrix}
$$

【原文明确】


复现时用途：代码实现中建议将这一构造封装成独立函数，输入 $A_i,B_i,F$，输出 $\bar A_i,\bar B_i$。



### 3.1.6 总体增广系统

论文将总体增广系统写为：



$$
\dot z(t)=
\sum_{i=1}^{s}h_i(\theta(t))
\left[\bar A_i z(t)+\bar B_i u_F(t)\right]
=
\bar A z(t)+\bar B u_F(t)
\tag{8}
$$

其中



$$
\bar A=\sum_{i=1}^{s}h_i(\theta(t))\bar A_i
=
\sum_{i=1}^{s}h_i(\theta(t))
\begin{bmatrix}
A_i & A_i-F\\
0 & F
\end{bmatrix}
$$

复现时怎么用：每个时间步实时根据 $h_i$ 聚合 $\bar A$。



$$
\bar B=\sum_{i=1}^{s}h_i(\theta(t))\bar B_i
=
\sum_{i=1}^{s}h_i(\theta(t))
\begin{bmatrix}
B_i\\
0
\end{bmatrix}
$$

复现时怎么用：每个时间步实时根据 $h_i$ 聚合 $\bar B$，并用它与 $u_F(t)$ 共同推进增广状态。



### 3.1.7 为什么该构造把 tracking 变成 stabilizing problem

论文明确指出：通过构造 fuzzy-augmented tracking system，tracking control problem 成功转化为 stabilizing control scheme design。【原文明确】

其含义是：原问题要逼近时变参考 $x_r(t)$，而增广后只需让误差分量 $e(t)$ 在闭环下收敛到零，即可完成 tracking。【推断】


复现时用途：理解这一点非常关键。后续控制器实际上是在稳定增广系统，而不是直接对原状态 $x(t)$ 做静态 setpoint regulation。




## 3.2 模糊控制律与性能指标


### 3.2.1 单规则控制器

论文定义规则级控制为：



$$u_i(t)=K_i(t)z(t)$$

【原文明确】


复现时怎么用：程序中通常先对每条规则计算 $K_i(t)$，然后再做模糊加权合成得到总体控制。



### 3.2.2 单规则性能指标


$$
J_i(z(t))=
\int_t^\infty e^{-\gamma(\tau-t)}
\left[
z^T(\tau)\bar Q z(\tau)+u_i^T(\tau)R u_i(\tau)
\right]d\tau
\tag{9}
$$

其中



$$
\bar Q=
\begin{bmatrix}
Q&0\\
0&0
\end{bmatrix},\qquad Q>0,\qquad R=R^T>0
$$

【原文明确】


复现时怎么用：规则级指标用于构造规则级 Lyapunov/critic 矩阵 $\bar P_i$，对应 Algorithm 2 的 Step 1。注意增广代价只惩罚误差分量，不直接惩罚参考轨迹分量。



### 3.2.3 整体控制器


$$
u(t)=\sum_{i=1}^{s}h_i(\theta(t))K_i(t)z(t)=K z(t)
\tag{10}
$$

【原文明确】


复现时怎么用：这是控制器实际输出的标称控制量，之后还需经过故障注入公式得到 $u_F(t)$。



### 3.2.4 整体性能指标


$$
J(z(t))=
\int_t^\infty e^{-\gamma(\tau-t)}
\left[
z^T(\tau)\bar Q z(\tau)+u^T(\tau)Ru(\tau)
\right]d\tau
$$

进一步写成：



$$
J(z(t))=
\int_t^\infty e^{-\gamma(\tau-t)}
z^T(\tau)\left(\bar Q+K^TRK\right)z(\tau)\,d\tau
\tag{11}
$$

【原文明确】


复现时怎么用：这是整体闭环性能指标。Example 2 与 LMI 基线比较性能时，论文明确使用的是这一 overall performance index。



### 3.2.5 $Q$、$R$、$\gamma$ 的作用


| 参数 | 作用 | 标签 |
| --- | --- | --- |
| QQQ | 惩罚误差状态，决定系统更重视跟踪精度还是容忍偏差 | 前半句【原文明确】；后半句【推断】 |
| RRR | 惩罚控制输入大小，控制过大时会增加代价 | 前半句【原文明确】；后半句【推断】 |
| γ\gammaγ | 折扣因子，使无限时域性能指标有限，并改变远期误差与控制代价的权重 | 前半句【原文明确】；后半句【推断】 |

复现时怎么用：这三个参数直接影响误差曲线形状、控制输入幅值、以及性能指标曲线。通常应优先核对 $Q,R,\gamma$，因为它们对结果最敏感。



### 3.2.6 规则级与整体级必须区分

论文在 Remark 2 中明确指出：



$$J(z(t))\neq \sum_{i=1}^{s}h_i(\theta(t))J_i(z(t))$$

【原文明确】


若简单对规则级指标加权，会得到：



$$
\bar J(z(t))
=
\sum_{i=1}^{s}h_i(\theta(t))J_i(z(t))
=
\int_t^\infty e^{-\gamma(\tau-t)}
z^T(\tau)
\left(
\bar Q+\sum_{i=1}^{s}h_i(\theta(t))K_i^T R K_i
\right)
z(\tau)d\tau
\tag{12}
$$

【原文明确】


复现时怎么用：不要把规则级 cost 的模糊求和误写成整体 cost。整体 cost 用的是 $u(t)$ 本身，即 $K^TRK$；规则级 cost 用的是单规则 $u_i(t)$。这一区分直接影响性能计算是否与论文一致。




## 3.3 标准 Policy Iteration 到本文方法的过渡


### 3.3.1 nominal system

论文先回顾标准 PI 所用的 nominal closed-loop system：



$$
\dot x(t)=Ax(t)+Bu(t),\qquad u(t)=Kx(t)
\tag{20}
$$

【原文明确】


复现时怎么用：这部分不是本文最终控制器，而是说明本文算法从标准 PI 发展而来。



### 3.3.2 nominal performance index


$$
J(x(t))=
\int_t^\infty
x^T(\tau)\left(Q+K^TRK\right)x(\tau)\,d\tau
=
\int_t^\infty x^T(\tau)P(Q,K)x(\tau)\,d\tau
\tag{21}
$$

并参数化为：



$$J(x(t))=x^T(t)P x(t)$$

【原文明确】


复现时怎么用：这里的 $P$ 是标准 PI 下的 cost/Lyapunov 矩阵，与本文增广系统中的 $\bar P,\bar P_i$ 结构类似，但场景更简单。



### 3.3.3 ARE


$$
(A+BK)^T P+P(A+BK)=-P(Q,K)
\tag{22}
$$

并有：



$$K=-R^{-1}B^T P$$

【原文明确】


复现时怎么用：这是标准 PI 的核心关系。本文方法不直接在单一 nominal system 上用它，而是在 fuzzy augmented setting 下改造出规则级求解结构。



### 3.3.4 Algorithm 1 的两步

**Step 1: Policy Evaluation**



$$
(A+BK^{(j)})^T P^{(j)} + P^{(j)}(A+BK^{(j)})
=
-P(Q,K^{(j)})
\tag{23}
$$

复现时怎么用：给定当前 $K^{(j)}$，求出对应的 $P^{(j)}$。


**Step 2: Policy Improvement**



$$
K^{(j+1)}=-R^{-1}B^T P^{(j)}
\tag{24}
$$

复现时怎么用：用 $P^{(j)}$ 反推更新后的控制增益 $K^{(j+1)}$。



### 3.3.5 标准 PI 的适用前提

论文明确指出，标准 PI 适用于**完全已知的 nominal system**，且在迭代过程中需要反复使用系统矩阵 $A,B$，同时要求系统不受未知干扰，系统动态在求解过程中不发生变化。【原文明确】


复现时怎么用：这意味着标准 PI 不能直接套在“部分未知 + 执行器故障 + fuzzy tracking”问题上。



### 3.3.6 为什么它不能直接处理本文问题

原因包括：



1. 本文存在执行器故障，实际输入不是 $u(t)$ 而是 $u_F(t)$；【原文明确】
2. 本文允许部分系统矩阵未知，标准 PI 的完整模型依赖不满足；【原文明确】
3. 本文目标是 tracking，不是单一固定点 stabilization；【原文明确】
4. 本文系统是模糊加权的增广系统，不是单一固定 $A,B$ 的 nominal plant。【推断】


复现时怎么用：不要尝试先对原始单一系统直接做普通 PI，再把结果“硬套”到论文场景，这样通常无法复现论文结构。



### 3.3.7 小结：本文到底改了什么


| 对比点 | 标准 PI | 本文方法 |
| --- | --- | --- |
| 系统类型 | 完全已知 nominal linear system | T-S fuzzy augmented tracking system with actuator faults |
| 控制目标 | stabilization / optimal control | fault-tolerant tracking |
| 是否处理故障 | 否 | 是 |
| 是否允许部分未知 | 否 | 是 |
| 是否在线 | 通常迭代求解，场景较理想 | 论文强调 online / real-time |
| 控制结构 | 单一 KKK | 模糊规则级 KiK_iKi​ + 总体加权合成 |
| 附加自适应项 | 无 | 有 E^i,δ(t),ηi\hat E_i,\delta(t),\eta_iE^i​,δ(t),ηi​ 等 |

【前五项原文明确】；“单一 $K$ vs 规则级 $K_i$”【原文明确】；表格为整理表达【推断】。




## 3.4 自适应 fuzzy IRL fault-tolerant 算法


## 版本A：原论文数学版


### 3.4.A.1 自适应控制律

论文在规则 $i$ 下提出自适应 fault-tolerant 控制律：



$$
u_i(t)=-
\frac{\hat E_i^2}{H_i\hat E_i+\delta(t)}
R^{-1}\bar B_i^T\bar P_i z(t)
\tag{25}
$$

其中



$$H_i=\left\|\bar B_i^T\bar P_i z(t)\right\|$$

【原文明确】


复现时怎么用：每个时间步、每条规则都要根据当前 $z(t)$ 计算 $H_i$，再代入 $\hat E_i$ 与 $\delta(t)$ 求出规则级控制。



### 3.4.A.2 参数函数 $\delta(t)$ 的条件


$$\delta(t)\in \mathbb R^+$$

且要求其为正、uniform continuous、bounded，并满足：



$$
\lim_{t\to +\infty}\int_0^t \delta(\tau)\,d\tau\le \delta_b <+\infty
\tag{26}
$$

【原文明确】


复现时怎么用：$\delta(t)$ 同时出现在控制律分母与自适应更新律中。实现时必须保证 $\delta(t)$ 为正且积分有界，否则稳定性前提不满足。



### 3.4.A.3 自适应更新律


$$
\dot{\hat E}_i=
2h_i(\theta(t))
\left(
-\lambda_i\delta(t)\hat E_i
+
\lambda_i\eta_i\left\|\bar B_i^T\bar P_i z(t)\right\|
\right)
\tag{27}
$$

论文同时写出：



$$E_i=\hat E_i-\tilde E_i,\qquad \lambda_i>0$$

【原文明确】


复现时怎么用：$\hat E_i$ 是需要在线积分更新的自适应量。建议在仿真主循环中与系统状态同步推进。



### 3.4.A.4 $\eta_i$ 相关不等式

若 $\bar P,\bar P_i>0$、$\bar P\bar P_i=\bar P_i\bar P$，且故障参数矩阵 $\alpha>0$ 为对角矩阵，则存在常数 $\eta_i$ 使得：



$$
2\alpha z^T(t)\bar P\bar B R^{-1}\bar B_i^T\bar P_i z(t)
\ge
\eta_i\left\|\bar B_i^T\bar P_i z(t)\right\|^2
\tag{28}
$$

【原文明确】


复现时怎么用：该不等式主要用于稳定性证明。实际数值仿真中，Example 1 与 Example 2 直接给定 $\eta_1,\eta_2$。



### 3.4.A.5 Algorithm 2 初始化

论文算法框给出的初始化包括：



- 选择系统 (8) 的 admissible feedback control $u_i(0)$；
- 选择初始 parameter matrices $\bar P_i$；
- 选择初始 parameter $\hat E_i$，$i\in S$；
- 取足够小的常数 $T>0$；
- 沿时间推进带故障的 fuzzy tracking system。


【原文明确】


复现时怎么用：这些量必须在代码启动前初始化，但论文**未给出** $u_i(0)$、$\bar P_i(0)$、$\hat E_i(0)$、$T$ 的具体数值。【未说明】



### 3.4.A.6 Algorithm 2 Step 1


$$
J_i(z(t-T))
=
\int_{t-T}^{t}
e^{-\gamma(\tau-t+T)}
\left[
z^T(\tau)\bar Q z(\tau)+u_i^T(\tau)Ru_i(\tau)
\right]d\tau
+
e^{-\gamma T}J_i(z(t))
\tag{29}
$$

【原文明确】


复现时怎么用：这一式是 Step 1 的核心，作用是把时间窗上的积分型 cost 与规则级 Lyapunov/critic 结构联系起来。论文未给出离散化与数值求解细节。【未说明】



### 3.4.A.7 Algorithm 2 Step 2

论文将规则级控制写成：



$$
u_i(t)=K_i(t)z(t)
\tag{30}
$$

并定义：



$$
K_i(t)= -L_i R^{-1}\bar B_i^T\bar P_i,
\qquad
L_i=\frac{\hat E_i^2}{H_i\hat E_i+\delta(t)}
$$

【原文明确】


复现时怎么用：实际编程时，一般先算 $H_i$，再算 $L_i$，再更新 $K_i$，最后得到 $u_i$。



### 3.4.A.8 最终整体控制器


$$
u(t)=\sum_{i=1}^{s}h_i(\theta(t))K_i(t)z(t)=Kz(t)
\tag{31}
$$

【原文明确】


复现时怎么用：这是控制器最终输出，随后还要通过 $u_F(t)=\alpha u(t)+\beta(t)$ 注入故障。




## 版本B：人类易读流程版


1. 先根据原系统与参考轨迹构造增广状态 $z=[e;x_r]$ 以及规则级增广矩阵 $\bar A_i,\bar B_i$。【原文明确】
2. 选择 $Q,R,\gamma,\lambda_i,\eta_i,\delta(t)$ 等参数，并准备故障注入形式 $\alpha,\beta(t)$。【原文明确】
3. 给定初始 admissible 控制、初始 $\bar P_i$、初始 $\hat E_i$ 和小时间窗 $T$。【原文明确，但具体值未说明】
4. 在仿真循环中先根据当前 premise variables 计算 $h_i(\theta(t))$。【原文明确】
5. 同步推进参考轨迹 $x_r(t)$，并由 $e=x-x_r$ 构造增广状态 $z(t)$。【原文明确】
6. 对每条规则 $i$：
  - 用 Step 1 的积分关系处理 $J_i$ 与 $\bar P_i$；【原文明确，但数值细节未说明】
  - 计算 $H_i=\|\bar B_i^T\bar P_i z\|$；【原文明确】
  - 更新 $\hat E_i$；【原文明确】
  - 由 $L_i$ 计算 $K_i$ 与 $u_i$。【原文明确】
7. 将各规则控制按 $h_i$ 加权合成总体控制 $u(t)$。【原文明确】
8. 经故障模型得到 $u_F(t)$，再推进带故障的增广系统。【原文明确】
9. 保存 $e(t)$、$\hat E_i(t)$、$\bar P_i(t)$、性能指标等用于画图与对照论文结果。【推断】







## 版本C：伪代码版


```python
# Inputs
#   rule_matrices: {A_i, B_i}
#   reference_model: F or explicit xr(t)
#   cost_params: Q, R, gamma
#   adaptive_params: lambda_i, eta_i, delta(t)
#   fault_params: alpha, beta(t), fault_time
#   initial_conditions: x0, xr0, z0
#   algorithm_init: Pbar_i(0), Ehat_i(0), admissible_u_i(0), small_T
# Outputs
#   state trajectories, error trajectories, Ehat_i trajectories,
#   Pbar_i trajectories, performance curves

initialize x, xr, e, z
initialize Pbar_i
initialize Ehat_i
initialize admissible controller u_i(0)
set simulation time grid

for each time step t_k:

    # 1) compute membership weights
    h_i = membership_function(theta(t_k))

    # 2) update reference
    xr_dot = F @ xr   # or use explicit xr(t) if example gives closed form
    xr = integrate(xr_dot)

    # 3) form error and augmented state
    e = x - xr
    z = concat(e, xr)

    # 4) rule-wise update
    for i in rules:

        # Step 1: handle cost/Lyapunov relation over [t_k-T, t_k]
        # paper gives Eq. (29), but exact discrete solver is NOT specified
        Pbar_i = update_or_estimate_Pbar_i_via_eq29(...)

        # compute Hi
        Hi = norm(Bbar_i.T @ Pbar_i @ z)

        # adaptive update
        Ehat_i_dot = 2 * h_i * (-lambda_i * delta(t_k) * Ehat_i
                                + lambda_i * eta_i * Hi)
        Ehat_i = integrate(Ehat_i_dot)

        # controller update
        Li = Ehat_i**2 / (Hi * Ehat_i + delta(t_k))
        Ki = -Li * inv(R) @ Bbar_i.T @ Pbar_i

        # rule-level control
        u_i = Ki @ z

    # 5) synthesize overall control
    u = sum(h_i * u_i for i in rules)

    # 6) inject actuator fault
    if t_k >= fault_time:
        uF = alpha * u + beta(t_k)
    else:
        uF = u

    # 7) propagate augmented / original system
    x_dot = sum(h_i * (A_i @ x + B_i @ uF) for i in rules)
    x = integrate(x_dot)

    # 8) log variables
    save(x, xr, e, z, u, uF, Ehat_i, Pbar_i)

postprocess:
    plot tracking errors
    plot Pbar_i entries
    compute overall performance index if needed
```

说明：`update_or_estimate_Pbar_i_via_eq29(...)` 是论文实现中最不透明的部分。论文只给出数学关系，没有给出离散化、回归形式、数值优化方法或采样策略。【未说明】




# 4. 稳定性结论与复现者需要知道的证明摘要


## 4.1 证明结构


### 4.1.1 Theorem 1 的作用

论文证明：在增广性能指标设计下，整体性能指标与规则级性能指标都可以写成二次型积分：



$$
J(z(t))=
\int_t^\infty z^T(\tau)\bar P(Q,K)z(\tau)\,d\tau
$$


$$
J_i(z(t))=
\int_t^\infty z^T(\tau)\bar P_i(Q,K_i)z(\tau)\,d\tau
\tag{18}
$$

且 $\bar P(Q,K)$、$\bar P_i(Q,K_i)$ 为正定常矩阵。【原文明确】


复现时怎么用：这为后续把 cost 视作 Lyapunov 函数提供基础，也解释了为什么需要追踪 $\bar P_i$ 的收敛。



### 4.1.2 Lemma 1 与 Lemma 2 的作用

Lemma 1 与 Lemma 2 用于建立若干正定矩阵乘积与不等式性质，进一步支撑 $\eta_i$ 相关下界的存在性。【原文明确】


复现时怎么用：这两条主要用于理论证明，代码中通常不需逐字实现，但不能违反其背后的正定性前提。



### 4.1.3 Lemma 3 的作用

Lemma 3 指出：对每条规则 $i$，求解 Algorithm 2 的 Step 1 与求解如下 Lyapunov 方程等价：



$$
(\bar A_i+\bar B_iK_i)^T\bar P_i+\bar P_i(\bar A_i+\bar B_iK_i)
=
-\bar P_i(Q,K_i)
\tag{32}
$$

【原文明确】


复现时怎么用：它说明 Step 1 并非孤立公式，而是规则级 Lyapunov/critic 更新的数学基础。



### 4.1.4 Lyapunov 函数

论文在 Theorem 2 中选择：



$$L(t)=J(z(t))+\frac12\sum_{i=1}^{s}\lambda_i^{-1}\tilde E_i^2(t)$$

【原文明确】


复现时怎么用：这表明系统稳定性依赖两部分：整体性能函数 $J(z)$ 与自适应参数估计误差 $\tilde E_i$。程序里无需直接构造 $L(t)$ 才能运行，但理解它有助于调参与诊断。




## 4.2 核心结论


### 4.2.1 tracking error 为什么最终收敛到 0

论文最终得到：



$$
\lim_{t\to+\infty} e(t)=0
\tag{36}
$$

【原文明确】


其证明核心是先将 $\dot L(t)$ 压到如下形式：



$$
\dot L(t)\le -\sigma_{\min}(\bar P^\wedge)\|e(t)\|^2+\varrho\delta(t)
\tag{40}
$$

再利用 $\int_0^t \delta(\tau)d\tau$ 有界与 Barbalat 引理推出 $\|e(t)\|\to 0$。【原文明确】


复现时怎么用：复现结果验证时，重点是观察故障发生后误差是否重新收敛，而不是仅仅检查短时间内是否未发散。



### 4.2.2 自适应参数与 $\delta(t)$ 的作用


- $\hat E_i$ 用于对抗 actuator faults 引入的未知影响。【原文明确】
- $\delta(t)$ 出现在控制律分母与更新律中，同时其积分有界性进入稳定性证明。【原文明确】
- $\eta_i$ 则用于控制故障相关交叉项的不等式界。【原文明确】


复现时怎么用：$\delta(t)$、$\hat E_i$ 与 $\eta_i$ 不是装饰参数，而是故障容错补偿和理论稳定性的关键桥梁。



### 4.2.3 uniform boundedness 与渐近收敛的关系

论文给出的结论包括两层：一是 tracking error dynamics uniformly bounded；二是 tracking error asymptotically converges to zero。【原文明确】


复现时怎么用：仿真中若误差有界但长期不回零，只能说明部分行为接近“bounded”，不能算完整复现论文结论。




## 4.3 对复现的意义


### 4.3.1 必须在代码里体现的式子


- 带故障的输入公式 $u_F=\alpha u+\beta(t)$；
- 增广系统 $\dot z=\bar A z+\bar B u_F$；
- 规则级控制更新 $u_i=K_i z$；
- 自适应更新律 $\dot{\hat E}_i$；
- membership 权重 $h_i(\theta(t))$；
- Step 1 对 $\bar P_i$ 的处理结构。


其中前五项【原文明确】，最后一项【原文明确但数值细节未说明】。



### 4.3.2 理论保证但不必逐字写进代码的内容


- Lemma 1 与 Lemma 2 的证明细节；
- Theorem 1 证明中对 $\bar P(Q,K)$ 的积分重写过程；
- Theorem 2 的完整不等式链。


【原文明确】


复现时怎么用：这些内容主要用于确认算法设计合法，不必逐句翻译成程序。



### 4.3.3 调参数时不能违背的条件


| 条件 | 标签 | 说明 |
| --- | --- | --- |
| δ(t)>0\delta(t)>0δ(t)>0 且积分有界 | 【原文明确】 | 不可随意改成非正或明显发散函数 |
| Q>0, R>0Q>0,\ R>0Q>0, R>0 | 【原文明确】 | 代价函数正定前提 |
| Pˉi\bar P_iPˉi​ 应收敛为正定矩阵 | 【原文明确】 | 论文结果均如此 |
| 故障注入应保持与论文同类场景一致 | 【原文明确】 | 否则图像不可比 |
| 至少保留可控能力 | 【原文明确】 | 不应设置到完全不可控 |



# 5. Example 1 复现文档


## 5.1 被控对象与原始模型

Example 1 研究对象是**单连杆机械臂系统**。【原文明确】


其动力学方程为：



$$
\ddot\vartheta(t)=
-\frac{MgL}{J}\sin(\vartheta(t))
-\frac{D(t)}{J}\dot\vartheta(t)
+\frac{1}{J}u(t)
\tag{46}
$$

【原文明确】


复现时怎么用：这是非线性原始对象，随后论文通过模糊建模将其转写为两条 T-S 规则。


状态定义为：



$$x_1(t)=\vartheta(t),\qquad x_2(t)=\dot\vartheta(t)$$


$$
x(t)=\begin{bmatrix}x_1(t)\\x_2(t)\end{bmatrix}
$$

【原文明确】


复现时怎么用：代码中应把 $x_1$ 当作角位置，$x_2$ 当作角速度。【变量物理意义为推断】


参数数值如下：



| 参数 | 含义 | 数值 | 标签 |
| --- | --- | --- | --- |
| MMM | payload 质量 | 1 kg1\text{ kg}1 kg | 【原文明确】 |
| JJJ | 转动惯量 | 2 m⋅kg⋅s22\ \text{m}\cdot\text{kg}\cdot\text{s}^22 m⋅kg⋅s2 | 【原文明确】 |
| ggg | 重力加速度 | 9.81 N/kg9.81\ \text{N/kg}9.81 N/kg | 【原文明确】 |
| LLL | 连杆长度 | 0.5 m0.5\text{ m}0.5 m | 【原文明确】 |
| DDD | 粘性摩擦系数 | 设 D(t)=D=2D(t)=D=2D(t)=D=2 | 【原文明确】 |






## 5.2 模糊建模


### 5.2.1 非线性项模糊分解

在条件



$$-179.4270^\circ<\vartheta(t)<179.4270^\circ$$

下，论文将非线性项写为：



$$
\sin(x_1(t))=
h_1(x_1(t))\,x_1(t)+h_2(x_1(t))\,\upsilon x_1(t)
\tag{47}
$$

【原文明确】


复现时怎么用：这是从单一非线性系统转成两条模糊规则的核心等式，不能用近似替代，否则与论文模型不一致。



### 5.2.2 隶属函数


$$
h_1(x_1(t))=
\begin{cases}
\dfrac{\sin(x_1(t))-\upsilon x_1(t)}{x_1(t)(1-\upsilon)}, & x_1(t)\neq 0\\[6pt]
1, & x_1(t)=0
\end{cases}
\tag{48a}
$$

【原文明确】


复现时怎么用：实现时要特别处理 $x_1=0$ 的分段条件，避免出现除零。



$$
h_2(x_1(t))=
\begin{cases}
\dfrac{x_1(t)-\sin(x_1(t))}{x_1(t)(1-\upsilon)}, & x_1(t)\neq 0\\[6pt]
0, & x_1(t)=0
\end{cases}
\tag{48b}
$$

【原文明确】


复现时怎么用：与 $h_1$ 配对实现，并验证 $h_1+h_2=1$。



### 5.2.3 $\upsilon$ 取值


$$\upsilon=\frac{10^{-2}}{\pi}$$

【原文明确】


复现时怎么用：这是 Example 1 极容易漏掉的常数，若写错会直接改变 $A_2$ 和 $h_i$ 行为。



### 5.2.4 规则 1 / 规则 2


- Rule 1：IF $x_1(t)$ is “about 0 rad,” THEN $\dot x=A_1x+B_1u$
- Rule 2：IF $x_1(t)$ is “about $\pi$ rad or $-\pi$ rad,” THEN $\dot x=A_2x+B_2u$


【原文明确】



### 5.2.5 $A_1,A_2,B_1,B_2$


$$
A_1=
\begin{bmatrix}
0&1\\
-\dfrac{MgL}{J}&-\dfrac{D}{J}
\end{bmatrix},
\qquad
A_2=
\begin{bmatrix}
0&1\\
-\dfrac{\upsilon MgL}{J}&-\dfrac{D}{J}
\end{bmatrix}
$$

【原文明确】


复现时怎么用：先代入参数数值，再作为两条规则的局部系统矩阵。



$$
B_1=B_2=
\begin{bmatrix}
0\\
1/J
\end{bmatrix}
$$

【原文明确】


复现时怎么用：Example 1 为单输入系统，$\bar B_i$ 最终应为 $4\times 1$ 向量。




## 5.3 参考轨迹与增广状态

参考轨迹写为：



$$
x_{r1}(t)=e^{-0.1t}\sin t,\qquad
x_{r2}(t)=e^{-0.1t}\cos t
\tag{45}
$$

【原文明确】


复现时怎么用：直接按显式表达式生成，或等价地使用参考模型矩阵 $F$ 积分。


初始参考状态：



$$
x_r(0)=\begin{bmatrix}1\\-1\end{bmatrix}
$$

【原文明确】


复现时怎么用：初始化参考系统，不能仅通过轨迹公式忽略初值一致性检查。


由 (45) 可推出



$$
\dot x_r=F x_r,\qquad
F=
\begin{bmatrix}
-0.1&1\\
-1&-0.1
\end{bmatrix}
$$

【推断】


复现时怎么用：若采用状态空间形式实现参考轨迹，则应使用该 $F$。论文未显式给出，需要自行推导。


增广状态定义为：



$$z(t)=\begin{bmatrix}e_1(t)&e_2(t)&x_{r1}(t)&x_{r2}(t)\end{bmatrix}^T$$

【原文明确】


复现时怎么用：Example 1 中 $z\in\mathbb R^4$，因此所有 $\bar A_i,\bar P_i$ 都是 $4\times 4$ 矩阵。【维度结论为推断】


初始增广状态：



$$z(0)=\begin{bmatrix}3&2&1&-1\end{bmatrix}^T$$

【原文明确】


复现时怎么用：这是 Example 1 初始条件，必须严格按论文设置。




## 5.4 仿真参数总表


| 参数 | 当前内容 | 参数作用 | 对结果敏感程度 | 标签 |
| --- | --- | --- | --- | --- |
| QQQ | [200020]\begin{bmatrix}20&0\\0&20\end{bmatrix}[200​020​] | 误差惩罚 | 高【推断】 | 【原文明确】 |
| RRR | 555 | 控制输入惩罚 | 高【推断】 | 【原文明确】 |
| γ\gammaγ | 0.60.60.6 | 折扣因子 | 高【推断】 | 【原文明确】 |
| λ1,λ2\lambda_1,\lambda_2λ1​,λ2​ | 5,55,55,5 | 自适应更新增益 | 中【推断】 | 【原文明确】 |
| η1,η2\eta_1,\eta_2η1​,η2​ | 0.1,0.10.1,0.10.1,0.1 | 故障相关不等式常数 | 中【推断】 | 【原文明确】 |
| δ(t)\delta(t)δ(t) | e−0.03te^{-0.03t}e−0.03t | 控制律分母与自适应更新中的调节函数 | 高【推断】 | 【原文明确】 |
| 故障发生时刻 | t=70 st=70\text{ s}t=70 s | 故障注入时间 | 高【推断】 | 【原文明确】 |
| 故障类型 | Type 3 | 效能损失与偏置同时发生 | 高【推断】 | 【原文明确】 |
| α\alphaα | 0.80.80.8 | 效能损失系数 | 高【推断】 | 【原文明确】 |
| β(t)\beta(t)β(t) | 0.5+5cos⁡(t/10−1)exp⁡(70−t)0.5+5\cos(t/10-1)\exp(70-t)0.5+5cos(t/10−1)exp(70−t) | 偏置故障输入 | 高【推断】 | 【原文明确】 |






## 5.5 仿真结果对应关系


### Fig. 1 看什么

Fig. 1 展示的是 tracking errors $e_1,e_2$ 的轨迹，重点观察在 $t=70$ 注入 Type 3 故障后，误差是否仍能快速回到零附近的小区域。【原文明确】


复现时怎么用：优先核对误差峰值位置、故障注入时刻附近的局部放大行为，以及故障后重新收敛的趋势。



### Fig. 2 看什么

Fig. 2 展示 $\bar P_1$ 与 $\bar P_2$ 矩阵元素随时间的演化过程，目标是观察参数矩阵是否收敛。【原文明确】


复现时怎么用：若误差曲线接近论文但 $\bar P_i$ 元素完全不收敛，则说明 Step 1 的实现可能仍不正确。



### $\bar P_1,\bar P_2$ 的最终值


$$
\bar P_1=
\begin{bmatrix}
1.2679 & 0.6739 & 0.4782 & 0.7748\\
0.6739 & 1.4973 & 0.3785 & 0.7009\\
0.4782 & 0.3785 & 1.0221 & 0.8801\\
0.7748 & 0.7009 & 0.8801 & 1.9387
\end{bmatrix}
$$

【原文明确】


复现时怎么用：可作为数值对照目标，用于判断 $\bar P_1$ 是否收敛到相近结果。



$$
\bar P_2=
\begin{bmatrix}
1.1637 & 0.7877 & 1.0533 & 0.4806\\
0.7877 & 1.0511 & 0.5300 & 0.5800\\
1.0533 & 0.5300 & 1.2400 & 0.6593\\
0.4806 & 0.5800 & 0.6593 & 1.0312
\end{bmatrix}
$$

【原文明确】


复现时怎么用：同样用于核对 Step 1 是否得到正定收敛结果。



### 论文如何解读这些结果

论文认为：尽管两类故障同时发生，tracking errors 仍快速收敛到零附近的小区域；同时 $\bar P_1,\bar P_2$ 收敛到正定矩阵，说明提出的 fuzzy fault-tolerant IRL tracking algorithm 有效。【原文明确】




## 5.6 Example 1 最小复现路径


1. 实现单连杆机械臂的原始非线性模型与两条 T-S 模糊规则。
2. 实现参考轨迹 $x_r(t)$ 与增广状态 $z(t)$。
3. 先在**无故障**条件下验证增广系统、membership function 与误差计算是否正确。
4. 接入 Algorithm 2 的规则级控制、自适应更新与 $\bar P_i$ 处理。
5. 在 $t=70$ 注入 $\alpha=0.8,\ \beta(t)=0.5+5\cos(t/10-1)e^{70-t}$ 的 Type 3 故障。
6. 最终对照 Fig. 1 的误差轨迹与 Fig. 2 的 $\bar P_i$ 收敛趋势判断是否成功。


【前四步为推断】；故障设置与结果对照目标【原文明确】。




## 5.7 Example 1 易错点总结


### 踩坑清单


1. **遗漏 $\upsilon=\frac{10^{-2}}{\pi}$**。这会直接改变 $A_2$ 与 membership function。
2. **把 $\beta(t)$ 抄错**。尤其是

  $$\beta(t)=0.5+5\cos(t/10-1)\exp(70-t)$$

  中的指数项与余弦相位非常容易出错。
3. **忘记 $z(0)=[3,2,1,-1]^T$**，只初始化 $x(0)$ 而忽略参考与误差的对应关系。
4. **把整体性能指标误写成规则级 cost 的加权和**。
5. **在 $x_1=0$ 处没有做分段处理**，导致 membership function 除零。
6. **先上故障再调算法**。工程上应先用无故障版本把增广系统和控制器逻辑跑通。


其中第 1–5 条依据论文与复现逻辑整理，第 6 条为工程建议。【前五条主要为推断】；相关参数本身【原文明确】。




# 6. Example 2 复现文档


## 6.1 被控对象与状态

Example 2 研究对象是 **F-16 pitch-rate control problem**。【原文明确】


论文定义：



- angle of attack：$\varpi$【符号统一为推断，语义为原文明确】
- pitch rate：$q$【原文明确】
- elevator deflection：$\delta_e$【原文明确】


参考轨迹写为：



$$
x_r(t)=
\begin{bmatrix}
\varpi_r(t)\\
q_r(t)\\
\delta_r(t)
\end{bmatrix}
=
\begin{bmatrix}
-e^{-0.2t}\\
e^{-0.2t}\\
-e^{-0.2t}
\end{bmatrix}
\tag{50}
$$

【原文明确】


复现时怎么用：可直接按显式表达式生成，也可用状态空间形式推进。


初始参考状态为：



$$x_r(0)=\begin{bmatrix}-2&2&-2\end{bmatrix}^T$$

【原文明确】


复现时怎么用：这是 Example 2 的参考系统初始条件。


由 (50) 可推得：



$$\dot x_r=F x_r,\qquad F=-0.2 I_3$$

【推断】


复现时怎么用：若采用线性参考模型实现，可直接使用这一矩阵。论文未显式写出。


增广状态定义为：



$$
z(t)=
\begin{bmatrix}
e_1(t)&e_2(t)&e_3(t)&\varpi_r(t)&q_r(t)&\delta_r(t)
\end{bmatrix}^T
$$

【原文明确】


复现时怎么用：Example 2 中 $z\in\mathbb R^6$，因此 $\bar A_i,\bar P_i\in\mathbb R^{6\times 6}$。后一维度结论为【推断】。




## 6.2 模糊规则与模型矩阵


### 6.2.1 模糊规则


- Rule 1：IF $\varpi(t)$ is “about 0 rad,” THEN $\dot z=\bar A_1 z+\bar B_1u$
- Rule 2：IF $\varpi(t)$ is “about \pi/4\text{ rad},” THEN $\dot z=\bar A_2 z+\bar B_2u$


【原文明确】


复现时怎么用：Example 2 只有两条规则，因此 membership function 只需实现 $h_1,h_2$ 两项。【规则数为推断】



### 6.2.2 $h_1(\varpi),h_2(\varpi)$


$$
h_1(\varpi)=
\left(
1-\frac{1}{1+\exp(6-16\varpi)}
\right)
\left(
\frac{1}{1+\exp(-6-16\varpi)}
\right)
$$


$$
h_2(\varpi)=1-h_1(\varpi)
\tag{51}
$$

【原文明确】


复现时怎么用：这一式 OCR 容易损坏，建议直接对照论文图页逐字符录入，并检查 $h_1+h_2=1$。



### 6.2.3 $\bar A_1,\bar B_1,\bar A_2,\bar B_2$


$$
\bar A_1=
\begin{bmatrix}
-1.01887 & 0.90506 & -0.00215 & -0.81887 & 0.90506 & -0.00215\\
0.82225 & -1.07741 & -0.17555 & 0.82225 & -0.87741 & -0.17555\\
0 & 0 & -20.20 & 0 & 0 & -20\\
0 & 0 & 0 & -0.20 & 0 & 0\\
0 & 0 & 0 & 0 & -0.20 & 0\\
0 & 0 & 0 & 0 & 0 & -0.20
\end{bmatrix}
$$

【原文明确】


复现时怎么用：这是 Example 2 的规则 1 增广动态矩阵，建议写入独立数据文件或常量模块，避免手抄错位。



$$
\bar B_1=
\begin{bmatrix}
0\\
0\\
0\\
20.20\\
0\\
0
\end{bmatrix}
$$

【原文明确】


复现时怎么用：需注意其位置与一般 $\bar B_i=[B_i;0]$ 的直觉可能不完全一致，应先按论文原文录入，再做一致性核查。【后一判断为推断】



$$
\bar A_2=
\begin{bmatrix}
-0.51232 & 1 & 0 & -0.31232 & 1 & 0\\
-0.49583 & -0.42381 & -0.00705 & -0.49583 & -0.22381 & -0.00705\\
0 & 0 & -20.20 & 0 & 0 & -20\\
0 & 0 & 0 & -0.20 & 0 & 0\\
0 & 0 & 0 & 0 & -0.20 & 0\\
0 & 0 & 0 & 0 & 0 & -0.20
\end{bmatrix}
$$

【原文明确】


复现时怎么用：这是 Example 2 的规则 2 增广动态矩阵。



$$
\bar B_2=
\begin{bmatrix}
0\\
0\\
0\\
20.20\\
0\\
0
\end{bmatrix}
$$

【原文明确】


复现时怎么用：与 $\bar B_1$ 相同。建议复现前先做维度与物理位置的一致性检查。




## 6.3 仿真参数总表


| 参数 | 当前内容 | 参数作用 | 敏感程度 | 标签 |
| --- | --- | --- | --- | --- |
| 随机初始状态条件 | ϖ(0),q(0),δe(0)∈(0,1)\varpi(0),q(0),\delta_e(0)\in(0,1)ϖ(0),q(0),δe​(0)∈(0,1) | 初始飞行状态 | 中【推断】 | 【原文明确】 |
| QQQ | [1001]\begin{bmatrix}1&0\\0&1\end{bmatrix}[10​01​] | 误差惩罚 | 高【推断】 | 【原文明确，但存在维度疑点】 |
| RRR | 111 | 控制惩罚 | 高【推断】 | 【原文明确】 |
| γ\gammaγ | 0.50.50.5 | 折扣因子 | 高【推断】 | 【原文明确】 |
| λ1,λ2\lambda_1,\lambda_2λ1​,λ2​ | 5,55,55,5 | 自适应更新增益 | 中【推断】 | 【原文明确】 |
| η1,η2\eta_1,\eta_2η1​,η2​ | 0.1,0.10.1,0.10.1,0.1 | 故障相关不等式常数 | 中【推断】 | 【原文明确】 |
| δ(t)\delta(t)δ(t) | e−0.03te^{-0.03t}e−0.03t | 分母调节与更新项 | 高【推断】 | 【原文明确】 |
| 故障发生时刻 | 40 s40\text{ s}40 s | 故障注入时间 | 高【推断】 | 【原文明确】 |
| 故障类型 | Type 3 | 40% loss of effectiveness + bias fault | 高【推断】 | 【原文明确】 |
| α\alphaα | 0.60.60.6 | 效能损失系数 | 高【推断】 | 【原文明确】 |
| β(t)\beta(t)β(t) | cos⁡(t/10)(tanh⁡(t−40)−1)\cos(t/10)\big(\tanh(t-40)-1\big)cos(t/10)(tanh(t−40)−1) | 偏置故障输入 | 高【推断】 | 【原文明确】 |

说明：Example 2 中 $Q$ 的打印维度与三维误差状态存在表面不一致，需在复现中单独核查。【推断】




## 6.4 对比实验


### 对比方法是什么

论文在 Example 2 中将所提方法与 **general LMI method** 进行比较。【原文明确】



### 是否使用相同参数

论文明确写出：比较在 **all the same parameters** 下进行。【原文明确】



### 比较的是什么

比较内容包括：



1. tracking error trajectories；【原文明确】
2. 故障发生后的鲁棒性与回零速度；【原文明确】
3. overall performance index / performance cost。【原文明确】



### Fig. 6(a)(b)(c) 各自对应什么


| 图号 | 含义 | 标签 |
| --- | --- | --- |
| Fig. 6(a) | our method 的 tracking error trajectories | 【原文明确】 |
| Fig. 6(b) | LMI method 的 tracking error trajectories | 【原文明确】 |
| Fig. 6(c) | 两种方法的 performance / cost 比较 | 【原文明确】 |


### 论文结论是什么

论文结论是：所提方法在不要求系统矩阵 $\bar A_i$ 全部信息的情况下，仍能在 30 s 内稳定系统；在 40 s 注入相同 actuator faults 后，所提方法的 tracking error 受冲击更小、回零更快，且性能代价更小。【原文明确】


复现时怎么用：若要完整复现 Example 2，不仅要跑出 proposed method 曲线，还需要实现一个与论文可比的 LMI 基线；但论文没有给出该 LMI 基线的具体方程与求解参数。【未说明】




## 6.5 仿真结果对应关系


### Fig. 4 看什么

Fig. 4 是带故障条件下 F-16 aircraft 的 3-D tracking trajectories，展示 $\varpi-q$、$q-\delta_e$、$\delta_e-\varpi$ 三个维度上的跟踪过程。【原文明确】


复现时怎么用：重点观察故障在 $t=40$ 注入后，三条轨迹是否仍继续贴近参考轨迹。



### Fig. 5 看什么

Fig. 5 展示 $\bar P_1$ 与 $\bar P_2$ 矩阵元素的时间演化。【原文明确】


复现时怎么用：和 Example 1 类似，用于核对规则级参数矩阵是否稳定收敛。



### 最终 $\bar P_1,\bar P_2$


$$
\bar P_1=
\begin{bmatrix}
1.1799 & 0.8899 & 0.4862 & 0.8837 & 0.5290 & 1.2232\\
0.8899 & 1.9304 & 0.5918 & 0.9342 & 1.0297 & 0.6916\\
0.4862 & 0.5918 & 1.7788 & 0.6131 & 0.6687 & 1.0000\\
0.8837 & 0.9342 & 0.6131 & 1.4607 & 1.1455 & 0.6621\\
0.5290 & 1.0297 & 0.6687 & 1.1455 & 1.7042 & 0.0903\\
1.2232 & 0.6916 & 1.0000 & 0.6621 & 0.0903 & 1.9025
\end{bmatrix}
$$

【原文明确】


复现时怎么用：核对规则 1 参数矩阵是否收敛到相近量级与结构。



$$
\bar P_2=
\begin{bmatrix}
1.6145 & 1.0326 & 0.8744 & 0.9810 & 0.5428 & 0.8705\\
1.0326 & 1.4910 & 0.5380 & 0.5484 & 0.6131 & 0.4585\\
0.8744 & 0.5380 & 1.8045 & 0.8505 & 0.6555 & 0.9782\\
0.9810 & 0.5484 & 0.8505 & 1.7223 & 0.8754 & 0.5347\\
0.5428 & 0.6131 & 0.6555 & 0.8754 & 1.4534 & 1.0537\\
0.8705 & 0.4585 & 0.9782 & 0.5347 & 1.0537 & 1.8747
\end{bmatrix}
$$

【原文明确】


复现时怎么用：核对规则 2 参数矩阵是否收敛到相近结果。



### 这些结果在复现时如何核对


1. 先看 Fig. 4 对应的 3D 轨迹是否在故障前后都保持良好跟踪。
2. 再看 Fig. 5 对应的 $\bar P_i$ 是否收敛到稳定常值。
3. 最后看 Fig. 6 中 proposed method 与 LMI method 的误差与性能比较是否具有相同趋势。


【前两条为推断】；比较目标【原文明确】。




## 6.6 Example 2 最小复现路径


1. 先录入并核对 $\bar A_1,\bar A_2,\bar B_1,\bar B_2$ 与 $h_1(\varpi),h_2(\varpi)$。
2. 实现参考轨迹 $x_r(t)$、增广状态 $z(t)$ 与无故障闭环。
3. 在无故障条件下先验证 30 s 内是否能稳定到接近论文趋势。
4. 再加入 $t=40$ 的 Type 3 故障：$\alpha=0.6,\ \beta(t)=\cos(t/10)(\tanh(t-40)-1)$。
5. 最后再实现 LMI 基线并比较 Fig. 6(a)(b)(c) 的趋势。


【1–3、5 为推断】；故障设置与比较目标【原文明确】。




## 6.7 Example 2 易错点总结


### 踩坑清单


1. **矩阵手抄错误**。Example 2 的 $\bar A_i,\bar B_i,\bar P_i$ 维度大、数字多，是全文最容易录错的部分。
2. **忽略 $Q$ 的维度疑点**。论文打印为 $2\times2$ 形式，但增广误差显然有三维，需要复现时单独核查。
3. **忽略 $\bar B_i$ 在增广状态中的位置一致性问题**。建议先按原文抄录，再检查是否与通用构造一致。
4. **只做 proposed method，不做 LMI baseline**。这样无法完整复现 Fig. 6。
5. **随机初始状态条件未控制**。论文只写 $\varpi(0),q(0),\delta_e(0)\in(0,1)$，但未给具体随机种子与具体数值。
6. **直接上故障前未先跑通无故障闭环**。工程上这会大幅增加定位问题的难度。


其中第 1–4 条与论文内容直接相关，第 5–6 条为工程复现建议。【前四条主要为推断】；涉及的原始参数与设定【原文明确】。




# 7. 对比算法与基线方法梳理


| 方法名称 | 在本文中的角色 | 是否真实仿真对比 | 依赖哪些系统信息 | 局限性 |
| --- | --- | --- | --- | --- |
| 标准 tracking solution | 理论背景，对比为什么传统 steady-state + feedback 不适用 | 否 | 完整系统动态、BiB_iBi​ 可逆或伪逆、无故障 | 对 fuzzy + faults + partially unknown 场景不适用 |
| 标准 Policy Iteration | 理论背景，本文 IRL 的出发点 | 否 | 已知 nominal A,B,Q,RA,B,Q,RA,B,Q,R | 不能直接处理故障、部分未知、tracking 与 fuzzy 加权结构 |
| fuzzy fault-tolerant IRL method（本文方法） | 核心方法 | 是 | 规则级 BiB_iBi​、membership、参考轨迹、部分模型信息 | Step 1 数值实现细节论文未写清 |
| LMI method | Example 2 的显式基线 | 是，仅 Example 2 | 依赖完整系统信息与 LMI 求解 | 论文声称对模型依赖更强，且故障后性能较差 |

【前两列与第三列原文明确】；“依赖哪些系统信息”结合原文与方法属性整理，部分为【推断】。


进一步说明如下：



- **Example 1 是否有显式基线**：论文没有给出显式对照基线曲线或基线表述。【推断】
- **Example 2 的显式基线是什么**：general LMI method。【原文明确】
- **哪些方法只是背景介绍**：标准 tracking solution、标准 PI、既有 fuzzy FTC / RL / ADP 文献，均主要出现在引言与理论过渡中，不是 Fig. 1–Fig. 6 的主要曲线对手。【推断】




# 8. 复现完整性检查表


## 8.1 论文明确给出的信息


| 名称 | 内容 | 出现位置 | 对复现影响程度 | 当前状态 | 备注 |
| --- | --- | --- | --- | --- | --- |
| T-S 模糊系统模型 | Plant Rule、总体系统、hi,μih_i,\mu_ihi​,μi​ 定义 | Section II | 高 | 已明确 | 基础模型 |
| 执行器故障模型 | (2)、(3)、四类故障 | Section II | 高 | 已明确 | 必须原样实现 |
| 参考轨迹一般模型 | x˙r=Fxr\dot x_r=F x_rx˙r​=Fxr​ | Section II | 高 | 已明确 | 需要并联参考系统 |
| 增广系统 | (7)、(8)、Aˉi,Bˉi\bar A_i,\bar B_iAˉi​,Bˉi​ | Section III | 高 | 已明确 | 全文核心 |
| 规则级与整体级 cost | (9)、(10)、(11)、(12) | Section III | 高 | 已明确 | 不能混用 |
| 标准 PI 结构 | (20)–(24) | Section III | 中 | 已明确 | 理论背景 |
| 自适应控制律 | (25)–(31) | Section IV | 高 | 已明确 | 直接实现对象 |
| 稳定性结论 | Theorem 2，e(t)→0e(t)\to 0e(t)→0 | Section IV | 中 | 已明确 | 验证目标 |
| Example 1 参数 | 全部主要参数 | Section V-A | 高 | 已明确 | 最先复现 |
| Example 2 大部分参数 | 模型矩阵、故障、参考轨迹、Pˉi\bar P_iPˉi​ | Section V-B | 高 | 已明确 | 但有歧义项 |





## 8.2 需要推断的信息


| 名称 | 内容 | 出现位置 | 对复现影响程度 | 当前状态 | 备注 |
| --- | --- | --- | --- | --- | --- |
| Example 1 的 FFF | [−0.11−1−0.1]\begin{bmatrix}-0.1&1\\-1&-0.1\end{bmatrix}[−0.1−1​1−0.1​] | 由 (45) 推出 | 高 | 已推断 | 论文未显式写 |
| Example 2 的 FFF | −0.2I3-0.2I_3−0.2I3​ | 由 (50) 推出 | 高 | 已推断 | 论文未显式写 |
| Example 2 规则数 sss | 222 | Rule 1 / Rule 2 | 中 | 已推断 | 论文未单独写 |
| Example 2 中 angle of attack 的符号统一 | 统一记为 ϖ\varpiϖ | Section V-B | 低 | 已推断 | OCR 有歧义 |
| 参数敏感程度排序 | Q,R,γ,δ,α,βQ,R,\gamma,\delta,\alpha,\betaQ,R,γ,δ,α,β 最敏感 | 全文 | 中 | 已推断 | 用于调参优先级 |
| Example 1 / 2 的最小复现顺序 | 先无故障再加故障 | 全文 | 高 | 已推断 | 工程建议 |





## 8.3 未明确给出的信息


| 名称 | 内容 | 出现位置 | 对复现影响程度 | 当前状态 | 备注 |
| --- | --- | --- | --- | --- | --- |
| Pˉi(0)\bar P_i(0)Pˉi​(0) 初值 | 未给具体数值 | Algorithm 2 初始化 | 高 | 论文未说明 | 需要自行设定 |
| E^i(0)\hat E_i(0)E^i​(0) 初值 | 未给具体数值 | Algorithm 2 初始化 | 高 | 论文未说明 | 需要自行设定 |
| admissible ui(0)u_i(0)ui​(0) | 未给具体数值 | Algorithm 2 初始化 | 高 | 论文未说明 | 需要自行设定 |
| 小时间窗 TTT | 未给具体值 | Algorithm 2 初始化 | 高 | 论文未说明 | 影响 Step 1 |
| Step 1 数值实现 | 如何由 (29) 离散求 Pˉi\bar P_iPˉi​ | Algorithm 2 | 高 | 论文未说明 | 最大缺口之一 |
| critic NN 具体结构 | 网络层数、基函数、权值维度等 | Section IV | 中 | 论文未说明 | 论文只提到“critic neural network” |
| Example 2 其他飞行工况细节 | [51, Table 3.6-3] 的完整参数 | Section V-B | 中 | 论文未说明 | 需查参考文献 |
| LMI 基线具体求法 | LMI 方程、求解器与参数 | Example 2 | 高 | 论文未说明 | 做 Fig. 6 必补 |
| ODE 求解器与采样设置 | 步长、积分器、离散实现 | 全文 | 高 | 论文未说明 | 影响曲线细节 |
| Example 2 随机初值具体种子 | 随机机制未说明 | Section V-B | 中 | 论文未说明 | 影响可重复性 |
| Example 2 中 QQQ 维度矛盾的解释 | 未解释 | Section V-B | 高 | 论文未说明 | 需自行核查 |
| Example 2 中 Bˉi\bar B_iBˉi​ 位置疑点的解释 | 未解释 | Section V-B | 高 | 论文未说明 | 需自行核查 |






# 9. MATLAB / Python 复现落地建议


## 9.1 推荐实现顺序


1. 先做**无故障增广系统**，确保 $e(t)$、$x_r(t)$、$z(t)$、$\bar A_i,\bar B_i$ 的逻辑正确。
2. 再做**固定控制律验证**，即在不完全实现 Step 1 学习细节前，先检查控制管线、membership function、故障通道与误差计算是否无误。
3. 再接入**自适应更新律** $\dot{\hat E}_i$ 与规则级 $K_i(t)$。
4. 再加入**故障注入** $u_F=\alpha u+\beta(t)$。
5. 最后再做 **Example 2 + LMI 对比**。


【实现顺序为推断】；与论文结构一致。



## 9.2 代码模块建议


| 模块名 | 作用 |
| --- | --- |
| system_model | 定义原始系统 / 规则级 Ai,BiA_i,B_iAi​,Bi​ |
| membership_function | 计算 hi(θ(t))h_i(\theta(t))hi​(θ(t)) |
| reference_model | 生成 xr(t)x_r(t)xr​(t) 或推进 x˙r=Fxr\dot x_r=F x_rx˙r​=Fxr​ |
| augmented_dynamics | 构造 Aˉi,Bˉi,Aˉ,Bˉ\bar A_i,\bar B_i,\bar A,\bar BAˉi​,Bˉi​,Aˉ,Bˉ 并推进 z(t)z(t)z(t) |
| controller_update | 根据 Pˉi,E^i,δ(t)\bar P_i,\hat E_i,\delta(t)Pˉi​,E^i​,δ(t) 计算 Ki,ui,uK_i,u_i,uKi​,ui​,u |
| adaptive_update | 计算 E^˙i\dot{\hat E}_iE^˙i​ 并更新 E^i\hat E_iE^i​ |
| fault_injection | 实现 uF=αu+β(t)u_F=\alpha u+\beta(t)uF​=αu+β(t) |
| cost_update_or_Pbar_update | 处理 Step 1 与 Pˉi\bar P_iPˉi​ 更新 |
| simulation_main | 时间循环与数据记录 |
| plotting | 画误差曲线、Pˉi\bar P_iPˉi​ 曲线、性能比较曲线 |

【模块拆分为推断】。



## 9.3 最关键的调参优先级

建议优先级如下：



1. **先核对模型与故障参数**：$A_i,B_i,h_i,F,\alpha,\beta(t),t_f$。
2. **再核对性能参数**：$Q,R,\gamma$。
3. **再核对自适应参数**：$\lambda_i,\eta_i,\delta(t)$。
4. **最后核对初始化**：$\bar P_i(0),\hat E_i(0),u_i(0),T$。


其中第 1、2 层最影响曲线形状，第 4 层是论文缺失信息最多的部分。【优先级为推断】




# 10. 结尾摘要

这篇论文复现的核心难点有两个：第一，**Algorithm 2 的 Step 1 数值实现不透明**，论文只给了公式关系，没有给出离散求解 $\bar P_i$ 的完整可执行细节；第二，**Example 2 存在若干文本层面的歧义点**，尤其是 $Q$ 的维度、$\bar B_i$ 的位置以及外部参考文献 [51] 的工况参数依赖。【前一条为未说明，后一条为推断】


最值得优先确认的参数是：$Q$、$R$、$\gamma$、$\delta(t)$、故障注入公式 $\alpha,\beta(t)$、以及 Example 1 / Example 2 中的参考轨迹与增广状态初始化。其中 $Q,R,\gamma$ 与故障参数对误差曲线形状最敏感。【前半句原文明确 + 推断】


工程上应优先从 **Example 1** 开始，而不是直接进入 Example 2。原因是 Example 1 维度更低、模型更透明、参考轨迹明确、故障设置简单，最适合先验证增广系统、membership function、fault injection、自适应更新与 $\bar P_i$ 收敛逻辑；在 Example 1 跑通后，再进入 Example 2 与 LMI 基线对比，能显著降低排错难度。【结论为推断，但与论文信息一致】

---
